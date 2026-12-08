"""
ultragauss_grow.py   (Code 2)
Job: train OUR UltraGauss reimplementation on the ReMIND freehand sweeps with GROWING
densification (clone / split / prune, as in Kerbl et al. 2023, which UltraGauss follows),
starting from --n_start Gaussians and never exceeding --n_cap. Same data, renderer, loss and
scores as ultragauss_fan.py, so the ONLY difference to the finished 100k run is the
densification. Report it as "UltraGauss (our reimplementation, growing densification)".

Imported UNCHANGED from ultragauss_fan.py: GaussianCloud, FanRenderer, clamp_L, init_points,
evaluate (and through it load_sweep, masked_scores, compute_loss from the Code folder).
New in this file:
    grow_densify   every 100 steps (steps densify_from..densify_until):
                   1. prune   Gaussians with opacity < PRUNE_OPACITY (removed for good)
                   2. pick    the busiest Gaussians: top 2% by average position gradient
                   3. split   busy Gaussians wider than 1% of the scene -> 2 Gaussians, 1.6x smaller
                      clone   smaller busy Gaussians -> copied, placed half a std away
                   4. cap     the total never exceeds --n_cap
                   Adam's stored values are cut / extended to match the new Gaussians.
    speckle        speckle contrast (std / mean in 7x7 windows inside real data), reported as
                   the ratio prediction / true frame: 1.0 = same graininess, < 1 = too smooth
    log            progress lines are also written to runs/<expname>/log.txt

Run (from the Code 2 folder):
  smoke : python ultragauss_grow.py --expname ug_grow_smoke --n_iters 1000
  full  : python ultragauss_grow.py --expname ug_grow100k
  resume: python ultragauss_grow.py --expname ug_grow100k --resume runs/ug_grow100k/ckpt_014000.pt
  speckle of any saved renders (e.g. baseline, Ultra-NeRF, the finished UltraGauss run):
          python ultragauss_grow.py --speckle_only runs/ug_freehand/eval/renders.npy
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import ultragauss_fan as ugf                  # also puts the Code folder on the import path
from ultragauss_fan import GaussianCloud, FanRenderer, clamp_L, init_points, L_DIAG_MAX, BETA
from ultranerf import compute_loss            # noqa: E402  same loss as Ultra-NeRF
from ultranerf_fan import BASE, load_sweep, pixel_probe_mm  # noqa: E402

PRUNE_OPACITY = 0.05        # same cut-off as respawn() in ultragauss_fan.py (Kerbl et al. use 0.005)
BUSY_FRAC = 0.02            # top 2% by gradient are densified each round (same share as respawn)
SPLIT_FRAC_SCENE = 0.01     # split if the widest std > 1% of the scene size (Kerbl et al.)
SHRINK = 1.6                # split children are 1.6x smaller (Kerbl et al.)
SPECKLE_WIN = 7             # window for speckle contrast (pixels, 0.25 mm each -> 1.75 mm)
SPECKLE_MIN_MEAN = 0.05     # skip near-black windows (shadow, outside data): std/mean unstable there


# ======================================================================== growing densification
def _shrink_L_raw(l):
    """Make Gaussians SHRINK x smaller: precision x SHRINK^2 (same rule as respawn())."""
    l = l.clone()
    for d in (0, 2, 5):
        l[:, d] = torch.sqrt(torch.clamp(SHRINK * (l[:, d] ** 2 + BETA) - BETA, min=1e-6))
    for o in (1, 3, 4):
        l[:, o] = l[:, o] * SHRINK
    return l


def _sample_inside(cloud, idx, scale):
    """Random points inside Gaussians idx: mu + scale * L^-T z (paper Eq. 12)."""
    if len(idx) == 0:
        return cloud.mu.new_zeros(0, 3)
    L = cloud.L()[idx]
    z = torch.randn(len(idx), 3, 1, device=L.device)
    step = torch.linalg.solve_triangular(L.transpose(1, 2), z, upper=True).squeeze(-1)
    return cloud.mu[idx] + scale * step


def _replace_params(cloud, opt, keep, new_vals):
    """Rebuild every per-Gaussian parameter as [kept old ones, new ones]; cut/extend Adam's state."""
    names = ["mu", "L_raw", "c_raw", "a_raw"]
    for name in names:
        old = getattr(cloud, name)
        new = torch.nn.Parameter(torch.cat([old.data[keep], new_vals[name]], 0))
        st = opt.state.pop(old, None)
        for g in opt.param_groups:
            g["params"] = [new if p is old else p for p in g["params"]]
        if st:
            n_new = new_vals[name].shape[0]
            for k in ("exp_avg", "exp_avg_sq"):
                st[k] = torch.cat([st[k][keep], torch.zeros_like(new_vals[name][:n_new])], 0)
            opt.state[new] = st
        setattr(cloud, name, new)


def grow_densify(cloud, opt, grad_acc, cnt, scene_units, cap):
    """One round of prune + split + clone. Returns (pruned, split, cloned)."""
    with torch.no_grad():
        N = cloud.mu.shape[0]
        op = cloud.opacity()
        prune = op < PRUNE_OPACITY
        avg = grad_acc / cnt.clamp(min=1)
        avg[prune | (cnt == 0)] = -1
        room = cap - (N - int(prune.sum()))
        n_add = int(min(BUSY_FRAC * N, max(room, 0), int((avg > 0).sum())))
        busy = torch.topk(avg, n_add).indices if n_add > 0 else avg.new_zeros(0, dtype=torch.long)

        # widest std of each busy Gaussian = 1 / smallest singular value of L
        if n_add > 0:
            widest = 1.0 / torch.linalg.svdvals(cloud.L()[busy]).min(dim=1).values
            diag = cloud.L_raw[busy][:, [0, 2, 5]] ** 2 + BETA
            can_shrink = ~(diag * SHRINK > L_DIAG_MAX).any(dim=1)
            is_split = (widest > SPLIT_FRAC_SCENE * scene_units) & can_shrink
        else:
            is_split = torch.zeros(0, dtype=torch.bool, device=avg.device)
        sp, cl = busy[is_split], busy[~is_split]

        # split: parent moves to a sampled point and shrinks; one new child does the same
        child_mu_sp = _sample_inside(cloud, sp, 1.0)
        parent_mu_sp = _sample_inside(cloud, sp, 1.0)
        shrunk = _shrink_L_raw(cloud.L_raw[sp])
        cloud.mu[sp] = parent_mu_sp
        cloud.L_raw[sp] = shrunk
        # clone: copy placed half a standard deviation away
        child_mu_cl = _sample_inside(cloud, cl, 0.5)

        new_vals = {
            "mu": torch.cat([child_mu_sp, child_mu_cl], 0),
            "L_raw": torch.cat([shrunk, cloud.L_raw[cl]], 0),
            "c_raw": torch.cat([cloud.c_raw[sp], cloud.c_raw[cl]], 0),
            "a_raw": torch.cat([cloud.a_raw[sp], cloud.a_raw[cl]], 0),
        }
        keep = ~prune
        # parents that were split start fresh in Adam too
        if len(sp):
            for p in (cloud.mu, cloud.L_raw, cloud.c_raw, cloud.a_raw):
                st = opt.state.get(p, {})
                if "exp_avg" in st:
                    st["exp_avg"][sp] = 0
                    st["exp_avg_sq"][sp] = 0
        _replace_params(cloud, opt, keep, new_vals)
        return int(prune.sum()), int(len(sp)), int(len(cl))


# ======================================================================== speckle measure
def speckle_contrast(img, mask):
    """Mean of local std/mean over 7x7 windows fully inside mask and not near-black."""
    x = torch.as_tensor(img, dtype=torch.float32)[None, None]
    m = torch.as_tensor(mask, dtype=torch.float32)[None, None]
    k, p = SPECKLE_WIN, SPECKLE_WIN // 2
    mean = F.avg_pool2d(x, k, 1, p, count_include_pad=False)
    sq = F.avg_pool2d(x * x, k, 1, p, count_include_pad=False)
    std = (sq - mean ** 2).clamp(min=0).sqrt()
    inside = F.avg_pool2d(m, k, 1, p, count_include_pad=True) > 0.999
    ok = inside & (mean > SPECKLE_MIN_MEAN)
    return float((std / mean.clamp(min=1e-6))[ok].mean()) if ok.any() else float("nan")


def speckle_table(renders_u8, te_f, te_m, inside):
    """Per-frame speckle contrast of prediction and truth, and their ratio."""
    rows = []
    for i in range(len(te_f)):
        msk = te_m[i] & inside
        sp, st = speckle_contrast(renders_u8[i] / 255.0, msk), speckle_contrast(te_f[i], msk)
        rows.append({"frame": i, "pred": sp, "true": st, "ratio": sp / st})
    r = np.array([x["ratio"] for x in rows])
    return {"speckle_ratio_mean": float(np.nanmean(r)), "speckle_ratio_std": float(np.nanstd(r)),
            "speckle_pred_mean": float(np.nanmean([x["pred"] for x in rows])),
            "speckle_true_mean": float(np.nanmean([x["true"] for x in rows])), "speckle_per_frame": rows}


def load_test(a):
    root = Path(a.data_root)
    te_f, te_m, te_p, probe, grid, _ = load_sweep(root / a.test, "poses.npy", 1, a.downsample)
    return te_f, te_m, te_p, probe, grid


def speckle_only(a):
    te_f, te_m, _, probe, grid = load_test(a)
    _, inside = ugf.fan_lookup_grid(probe, grid, "cpu")
    ren = np.load(a.speckle_only)
    if ren.shape != te_f.shape:
        raise ValueError(f"renders {ren.shape} do not match test frames {te_f.shape} (check --downsample)")
    s = speckle_table(ren, te_f, te_m, inside.numpy())
    out = os.path.join(os.path.dirname(os.path.abspath(a.speckle_only)), "speckle.json")
    json.dump(s, open(out, "w"), indent=2)
    print(f"Speckle ratio (prediction / true, 1.0 = same graininess): {s['speckle_ratio_mean']:.3f} "
          f"+/- {s['speckle_ratio_std']:.3f}   [true {s['speckle_true_mean']:.3f}, "
          f"prediction {s['speckle_pred_mean']:.3f}]  -> {out}")


# ======================================================================== train
def main(a):
    if a.speckle_only:
        return speckle_only(a)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    out = os.path.join(a.basedir, a.expname)
    os.makedirs(os.path.join(out, "val"), exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(msg):
        tqdm.write(msg); logf.write(msg + "\n"); logf.flush()

    root = Path(a.data_root)
    tr_f, tr_m, tr_p, probe, grid, _ = load_sweep(root / a.train, a.pose_file, 1, a.downsample)
    te_f, te_m, te_p, probe_te, _, _ = load_sweep(root / a.test, "poses.npy", 1, a.downsample)
    for k in ("r_in_mm", "r_out_mm", "half_angle_deg", "apex_row_px", "apex_col_px", "pixel_mm"):
        if abs(probe[k] - probe_te[k]) > 1e-6:
            raise ValueError(f"train and test sweeps use different fans ({k})")
    centre = tr_p[:, :3, 3].mean(0)
    tr_p, te_p = tr_p.copy(), te_p.copy()
    tr_p[:, :3, 3] -= centre; te_p[:, :3, 3] -= centre
    x_mm, y_mm = pixel_probe_mm(probe, grid)
    rend = FanRenderer(probe, grid, a.unit_mm, dev, a.n_beams)
    T = lambda z: torch.as_tensor(z, dtype=torch.float32, device=dev)
    tr_pt, te_pt = T(tr_p), T(te_p)
    log(f"Train: {a.train} ({a.pose_file}), {len(tr_f)} frames | Test: {a.test}, {len(te_f)} frames"
        f" | picture {grid['h']} x {grid['w']} at {grid['pixel_mm']:.4f} mm")

    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        cloud = GaussianCloud(torch.zeros(ck["model"]["mu"].shape[0], 3), a.seed).to(dev)
        cloud.load_state_dict(ck["model"])
        mu_lr0, extent = ck["mu_lr0"], ck["extent"]
    else:
        pts = init_points(a.n_start, tr_m, tr_p, x_mm, y_mm, a.unit_mm, a.seed).to(dev)
        cloud = GaussianCloud(pts, a.seed).to(dev)
        extent = float((pts.max(0).values - pts.min(0).values).max())
        mu_lr0 = 1.6e-4 * extent
    opt = torch.optim.Adam([
        {"params": [cloud.mu], "lr": mu_lr0},
        {"params": [cloud.L_raw, cloud.c_raw, cloud.a_raw, cloud.bg_a_raw, cloud.bg_c_raw], "lr": 0.05}])
    start, totals = 0, {"pruned": 0, "split": 0, "cloned": 0}
    if a.resume:
        opt.load_state_dict(ck["optimizer"])
        start, totals = ck["step"] + 1, ck.get("totals", totals)
        log(f"Resumed from {a.resume} at step {start} with {cloud.mu.shape[0]:,} Gaussians")
    json.dump(dict(vars(a), centre_mm=centre.tolist(), scene_mm=extent * a.unit_mm),
              open(os.path.join(out, "args.json"), "w"), indent=2)
    log(f"Start: {cloud.mu.shape[0]:,} Gaussians, cap {a.n_cap:,}. Scene size {extent * a.unit_mm:.0f} mm; "
        f"split if wider than {SPLIT_FRAC_SCENE * extent * a.unit_mm:.2f} mm")

    N = cloud.mu.shape[0]
    grad_acc, cnt = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    val_ids = [0, len(te_f) // 2, len(te_f) - 1]
    times, bad_steps = [], 0
    clamp_L(cloud)

    def save(path, step):
        torch.save({"step": step, "model": cloud.state_dict(), "optimizer": opt.state_dict(),
                    "totals": totals, "mu_lr0": mu_lr0, "extent": extent, "args": vars(a)}, path)

    pbar = tqdm(range(start, a.n_iters), initial=start, total=a.n_iters, dynamic_ncols=True)
    for step in pbar:
        t0 = time.time()
        opt.param_groups[0]["lr"] = mu_lr0 * (0.01 ** (step / a.n_iters))
        i = int(np.random.randint(len(tr_f)))
        stats = {}
        pred = rend.render(cloud, tr_pt[i], stats)
        m = torch.from_numpy(tr_m[i]).to(dev).float()
        loss, _ = compute_loss(pred * m, torch.from_numpy(tr_f[i]).to(dev) * m, "ssim", 0.75, 7)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss) or stats["visible"].numel() == 0:
            bad_steps += 1
            if bad_steps >= 50:
                raise RuntimeError(f"50 bad steps in a row at step {step}. Resume from an earlier checkpoint.")
            continue
        bad_steps = 0
        loss.backward()
        with torch.no_grad():
            v = stats["visible"]
            if cloud.mu.grad is not None:
                grad_acc[v] += cloud.mu.grad[v].norm(dim=1)
                cnt[v] += 1
        opt.step()
        clamp_L(cloud)
        if a.densify_from <= step <= a.densify_until and step % 100 == 0:
            pr, sp, cl = grow_densify(cloud, opt, grad_acc, cnt, extent, a.n_cap)
            totals["pruned"] += pr; totals["split"] += sp; totals["cloned"] += cl
            clamp_L(cloud)
            N = cloud.mu.shape[0]
            grad_acc, cnt = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)

        if step % a.i_print == 0:
            dt = float(np.mean(times[-a.i_print:]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
            pbar.set_postfix(loss=f"{loss.item():.4f}", n_gauss=f"{cloud.mu.shape[0]:,}", visible=int(v.numel()),
                             gpu_gb=f"{mem:.1f}", s_per_it=f"{dt:.3f}", eta_h=f"{(a.n_iters - step) * dt / 3600:.2f}")
        if step > 0 and step % a.i_weights == 0:
            save(os.path.join(out, f"ckpt_{step:06d}.pt"), step)
        if step % a.i_img == 0 or step == a.n_iters - 1:
            msg = []
            with torch.no_grad():
                for j in val_ids:
                    vp = rend.render(cloud, te_pt[j]).clamp(0, 1)
                    vm = torch.from_numpy(te_m[j]).to(dev) & (rend.inside > 0.5)
                    ps, ss = ugf.masked_scores(vp, torch.from_numpy(te_f[j]).to(dev), vm)
                    msg.append(f"{ps:.2f}dB/{ss:.3f}")
                    if j == val_ids[1]:
                        ugf.save_pair(os.path.join(out, "val", f"{step:06d}_test{j:03d}.png"),
                                      vp.cpu().numpy(), te_f[j], vm.cpu().numpy())
            log(f"[step {step}] train loss {loss.item():.5f} | test frames {val_ids} PSNR/SSIM: {', '.join(msg)}"
                f" | Gaussians {cloud.mu.shape[0]:,} (pruned {totals['pruned']:,}, split {totals['split']:,},"
                f" cloned {totals['cloned']:,})")

    save(os.path.join(out, "ckpt_final.pt"), a.n_iters - 1)
    dt = float(np.mean(times)) if times else float("nan")
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    json.dump({"iterations": len(times), "seconds_per_iteration": dt, "device": str(dev), "max_gpu_gb": mem,
               "final_gaussians": int(cloud.mu.shape[0]), **totals},
              open(os.path.join(out, "timing.json"), "w"), indent=2)
    log(f"\nTraining done. {dt:.4f} s/iteration. Final Gaussians {cloud.mu.shape[0]:,}. Max GPU memory {mem:.2f} GB.")

    ed = os.path.join(out, "eval")
    ugf.evaluate(cloud, rend, te_f, te_m, te_pt, ed, dev)                 # same scores as the 100k run
    s = speckle_table(np.load(os.path.join(ed, "renders.npy")), te_f, te_m, rend.inside.cpu().numpy() > 0.5)
    met = json.load(open(os.path.join(ed, "metrics.json")))
    met.update(s)
    met["method"] = "UltraGauss (our reimplementation, growing densification)"
    json.dump(met, open(os.path.join(ed, "metrics.json"), "w"), indent=2)
    log(f"Test sweep: PSNR {met['psnr_mean']:.2f} +/- {met['psnr_std']:.2f} dB, SSIM {met['ssim_mean']:.4f} "
        f"+/- {met['ssim_std']:.4f}, speckle ratio {s['speckle_ratio_mean']:.3f} +/- {s['speckle_ratio_std']:.3f}")
    logf.close()


def build_parser():
    p = argparse.ArgumentParser(description="UltraGauss (our reimplementation) with growing densification")
    p.add_argument("--data_root", default=str(BASE / "Dataset" / "ReMIND_sweeps" / "ReMIND-001_US_pre_dura"))
    p.add_argument("--train", default="freehand_AB_train")
    p.add_argument("--test", default="freehand_C_test")
    p.add_argument("--pose_file", default="poses.npy")
    p.add_argument("--downsample", type=int, default=2, help="2 -> 0.25 mm pixels, same as Ultra-NeRF")
    p.add_argument("--basedir", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--expname", default="ug_grow100k")
    p.add_argument("--n_start", type=int, default=50_000, help="Gaussians at the start")
    p.add_argument("--n_cap", type=int, default=100_000, help="never more Gaussians than this")
    p.add_argument("--n_iters", type=int, default=30_000)
    p.add_argument("--unit_mm", type=float, default=20.0)
    p.add_argument("--n_beams", type=int, default=256)
    p.add_argument("--densify_from", type=int, default=500)
    p.add_argument("--densify_until", type=int, default=15_000)
    p.add_argument("--i_print", type=int, default=100)
    p.add_argument("--i_img", type=int, default=1000)
    p.add_argument("--i_weights", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", default=None)
    p.add_argument("--speckle_only", default=None, help="renders.npy of any method: only compute the speckle ratio")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
