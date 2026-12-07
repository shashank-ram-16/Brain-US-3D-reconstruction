"""
ultragauss_fan.py   (Code 2)
Job: train OUR REIMPLEMENTATION of UltraGauss (Eid, Namburete, Henriques, ICLR 2026) on the
ReMIND freehand fan sweeps, and score the test sweep exactly like Ultra-NeRF and the baseline.
Report its numbers as "UltraGauss (our reimplementation)", never as UltraGauss.

Copied UNCHANGED from ultragauss_reimpl.py (that file cannot be imported here: it needs
prepare_fan_data.py and evaluate_ultranerf.py, which belong to another dataset):
    GaussianCloud   11 numbers per Gaussian; precision = L L^T (paper Eq. 11)
    clamp_L         shape limits that stopped the NaN crash
    respawn         fixed-budget densification (move transparent Gaussians next to
                    high-gradient ones, shrink both 1.6x)
New in this file (fan pictures instead of unfolded 512 x 256 images):
    FanRenderer     Gaussians cut by the probe plane (Eq. 8, 13), drawn directly on the
                    fan picture (e.g. 278 x 404 at 0.25 mm), uniform background (Eq. 6-7),
                    Beer-Lambert shadows: fan -> beams x depth, cumulative sum down each
                    beam, back to the fan (Eq. 15, Fig. 3)
    data            load_sweep() from ultranerf_fan.py: same frames, masks and poses as Ultra-NeRF
    loss            compute_loss() from ultranerf.py on masked pictures, as ultranerf_fan.py does
    scores          masked_scores() from ultranerf_fan.py: identical to Ultra-NeRF's test scores

Run (from the Code 2 folder):
  smoke : python ultragauss_fan.py --expname ug_smoke --n_iters 1000
  full  : python ultragauss_fan.py --expname ug_freehand
  eval  : python ultragauss_fan.py --expname ug_freehand --eval_only runs/ug_freehand/ckpt_final.pt
Writes runs/<expname>/: args.json, val/*.png, ckpt_*.pt, timing.json,
      eval/metrics.json, eval/renders.npy (uint8, usable by baseline_interp_freehand.py
      --ultranerf_renders), eval/test_*.png
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Code"))
from ultranerf import compute_loss                                            # noqa: E402
from ultranerf_fan import (BASE, load_sweep, pixel_probe_mm, fan_lookup_grid, to_fan,  # noqa: E402
                           masked_scores, save_pair)

# ---- constants copied from ultragauss_reimpl.py ----
CHI2_95 = 7.815                    # chi-square, 3 degrees of freedom, 95% (paper Eq. 13)
PATCH_SIZES = (9, 17, 25, 33, 49, 65)
CHUNK_PIXELS = 2_000_000           # patch pixels per chunk; lower if GPU memory is short
L_DIAG_MAX = 200.0                 # no blob thinner than ~1/200 unit = 0.1 mm
L_OFF_MAX = 200.0
BETA, EPS = 1.0, 1e-6


# ======================================================================== model (copied unchanged)
class GaussianCloud(torch.nn.Module):
    """N Gaussians. Per Gaussian: centre mu (3), L (6), colour c (1), opacity alpha (1) = 11 numbers."""

    def __init__(self, init_points, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        N = init_points.shape[0]
        self.mu = torch.nn.Parameter(init_points.clone())                       # [N, 3] in units
        self.L_raw = torch.nn.Parameter(4 + torch.rand(N, 6, generator=g))      # l11 l21 l22 l31 l32 l33
        self.c_raw = torch.nn.Parameter(torch.zeros(N))                         # sigmoid(0) = 0.5
        self.a_raw = torch.nn.Parameter(torch.ones(N))                          # sigmoid(1) = 0.731
        self.bg_a_raw = torch.nn.Parameter(torch.tensor(math.log(math.e ** 0.1 - 1)))  # softplus -> 0.1
        self.bg_c_raw = torch.nn.Parameter(torch.tensor(-3.0))                  # sigmoid -> 0.05

    def L(self):
        l = self.L_raw
        z = torch.zeros_like(l[:, 0])
        row1 = torch.stack([l[:, 0] ** 2 + BETA, z, z], -1)
        row2 = torch.stack([l[:, 1], l[:, 2] ** 2 + BETA, z], -1)
        row3 = torch.stack([l[:, 3], l[:, 4], l[:, 5] ** 2 + BETA], -1)
        return torch.stack([row1, row2, row3], 1)                               # [N, 3, 3]

    def precision(self):
        L = self.L()
        return L @ L.transpose(1, 2) + EPS * torch.eye(3, device=L.device)      # [N, 3, 3]  Eq. 11

    def colour(self):
        return torch.sigmoid(self.c_raw)

    def opacity(self):
        return torch.sigmoid(self.a_raw)


# ======================================================================== rendering (new: fan pictures)
class FanRenderer:
    """Draws the Gaussian cloud on one fan picture (h x w) for a given probe pose."""

    def __init__(self, probe, grid, unit_mm, device, n_beams=256):
        self.U, self.device = unit_mm, device
        self.H, self.W = grid["h"], grid["w"]
        x, y = pixel_probe_mm(probe, grid)                       # probe-frame mm of every pixel [h, w]
        self.sx = self.sy = grid["pixel_mm"]
        self.ax, self.ay = -float(x[0, 0]), -float(y[0, 0])     # so that x = col*sx - ax, y = row*sy - ay
        assert abs(x[0, 1] - x[0, 0] - self.sx) < 1e-6 and abs(y[1, 0] - y[0, 0] - self.sy) < 1e-6
        lookup, inside = fan_lookup_grid(probe, grid, device)   # beams x depth -> fan (as Ultra-NeRF)
        self.lookup, self.inside = lookup, inside.float()
        # fan -> beams x depth sampling grid, for the shadow step
        h = math.radians(probe["half_angle_deg"])
        n_depth = int(round((probe["r_out_mm"] - probe["r_in_mm"]) / self.sy)) + 1
        th = np.linspace(-h, h, n_beams)
        r = np.linspace(probe["r_in_mm"], probe["r_out_mm"], n_depth)
        TH, R = np.meshgrid(th, r, indexing="ij")               # [n_beams, n_depth]
        col = (R * np.sin(TH) + self.ax) / self.sx
        row = (R * np.cos(TH) + self.ay) / self.sy
        g = np.stack([2 * col / (self.W - 1) - 1, 2 * row / (self.H - 1) - 1], -1)[None]
        self.polar = torch.as_tensor(g, dtype=torch.float32, device=device)  # [1, n_beams, n_depth, 2]
        self.n_depth = n_depth

    def _patch(self, P, mu_b, Lb, a_b, c_b, col_b, row_b):
        """K Gaussians on their P x P pixel patches -> two full-picture sums (num, den).
        Same maths as ultragauss_reimpl.py, picture size taken from the fan grid."""
        U, dev, H, W = self.U, self.device, self.H, self.W
        off = torch.arange(P, device=dev) - P // 2
        cc = col_b.round().long()[:, None, None] + off[None, None, :]            # [K, 1, P]
        rr = row_b.round().long()[:, None, None] + off[None, :, None]            # [K, P, 1]
        inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        dx = (cc.float() * self.sx - self.ax) / U - mu_b[:, 0, None, None]
        dy = (rr.float() * self.sy - self.ay) / U - mu_b[:, 1, None, None]
        dz = -mu_b[:, 2, None, None]                                              # pixel lies at z = 0
        q = (Lb[:, 0, 0, None, None] * dx * dx + Lb[:, 1, 1, None, None] * dy * dy
             + 2 * Lb[:, 0, 1, None, None] * dx * dy
             + 2 * dz * (Lb[:, 0, 2, None, None] * dx + Lb[:, 1, 2, None, None] * dy)
             + Lb[:, 2, 2, None, None] * dz * dz)                                 # squared Mahalanobis
        wgt = a_b[:, None, None] * torch.exp(-0.5 * q) * (inb & (q <= CHI2_95))
        flat = (rr.clamp(0, H - 1) * W + cc.clamp(0, W - 1)).expand_as(wgt).reshape(-1)
        zeros = torch.zeros(H * W, device=dev)
        n_add = zeros.index_add(0, flat, (wgt * c_b[:, None, None]).reshape(-1))
        d_add = zeros.index_add(0, flat, wgt.reshape(-1))
        return n_add, d_add

    def render(self, cloud, pose_mm, stats=None):
        """One fan picture [h, w]. pose_mm [4,4]: probe (apex origin) -> scene (mm, re-centred)."""
        U, dev, H, W = self.U, self.device, self.H, self.W
        R, t = pose_mm[:3, :3], pose_mm[:3, 3] / U
        L = cloud.L()
        Lam = L @ L.transpose(1, 2) + EPS * torch.eye(3, device=dev)            # Eq. 11

        # --- 1. move Gaussians into this probe frame (probe plane = z 0)      Eq. 9
        mu_p = (cloud.mu - t) @ R
        Lam_p = R.T @ Lam @ R

        # --- 2. which Gaussians touch the plane (95% ellipsoid), and how big   Eq. 13-14
        with torch.no_grad():
            eye = torch.eye(3, device=dev).expand_as(L)
            Linv = torch.linalg.solve_triangular(L, eye, upper=False)
            Sig_p = R.T @ (Linv.transpose(1, 2) @ Linv) @ R
            keep = mu_p[:, 2] ** 2 <= CHI2_95 * Sig_p[:, 2, 2]
            keep &= torch.isfinite(Sig_p).all(dim=(1, 2)) & torch.isfinite(mu_p).all(dim=1)
            col0 = (mu_p[:, 0] * U + self.ax) / self.sx
            row0 = (mu_p[:, 1] * U + self.ay) / self.sy
            half = torch.sqrt(CHI2_95 * torch.maximum(Sig_p[:, 0, 0], Sig_p[:, 1, 1])) * U / self.sx
            keep &= (col0 + half >= 0) & (col0 - half < W) & (row0 + half >= 0) & (row0 - half < H)
            idx = keep.nonzero().squeeze(1)
            sizes = torch.as_tensor(PATCH_SIZES, device=dev)
            bucket = torch.searchsorted(sizes.float(), 2 * torch.ceil(half[idx]) + 1).clamp(max=len(PATCH_SIZES) - 1)
        if stats is not None:
            stats["visible"] = idx
            stats["mean_patch"] = float(sizes[bucket].float().mean()) if idx.numel() else 0.0

        # --- 3. evaluate each touching Gaussian in 3D on its pixel patch      Eq. 8
        alpha, colour = cloud.opacity(), cloud.colour()
        num = torch.zeros(H * W, device=dev)
        den = torch.zeros(H * W, device=dev)
        for b, P in enumerate(PATCH_SIZES):
            ib_all = idx[bucket == b]
            step = max(1, CHUNK_PIXELS // (P * P))
            for s in range(0, ib_all.numel(), step):
                ib = ib_all[s:s + step]
                args = (mu_p[ib], Lam_p[ib], alpha[ib], colour[ib], col0[ib], row0[ib])
                if torch.is_grad_enabled():
                    n_add, d_add = checkpoint(self._patch, P, *args, use_reentrant=False)
                else:
                    n_add, d_add = self._patch(P, *args)
                num = num + n_add
                den = den + d_add

        # --- 4. combine with the background                                  Eq. 6-7
        a_bg = F.softplus(cloud.bg_a_raw)
        c_bg = torch.sigmoid(cloud.bg_c_raw)
        c_img = ((num + a_bg * c_bg) / (den + a_bg)).reshape(H, W)
        a_img = (den + a_bg).reshape(H, W)

        # --- 5. shadows: fan -> beams x depth, cumulative absorption down each beam, back to fan   Eq. 15
        a_pol = F.grid_sample(a_img[None, None], self.polar, mode="bilinear",
                              padding_mode="border", align_corners=True)[0, 0]  # [n_beams, n_depth]
        T_pol = torch.exp(-torch.cumsum(a_pol, dim=1) / self.n_depth)
        T_fan = to_fan(T_pol, self.lookup, self.inside > 0.5)
        return c_img * T_fan * self.inside


# ======================================================================== helpers (new)
def init_points(n, frames_mask, poses, x_mm, y_mm, unit_mm, seed):
    """mu uniform inside the scanned volume: random real-data pixels of random training frames."""
    rng = np.random.default_rng(seed)
    f = rng.integers(0, len(poses), n)
    out = np.zeros((n, 3), np.float32)
    for i in np.unique(f):
        sel = np.nonzero(f == i)[0]
        rr, cc = np.nonzero(frames_mask[i])
        k = rng.integers(0, len(rr), len(sel))
        p = np.stack([x_mm[rr[k], cc[k]], y_mm[rr[k], cc[k]], np.zeros(len(sel)), np.ones(len(sel))], 1)
        out[sel] = (p @ poses[i].T)[:, :3] / unit_mm
    return torch.from_numpy(out)


# ======================================================================== densification (copied unchanged)
def clamp_L(cloud):
    """Keep every blob's shape inside safe limits (applied after each update)."""
    with torch.no_grad():
        dmax = math.sqrt(L_DIAG_MAX - BETA)
        cloud.L_raw[:, [0, 2, 5]] = cloud.L_raw[:, [0, 2, 5]].clamp(-dmax, dmax)
        cloud.L_raw[:, [1, 3, 4]] = cloud.L_raw[:, [1, 3, 4]].clamp(-L_OFF_MAX, L_OFF_MAX)


def respawn(cloud, opt, grad_acc, cnt, max_frac=0.02):
    """Fixed-budget densification (OUR choice): move near-transparent Gaussians next to
    the highest-gradient ones; shrink both by 1.6x. Returns how many were moved."""
    with torch.no_grad():
        op = cloud.opacity()
        # "useless" = nearly transparent, or not touched by any training frame in the last
        # 100 steps. (A 0.005 cut-off never fired in the first smoke run: lowest opacity 0.024.)
        useless = (op < 0.05) | (cnt == 0)
        dead = useless.nonzero().squeeze(1)
        dead = dead[torch.argsort(op[dead])]                   # most transparent first
        avg = grad_acc / cnt.clamp(min=1)
        avg[useless] = -1
        # a blob already near the smallest allowed size cannot be split again
        diag = cloud.L_raw[:, [0, 2, 5]] ** 2 + BETA
        avg[(diag * 1.6 > L_DIAG_MAX).any(dim=1)] = -1
        n = int(min(dead.numel(), max_frac * op.numel(), (avg > 0).sum().item()))
        if n == 0:
            return 0
        parents = torch.topk(avg, n).indices
        children = dead[:n]
        Lp = cloud.L()[parents]
        z = torch.randn(n, 3, 1, device=Lp.device)
        step = torch.linalg.solve_triangular(Lp.transpose(1, 2), z, upper=True)        # L^-T z
        child_mu = cloud.mu[parents] + step.squeeze(-1)                                 # paper Eq. 12
        l = cloud.L_raw[parents].clone()
        for d in (0, 2, 5):                                    # diag: (l^2 + beta) * 1.6
            l[:, d] = torch.sqrt(torch.clamp(1.6 * (l[:, d] ** 2 + BETA) - BETA, min=1e-6))
        for o in (1, 3, 4):                                    # off-diagonal: * 1.6
            l[:, o] = l[:, o] * 1.6
        cloud.L_raw[parents] = l
        cloud.L_raw[children] = l
        cloud.mu[children] = child_mu
        cloud.c_raw[children] = cloud.c_raw[parents]
        cloud.a_raw[children] = cloud.a_raw[parents]
        changed = torch.cat([parents, children])
        for group in opt.param_groups:                         # forget Adam's history for these
            for p in group["params"]:
                st = opt.state.get(p, {})
                if p.dim() >= 1 and p.shape[0] == op.numel() and "exp_avg" in st:
                    st["exp_avg"][changed] = 0
                    st["exp_avg_sq"][changed] = 0
        grad_acc.zero_()
        cnt.zero_()
        return n


# ======================================================================== train + evaluate (new)
def evaluate(cloud, rend, te_f, te_m, te_p, outdir, dev):
    """Render every test frame and score it with Ultra-NeRF's masked_scores()."""
    os.makedirs(outdir, exist_ok=True)
    rows, renders = [], []
    with torch.no_grad():
        for i in tqdm(range(len(te_f)), desc="evaluate test sweep"):
            pred = rend.render(cloud, te_p[i]).clamp(0, 1)
            tgt = torch.from_numpy(te_f[i]).to(dev)
            msk = torch.from_numpy(te_m[i]).to(dev) & (rend.inside > 0.5)
            psnr, ssim = masked_scores(pred, tgt, msk)
            rows.append({"frame": i, "psnr": psnr, "ssim": ssim})
            p_np = pred.cpu().numpy()
            renders.append((255 * p_np).astype(np.uint8))
            if i % 10 == 0:
                save_pair(os.path.join(outdir, f"test_{i:04d}.png"), p_np, te_f[i], msk.cpu().numpy())
    np.save(os.path.join(outdir, "renders.npy"), np.stack(renders))
    ps, ss = np.array([r["psnr"] for r in rows]), np.array([r["ssim"] for r in rows])
    summary = {"method": "UltraGauss (our reimplementation)", "n_frames": len(rows),
               "psnr_mean": float(ps.mean()), "psnr_std": float(ps.std()),
               "ssim_mean": float(np.nanmean(ss)), "ssim_std": float(np.nanstd(ss)),
               "scored_pixels": "real-data pixels only (masks.npy), fan frames at the training resolution",
               "per_frame": rows}
    json.dump(summary, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    print(f"Test sweep ({len(rows)} frames): PSNR {ps.mean():.2f} +/- {ps.std():.2f} dB, "
          f"SSIM {np.nanmean(ss):.4f} +/- {np.nanstd(ss):.4f}")


def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    if a.device == "cuda" and dev.type == "cpu":
        print("WARNING: CUDA not available, running on CPU (only useful for a quick test).")
    out = os.path.join(a.basedir, a.expname)
    os.makedirs(os.path.join(out, "val"), exist_ok=True)

    root = Path(a.data_root)
    tr_f, tr_m, tr_p, probe, grid, _ = load_sweep(root / a.train, a.pose_file, 1, a.downsample)
    te_f, te_m, te_p, probe_te, _, _ = load_sweep(root / a.test, "poses.npy", 1, a.downsample)
    for k in ("r_in_mm", "r_out_mm", "half_angle_deg", "apex_row_px", "apex_col_px", "pixel_mm"):
        if abs(probe[k] - probe_te[k]) > 1e-6:
            raise ValueError(f"train and test sweeps use different fans ({k})")
    centre = tr_p[:, :3, 3].mean(0)                    # re-centre the scene on the training probes
    tr_p, te_p = tr_p.copy(), te_p.copy()
    tr_p[:, :3, 3] -= centre; te_p[:, :3, 3] -= centre
    x_mm, y_mm = pixel_probe_mm(probe, grid)
    rend = FanRenderer(probe, grid, a.unit_mm, dev, a.n_beams)
    T = lambda z: torch.as_tensor(z, dtype=torch.float32, device=dev)
    tr_pt, te_pt = T(tr_p), T(te_p)
    print(f"Train: {a.train} ({a.pose_file}), {len(tr_f)} frames | Test: {a.test}, {len(te_f)} frames"
          f" | picture {grid['h']} x {grid['w']} at {grid['pixel_mm']:.4f} mm")

    if a.eval_only:
        ck = torch.load(a.eval_only, map_location=dev)
        cloud = GaussianCloud(torch.zeros(ck["model"]["mu"].shape[0], 3), a.seed).to(dev)
        cloud.load_state_dict(ck["model"])
        evaluate(cloud, rend, te_f, te_m, te_pt, os.path.join(out, "eval"), dev)
        return

    pts = init_points(a.n_gauss, tr_m, tr_p, x_mm, y_mm, a.unit_mm, a.seed).to(dev)
    cloud = GaussianCloud(pts, a.seed).to(dev)
    extent = float((pts.max(0).values - pts.min(0).values).max())
    mu_lr0 = 1.6e-4 * extent
    json.dump(dict(vars(a), centre_mm=centre.tolist(), scene_mm=extent * a.unit_mm),
              open(os.path.join(out, "args.json"), "w"), indent=2)
    print(f"{a.n_gauss:,} Gaussians ({11 * a.n_gauss:,} numbers). Scene size {extent * a.unit_mm:.0f} mm; mu lr {mu_lr0:.2e}")

    opt = torch.optim.Adam([
        {"params": [cloud.mu], "lr": mu_lr0},
        {"params": [cloud.L_raw, cloud.c_raw, cloud.a_raw, cloud.bg_a_raw, cloud.bg_c_raw], "lr": 0.05}])
    grad_acc = torch.zeros(a.n_gauss, device=dev)
    cnt = torch.zeros(a.n_gauss, device=dev)
    start, moved_total = 0, 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        cloud.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start, moved_total = ck["step"] + 1, ck.get("moved_total", 0)
        print(f"Resumed from {a.resume} at step {start}")

    val_ids = [0, len(te_f) // 2, len(te_f) - 1]
    times, bad_steps = [], 0
    clamp_L(cloud)
    pbar = tqdm(range(start, a.n_iters), initial=start, total=a.n_iters, dynamic_ncols=True)
    for step in pbar:
        t0 = time.time()
        opt.param_groups[0]["lr"] = mu_lr0 * (0.01 ** (step / a.n_iters))
        i = int(np.random.randint(len(tr_f)))
        stats = {}
        pred = rend.render(cloud, tr_pt[i], stats)
        m = torch.from_numpy(tr_m[i]).to(dev).float()
        target = torch.from_numpy(tr_f[i]).to(dev)
        loss, _ = compute_loss(pred * m, target * m, "ssim", 0.75, 7)          # as ultranerf_fan.py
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
            moved_total += respawn(cloud, opt, grad_acc, cnt)
            clamp_L(cloud)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)

        if step % a.i_print == 0:
            dt = float(np.mean(times[-a.i_print:]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
            pbar.set_postfix(loss=f"{loss.item():.4f}", visible=int(v.numel()),
                             patch=f"{stats['mean_patch']:.0f}px", gpu_gb=f"{mem:.1f}",
                             s_per_it=f"{dt:.3f}", eta_h=f"{(a.n_iters - step) * dt / 3600:.2f}")
        if step > 0 and step % a.i_weights == 0:
            torch.save({"step": step, "model": cloud.state_dict(), "optimizer": opt.state_dict(),
                        "moved_total": moved_total, "args": vars(a)}, os.path.join(out, f"ckpt_{step:06d}.pt"))
        if step % a.i_img == 0 or step == a.n_iters - 1:
            msg = []
            with torch.no_grad():
                for j in val_ids:
                    vp = rend.render(cloud, te_pt[j]).clamp(0, 1)
                    vm = torch.from_numpy(te_m[j]).to(dev) & (rend.inside > 0.5)
                    ps, ss = masked_scores(vp, torch.from_numpy(te_f[j]).to(dev), vm)
                    msg.append(f"{ps:.2f}dB/{ss:.3f}")
                    if j == val_ids[1]:
                        save_pair(os.path.join(out, "val", f"{step:06d}_test{j:03d}.png"),
                                  vp.cpu().numpy(), te_f[j], vm.cpu().numpy())
            tqdm.write(f"[step {step}] train loss {loss.item():.5f} | test frames {val_ids} PSNR/SSIM: "
                       f"{', '.join(msg)} | moved so far {moved_total:,}")

    torch.save({"step": a.n_iters - 1, "model": cloud.state_dict(), "optimizer": opt.state_dict(),
                "moved_total": moved_total, "args": vars(a)}, os.path.join(out, "ckpt_final.pt"))
    dt = float(np.mean(times)) if times else float("nan")
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
    json.dump({"iterations": len(times), "seconds_per_iteration": dt, "device": str(dev), "max_gpu_gb": mem},
              open(os.path.join(out, "timing.json"), "w"), indent=2)
    print(f"\nTraining done. {dt:.4f} s/iteration -> {dt * 30000 / 3600:.2f} h for 30k, "
          f"{dt * 100000 / 3600:.2f} h for 100k. Max GPU memory {mem:.2f} GB.")
    evaluate(cloud, rend, te_f, te_m, te_pt, os.path.join(out, "eval"), dev)


def build_parser():
    p = argparse.ArgumentParser(description="UltraGauss (our reimplementation) on fan-shaped freehand sweeps")
    p.add_argument("--data_root", default=str(BASE / "Dataset" / "ReMIND_sweeps" / "ReMIND-001_US_pre_dura"))
    p.add_argument("--train", default="freehand_AB_train")
    p.add_argument("--test", default="freehand_C_test")
    p.add_argument("--pose_file", default="poses.npy", help="training poses: poses.npy (true) or poses_tracked.npy")
    p.add_argument("--downsample", type=int, default=2, help="2 -> 0.25 mm pixels, same as Ultra-NeRF")
    p.add_argument("--basedir", default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--expname", default="ug_freehand")
    p.add_argument("--n_gauss", type=int, default=100_000)
    p.add_argument("--n_iters", type=int, default=30_000)
    p.add_argument("--unit_mm", type=float, default=20.0)
    p.add_argument("--n_beams", type=int, default=256, help="beams in the shadow step")
    p.add_argument("--densify_from", type=int, default=500)
    p.add_argument("--densify_until", type=int, default=15_000)
    p.add_argument("--i_print", type=int, default=100)
    p.add_argument("--i_img", type=int, default=1000)
    p.add_argument("--i_weights", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", default=None)
    p.add_argument("--eval_only", default=None, help="path to a checkpoint: skip training, just evaluate")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
