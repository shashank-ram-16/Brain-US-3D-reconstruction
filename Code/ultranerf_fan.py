"""
ultranerf_fan.py
Ultra-NeRF for CURVILINEAR (fan-shaped) ultrasound frames, trained directly on fan pictures.

What changes compared with ultranerf.py (the verified linear-probe port):
  - rays fan out from the apex instead of running parallel        -> make_fan_rays()
  - samples run from the probe face (r_in) to the deepest point    -> make_fan_rays()
  - the rendered ray x depth grid is placed into the fan picture   -> fan_lookup_grid() + to_fan()
    with grid_sample (gradients still flow), then compared with the real fan frame
  - the loss and the scores only use real-data pixels (masks.npy)
  - testing uses a separate sweep (e.g. the tilted 30 degree sweep = new views)

What does NOT change: the MLP, the positional encoding and the physics renderer
(attenuation, reflection, speckle, PSF). They are imported from ultranerf.py.

Data (made by make_sweeps.py), one folder per sweep:
  frames.npy [N, H, W] uint8 fan pictures      masks.npy [N, H, W] bool, True = real data
  poses.npy  [N, 4, 4] probe -> RAS (mm)        probe.json fan geometry (apex, radii, angle, pixel size)

Run (from the Code folder):
  smoke : python ultranerf_fan.py --expname smoke --n_iters 2000
  full  : python ultranerf_fan.py --expname straight_full
  50 %  : python ultranerf_fan.py --expname straight_50 --train_stride 2
  pose error : python ultranerf_fan.py --expname pert_nominal --train train_perturbed5 --pose_file poses_nominal.npy
  evaluate only : python ultranerf_fan.py --expname straight_full --eval_only --resume runs/straight_full/ckpt_final.pt
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ultranerf import (Embedder, UltraNeRFMLP, gaussian_kernel, render_ultrasound,
                       compute_loss, to8b, save_maps, ms_ssim)

BASE = Path(__file__).resolve().parent.parent          # ...\Project Brain US reconstruction


# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------

def load_sweep(folder, pose_file="poses.npy", stride=1, downsample=2):
    """Load one sweep and shrink it by `downsample` (2 -> 0.25 mm pixels).

    Returns frames [N, h, w] float 0..1, masks [N, h, w] bool, poses [N, 4, 4] (mm),
    probe dict, and grid dict describing the shrunken picture.
    """
    folder = Path(folder)
    frames = np.load(folder / "frames.npy")
    masks = np.load(folder / "masks.npy")
    poses = np.load(folder / pose_file).astype(np.float64)
    probe = json.loads((folder / "probe.json").read_text())
    if not (len(frames) == len(masks) == len(poses)):
        raise ValueError(f"{folder}: {len(frames)} frames, {len(masks)} masks, {len(poses)} poses")
    idx = np.arange(0, len(frames), stride)
    frames, masks, poses = frames[idx], masks[idx], poses[idx]

    f = torch.from_numpy(frames).float()[:, None] / 255.0                    # [N,1,H,W]
    m = torch.from_numpy(masks).float()[:, None]
    if downsample > 1:
        f = F.avg_pool2d(f, downsample, ceil_mode=True)
        # a shrunken pixel counts as real data only if all its small pixels were real
        m = F.avg_pool2d(m, downsample, ceil_mode=True) > 0.999
    else:
        m = m > 0.5
    frames, masks = f[:, 0].numpy(), m[:, 0].numpy()

    px = probe["pixel_mm"]
    grid = dict(h=frames.shape[1], w=frames.shape[2], downsample=downsample,
                pixel_mm=px * downsample,
                # centre of shrunken pixel (r, c) sits at original row d*r + (d-1)/2
                row0=(downsample - 1) / 2.0, col0=(downsample - 1) / 2.0)
    return frames, masks, poses, probe, grid, idx


def pixel_probe_mm(probe, grid):
    """Probe-frame (x sideways, y depth below apex) in mm for every shrunken pixel. [h, w] each."""
    d, px = grid["downsample"], probe["pixel_mm"]
    r, c = np.mgrid[0:grid["h"], 0:grid["w"]]
    x = (d * c + grid["col0"] - probe["apex_col_px"]) * px
    y = (d * r + grid["row0"] - probe["apex_row_px"]) * px
    return x, y


# ----------------------------------------------------------------------------
# 2. FAN RAYS  (replaces get_rays_us_linear)
# ----------------------------------------------------------------------------

def ray_angles_radii(probe, n_rays, n_samples):
    h = np.radians(probe["half_angle_deg"])
    theta = np.linspace(-h, h, n_rays)                                  # [n_rays] rad
    radius = np.linspace(probe["r_in_mm"], probe["r_out_mm"], n_samples)  # [n_samples] mm
    return theta, radius


def make_fan_rays(pose_mm, theta, radius, centre_mm, device):
    """3D sample points of every ray, in metres, scene centred.

    pose_mm [4,4] probe -> RAS (mm), apex at the probe origin.
    A ray at angle theta points along sin(theta)*X + cos(theta)*Y (X sideways, Y depth).
    Its samples sit at distance `radius` from the apex: from the probe face to the deepest point.
    Returns pts [n_rays, n_samples, 3] (m) and z_vals [n_rays, n_samples] (m, distance along ray).
    """
    pose = torch.as_tensor(pose_mm, dtype=torch.float32, device=device)
    th = torch.as_tensor(theta, dtype=torch.float32, device=device)
    rad = torch.as_tensor(radius, dtype=torch.float32, device=device)
    X, Y, apex = pose[:3, 0], pose[:3, 1], pose[:3, 3]
    dirs = torch.sin(th)[:, None] * X + torch.cos(th)[:, None] * Y        # [n_rays, 3] unit
    pts_mm = apex + dirs[:, None, :] * rad[None, :, None]                # [n_rays, n_samples, 3]
    centre = torch.as_tensor(centre_mm, dtype=torch.float32, device=device)
    pts = (pts_mm - centre) * 0.001                                      # mm -> m, centred
    z_vals = ((rad - rad[0]) * 0.001).expand(len(th), len(rad))          # from the probe face
    return pts, z_vals


# ----------------------------------------------------------------------------
# 3. FROM RAYS TO THE FAN PICTURE
# ----------------------------------------------------------------------------

def fan_lookup_grid(probe, grid, device):
    """For every fan-picture pixel: which ray (angle) and which sample (depth) it reads.

    Returns sampling grid [1, h, w, 2] for grid_sample, and the fan-shape mask [h, w].
    """
    x, y = pixel_probe_mm(probe, grid)
    r = np.hypot(x, y)
    th = np.arctan2(x, y)
    h = np.radians(probe["half_angle_deg"])
    gx = 2.0 * (r - probe["r_in_mm"]) / (probe["r_out_mm"] - probe["r_in_mm"]) - 1.0   # depth axis
    gy = th / h                                                                         # ray axis
    inside = (np.abs(gx) <= 1) & (np.abs(gy) <= 1)
    g = np.stack([gx, gy], -1)[None].astype(np.float32)
    return torch.from_numpy(g).to(device), torch.from_numpy(inside).to(device)


def to_fan(intensity, lookup, inside):
    """intensity [n_rays, n_samples] -> fan picture [h, w]. Bilinear, differentiable."""
    img = F.grid_sample(intensity[None, None], lookup, mode="bilinear",
                        padding_mode="zeros", align_corners=True)[0, 0]
    return img * inside


def render_fan_frame(model, embedder, pose_mm, theta, radius, centre_mm, kernel,
                     lookup, inside, device, chunk=0):
    pts, z_vals = make_fan_rays(pose_mm, theta, radius, centre_mm, device)
    flat = pts.reshape(-1, 3)
    if chunk and chunk > 0:
        raw = torch.cat([model(embedder(flat[i:i + chunk])) for i in range(0, len(flat), chunk)])
    else:
        raw = model(embedder(flat))
    out = render_ultrasound(raw.reshape(pts.shape[0], pts.shape[1], -1), z_vals, kernel)
    out["fan"] = to_fan(out["intensity_map"], lookup, inside)
    return out


# ----------------------------------------------------------------------------
# 4. SCORES (real-data pixels only)
# ----------------------------------------------------------------------------

def _gauss_win(size=11, sigma=1.5, device="cpu"):
    r = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-r ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def masked_scores(pred, target, mask):
    """PSNR and SSIM over pixels where mask is True. pred/target [h, w] in 0..1."""
    m = mask.float()
    mse = ((pred - target) ** 2 * m).sum() / m.sum().clamp(min=1)
    psnr = 10 * torch.log10(1.0 / mse.clamp(min=1e-10))
    w = _gauss_win(device=pred.device)
    p, t = pred[None, None], target[None, None]
    mu_p, mu_t = F.conv2d(p, w, padding=5), F.conv2d(t, w, padding=5)
    s_pp = F.conv2d(p * p, w, padding=5) - mu_p ** 2
    s_tt = F.conv2d(t * t, w, padding=5) - mu_t ** 2
    s_pt = F.conv2d(p * t, w, padding=5) - mu_p * mu_t
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    smap = ((2 * mu_p * mu_t + C1) * (2 * s_pt + C2)) / ((mu_p ** 2 + mu_t ** 2 + C1) * (s_pp + s_tt + C2))
    # only score windows lying fully inside real data
    m_in = F.conv2d(m[None, None], torch.ones_like(w), padding=5)[0, 0] >= w.numel() - 0.5
    ssim = smap[0, 0][m_in].mean() if m_in.any() else torch.tensor(float("nan"))
    return float(psnr), float(ssim)


def save_pair(path, pred, target, mask):
    gap = np.ones((pred.shape[0], 6), dtype=np.float32)
    imageio.imwrite(path, to8b(np.concatenate([pred * mask, gap, target * mask], axis=1)))


# ----------------------------------------------------------------------------
# 5. CHECKS RUN AT START
# ----------------------------------------------------------------------------

def geometry_check(probe, grid, pose_mm, theta, radius, centre_mm, device):
    """(a) The fan pixel at x=0, y=40 mm must read the centre ray at radius 40 mm.
       (b) That ray point in 3D must equal pose @ (0, 40, 0, 1)."""
    lookup, _ = fan_lookup_grid(probe, grid, device)
    x, y = pixel_probe_mm(probe, grid)
    rr, cc = np.unravel_index(np.argmin((x - 0) ** 2 + (y - 40) ** 2), x.shape)
    gx, gy = lookup[0, rr, cc].tolist()
    exp_gx = 2 * (np.hypot(x[rr, cc], y[rr, cc]) - probe["r_in_mm"]) / (probe["r_out_mm"] - probe["r_in_mm"]) - 1
    ok_a = abs(gx - exp_gx) < 1e-4 and abs(gy - np.arctan2(x[rr, cc], y[rr, cc]) / np.radians(probe["half_angle_deg"])) < 1e-4
    pts, _ = make_fan_rays(pose_mm, np.array([0.0]), np.array([40.0]), centre_mm, device)
    expect = ((pose_mm @ np.array([0, 40, 0, 1.0]))[:3] - centre_mm) * 0.001
    err_mm = float(np.abs(pts[0, 0].cpu().numpy() - expect).max() * 1000)
    ok_b = err_mm < 1e-3
    print(f"Geometry check: pixel->ray lookup {'OK' if ok_a else 'FAILED'}, "
          f"ray point vs pose error {err_mm:.2e} mm {'OK' if ok_b else 'FAILED'}")
    if not (ok_a and ok_b):
        raise RuntimeError("Geometry check failed -- do not train.")


# ----------------------------------------------------------------------------
# 6. ARGUMENTS
# ----------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Ultra-NeRF for fan-shaped (curvilinear) frames")
    p.add_argument("--data_root", type=str,
                   default=str(BASE / "Dataset" / "ReMIND_sweeps" / "ReMIND-001_US_pre_dura"))
    p.add_argument("--train", type=str, default="train_straight")
    p.add_argument("--test", type=str, default="test_tilted30")
    p.add_argument("--pose_file", type=str, default="poses.npy",
                   help="training poses; poses_nominal.npy = pose-error experiment")
    p.add_argument("--train_stride", type=int, default=1, help="2 = every 2nd frame (50% coverage)")
    p.add_argument("--downsample", type=int, default=2, help="2 -> 0.25 mm pixels")
    p.add_argument("--basedir", type=str, default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--expname", type=str, default="fan_ultranerf")
    # rays
    p.add_argument("--n_rays", type=int, default=256)
    p.add_argument("--n_samples", type=int, default=512)
    # model (same as the original)
    p.add_argument("--netdepth", type=int, default=8)
    p.add_argument("--netwidth", type=int, default=128)
    p.add_argument("--multires", type=int, default=10)
    p.add_argument("--init", type=str, default="torch", choices=["torch", "glorot"])
    # training (same defaults as the original)
    p.add_argument("--n_iters", type=int, default=200000)
    p.add_argument("--lrate", type=float, default=1e-4)
    p.add_argument("--lrate_decay", type=int, default=250)
    p.add_argument("--loss", type=str, default="ssim", choices=["l2", "ssim"])
    p.add_argument("--ssim_lambda", type=float, default=0.75)
    p.add_argument("--ssim_filter_size", type=int, default=7)
    p.add_argument("--chunk", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    # logging
    p.add_argument("--i_print", type=int, default=200)
    p.add_argument("--i_img", type=int, default=2000, help="render 3 test frames every N steps")
    p.add_argument("--i_weights", type=int, default=5000)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--eval_only", action="store_true")
    return p


# ----------------------------------------------------------------------------
# 7. EVALUATION ON THE TEST SWEEP
# ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, embedder, test, theta, radius, centre_mm, kernel, lookup, inside,
             device, outdir, chunk):
    frames, masks, poses = test["frames"], test["masks"], test["poses"]
    model.eval()
    rows, preds = [], []
    os.makedirs(outdir, exist_ok=True)
    for i in tqdm(range(len(frames)), desc="evaluate test sweep"):
        out = render_fan_frame(model, embedder, poses[i], theta, radius, centre_mm, kernel,
                               lookup, inside, device, chunk=chunk or 65536)
        pred = out["fan"].clamp(0, 1)
        tgt = torch.from_numpy(frames[i]).to(device)
        msk = torch.from_numpy(masks[i]).to(device) & inside
        psnr, ssim = masked_scores(pred, tgt, msk)
        rows.append({"frame": i, "psnr": psnr, "ssim": ssim})
        p_np = pred.cpu().numpy(); preds.append((255 * p_np).astype(np.uint8))
        if i % 10 == 0:
            save_pair(os.path.join(outdir, f"test_{i:04d}.png"), p_np, frames[i], msk.cpu().numpy())
    model.train()
    ps = np.array([r["psnr"] for r in rows]); ss = np.array([r["ssim"] for r in rows])
    summary = {"n_frames": len(rows), "psnr_mean": float(ps.mean()), "psnr_std": float(ps.std()),
               "ssim_mean": float(np.nanmean(ss)), "ssim_std": float(np.nanstd(ss)),
               "scored_pixels": "real-data pixels only (masks.npy), fan frames at the training resolution",
               "per_frame": rows}
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.save(os.path.join(outdir, "renders.npy"), np.stack(preds))
    print(f"Test sweep ({len(rows)} frames): PSNR {summary['psnr_mean']:.2f} +/- {summary['psnr_std']:.2f} dB, "
          f"SSIM {summary['ssim_mean']:.4f} +/- {summary['ssim_std']:.4f}")
    return summary


# ----------------------------------------------------------------------------
# 8. TRAIN
# ----------------------------------------------------------------------------

def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    if args.device == "cuda" and device.type == "cpu":
        print("WARNING: CUDA not available, running on CPU (only useful for a quick test).")
    if args.loss == "ssim" and ms_ssim is None:
        raise ImportError("--loss ssim needs pytorch_msssim: pip install pytorch_msssim")

    outdir = os.path.join(args.basedir, args.expname)
    os.makedirs(os.path.join(outdir, "val"), exist_ok=True)

    root = Path(args.data_root)
    tr_f, tr_m, tr_p, probe, grid, tr_idx = load_sweep(root / args.train, args.pose_file,
                                                       args.train_stride, args.downsample)
    te_f, te_m, te_p, probe_te, _, _ = load_sweep(root / args.test, "poses.npy", 1, args.downsample)
    for k in ("r_in_mm", "r_out_mm", "half_angle_deg", "apex_row_px", "apex_col_px", "pixel_mm"):
        if abs(probe[k] - probe_te[k]) > 1e-6:
            raise ValueError(f"train and test sweeps use different fans ({k})")
    centre_mm = tr_p[:, :3, 3].mean(0)            # centre the scene on the training probe positions
    print(f"Train: {args.train} ({args.pose_file}), {len(tr_f)} frames (stride {args.train_stride})"
          f" | Test: {args.test}, {len(te_f)} frames | picture {grid['h']} x {grid['w']}"
          f" at {grid['pixel_mm']:.4f} mm")

    theta, radius = ray_angles_radii(probe, args.n_rays, args.n_samples)
    lookup, inside = fan_lookup_grid(probe, grid, device)
    geometry_check(probe, grid, tr_p[len(tr_p) // 2], theta, radius, centre_mm, device)

    run_info = dict(vars(args), centre_mm=centre_mm.tolist(), train_frames_used=tr_idx.tolist(),
                    picture=dict(grid), ray_spacing_deg=float(np.degrees(theta[1] - theta[0])),
                    sample_spacing_mm=float(radius[1] - radius[0]))
    with open(os.path.join(outdir, "args.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    embedder = Embedder(args.multires).to(device)
    model = UltraNeRFMLP(args.netdepth, args.netwidth, embedder.out_dim, 5).to(device)
    if args.init == "glorot":
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    kernel = gaussian_kernel(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lrate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1 ** (1.0 / (args.lrate_decay * 1000)))

    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        if not args.eval_only:
            optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
            start = ck["step"] + 1
        print(f"Loaded {args.resume} (step {ck['step']})")

    test = dict(frames=te_f, masks=te_m, poses=te_p)
    if args.eval_only:
        evaluate(model, embedder, test, theta, radius, centre_mm, kernel, lookup, inside,
                 device, os.path.join(outdir, "eval"), args.chunk)
        return

    tr_frames = torch.from_numpy(tr_f).to(device)
    tr_masks = torch.from_numpy(tr_m).to(device) & inside
    val_ids = [0, len(te_f) // 2, len(te_f) - 1]

    timings = []
    pbar = tqdm(range(start, args.n_iters), initial=start, total=args.n_iters, dynamic_ncols=True)
    for step in pbar:
        t0 = time.time()
        i = int(np.random.randint(len(tr_f)))
        out = render_fan_frame(model, embedder, tr_p[i], theta, radius, centre_mm, kernel,
                               lookup, inside, device, chunk=args.chunk)
        m = tr_masks[i].float()
        total, parts = compute_loss(out["fan"] * m, tr_frames[i] * m, args.loss,
                                    args.ssim_lambda, args.ssim_filter_size)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step(); scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(time.time() - t0)

        if step % args.i_print == 0:
            dt = float(np.mean(timings[-args.i_print:]))
            pbar.set_postfix(loss=f"{total.item():.5f}", s_per_it=f"{dt:.3f}",
                             eta_h=f"{(args.n_iters - step) * dt / 3600:.1f}")

        if step % args.i_img == 0 or step == args.n_iters - 1:
            model.eval()
            with torch.no_grad():
                msg = []
                for j in val_ids:
                    vo = render_fan_frame(model, embedder, te_p[j], theta, radius, centre_mm, kernel,
                                          lookup, inside, device, chunk=args.chunk or 65536)
                    vp = vo["fan"].clamp(0, 1)
                    vm = torch.from_numpy(te_m[j]).to(device) & inside
                    psnr, ssim = masked_scores(vp, torch.from_numpy(te_f[j]).to(device), vm)
                    msg.append(f"{psnr:.2f}dB/{ssim:.3f}")
                    save_pair(os.path.join(outdir, "val", f"{step:06d}_test{j:03d}.png"),
                              vp.cpu().numpy(), te_f[j], vm.cpu().numpy())
                save_maps(os.path.join(outdir, "val", f"{step:06d}_maps_rays_x_depth"), vo)
            model.train()
            tqdm.write(f"[step {step}] train loss {total.item():.5f} | test frames {val_ids} "
                       f"PSNR/SSIM: {', '.join(msg)}")

        if step % args.i_weights == 0 and step > 0:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "args": run_info},
                       os.path.join(outdir, f"ckpt_{step:06d}.pt"))

    torch.save({"step": args.n_iters - 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "args": run_info},
               os.path.join(outdir, "ckpt_final.pt"))
    dt = float(np.mean(timings)) if timings else float("nan")
    with open(os.path.join(outdir, "timing.json"), "w") as f:
        json.dump({"iterations": len(timings), "seconds_per_iteration": dt,
                   "hours_for_200k": 200000 * dt / 3600, "device": str(device)}, f, indent=2)
    print(f"\nTraining done. {dt:.4f} s/iteration -> {200000 * dt / 3600:.2f} h for 200k.")
    evaluate(model, embedder, test, theta, radius, centre_mm, kernel, lookup, inside,
             device, os.path.join(outdir, "eval"), args.chunk)


if __name__ == "__main__":
    main(build_parser().parse_args())
