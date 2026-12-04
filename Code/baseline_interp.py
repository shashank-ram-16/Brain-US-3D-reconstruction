"""
baseline_interp.py
Classic baseline for the ReMIND fan sweeps: rebuild a 3D volume from the TRAINING frames,
then cut the TEST frames out of it and score them exactly like ultranerf_fan.py.

Method (standard freehand 3D ultrasound reconstruction):
  1. Empty grid aligned with the training probe: pixel size sideways/depth, sweep step along the sweep.
  2. PNN (pixel nearest neighbour): every real-data training pixel goes into its nearest voxel;
     several pixels in one voxel are averaged.
  3. Empty voxels are filled from neighbours (normalised Gaussian smoothing, small).
  4. Each test frame is cut from the volume at its pose with trilinear interpolation.
  5. Scores: the same masked_scores() and the same masks as Ultra-NeRF.

Two score sets are written:
  same_mask      : identical pixels to the Ultra-NeRF evaluation (direct comparison)
  covered_only   : only pixels that lie inside the region the training frames covered
                   (also computed for Ultra-NeRF if --ultranerf_renders is given)

Run (from the Code folder):
  python baseline_interp.py --expname baseline_straight
  python baseline_interp.py --expname baseline_straight_50 --train_stride 2
  add --ultranerf_renders runs/run1_straight_full840/eval/renders.npy to also score Ultra-NeRF on covered_only
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from tqdm import tqdm

from ultranerf_fan import BASE, load_sweep, pixel_probe_mm, fan_lookup_grid, masked_scores, save_pair


def mean_rotation(poses):
    """Average probe orientation of the training sweep (nearest rotation to the mean)."""
    U, _, Vt = np.linalg.svd(poses[:, :3, :3].mean(0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    return R


def to_grid(pts_ras, R, origin):
    """RAS points [n,3] -> grid-frame mm [n,3] (x sideways, y depth, z sweep)."""
    return (pts_ras - origin) @ R


def frame_points_ras(pose, x, y):
    """Probe-frame pixel mm (x, y) -> RAS [n,3]."""
    return x[:, None] * pose[:3, 0] + y[:, None] * pose[:3, 1] + pose[:3, 3]


def build_volume(frames, masks, poses, probe, grid, step_mm, sigma_vox):
    x, y = pixel_probe_mm(probe, grid)
    px = grid["pixel_mm"]
    R = mean_rotation(poses)
    origin = poses[0, :3, 3]
    spacing = np.array([px, px, step_mm])

    # bounds of all real-data training pixels in grid mm
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(len(frames)):
        g = to_grid(frame_points_ras(poses[i], x[masks[i]], y[masks[i]]), R, origin)
        lo, hi = np.minimum(lo, g.min(0)), np.maximum(hi, g.max(0))
    gmin = lo - 2 * spacing
    shape = np.ceil((hi + 2 * spacing - gmin) / spacing).astype(int) + 1    # (nx, ny, nz)
    print(f"Volume grid {shape[0]} x {shape[1]} x {shape[2]} voxels "
          f"({spacing[0]:.4f} x {spacing[1]:.4f} x {spacing[2]:.4f} mm), "
          f"{np.prod(shape) / 1e6:.1f} M voxels")

    n = int(np.prod(shape))
    total = np.zeros(n, np.float64)
    count = np.zeros(n, np.float64)
    for i in tqdm(range(len(frames)), desc="PNN: place training pixels"):
        m = masks[i]
        g = to_grid(frame_points_ras(poses[i], x[m], y[m]), R, origin)
        idx = np.rint((g - gmin) / spacing).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        flat = np.ravel_multi_index(idx[ok].T, shape)
        total += np.bincount(flat, weights=frames[i][m][ok], minlength=n)
        count += np.bincount(flat, minlength=n)
    total = total.reshape(shape).astype(np.float32)
    count = count.reshape(shape).astype(np.float32)
    hit = count > 0
    vol = np.zeros(shape, np.float32)
    vol[hit] = total[hit] / count[hit]
    print(f"Voxels filled directly by training pixels: {hit.mean() * 100:.1f}% of the grid")

    # hole filling: normalised Gaussian smoothing, used only where no pixel landed
    if sigma_vox > 0:
        sm_v = gaussian_filter(vol * hit, sigma_vox)
        sm_w = gaussian_filter(hit.astype(np.float32), sigma_vox)
        fill = (~hit) & (sm_w > 0.05)
        vol[fill] = sm_v[fill] / sm_w[fill]
        covered = hit | fill
        print(f"Extra voxels filled from neighbours: {fill.mean() * 100:.2f}% of the grid")
    else:
        covered = hit
    return vol, covered.astype(np.float32), dict(R=R, origin=origin, gmin=gmin, spacing=spacing)


def cut_frame(vol, covered, geo, pose, x, y):
    """Cut one fan frame (all pixels given by x, y) from the volume with trilinear interpolation."""
    g = to_grid(frame_points_ras(pose, x, y), geo["R"], geo["origin"])
    idx = ((g - geo["gmin"]) / geo["spacing"]).T                      # (3, n) fractional voxel index
    val = map_coordinates(vol, idx, order=1, mode="constant", cval=0.0)
    cov = map_coordinates(covered, idx, order=1, mode="constant", cval=0.0) > 0.5
    return val, cov


def build_parser():
    p = argparse.ArgumentParser(description="Interpolation baseline (PNN + trilinear)")
    p.add_argument("--data_root", type=str,
                   default=str(BASE / "Dataset" / "ReMIND_sweeps" / "ReMIND-001_US_pre_dura"))
    p.add_argument("--train", type=str, default="train_straight")
    p.add_argument("--test", type=str, default="test_tilted30")
    p.add_argument("--pose_file", type=str, default="poses.npy")
    p.add_argument("--train_stride", type=int, default=1)
    p.add_argument("--downsample", type=int, default=1, help="1 = full size, same as run 1")
    p.add_argument("--step_mm", type=float, default=None,
                   help="voxel size along the sweep; default = training frame spacing (0.5 mm x stride)")
    p.add_argument("--sigma_vox", type=float, default=1.0, help="hole-filling smoothing, in voxels")
    p.add_argument("--basedir", type=str, default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--expname", type=str, default="baseline_straight")
    p.add_argument("--ultranerf_renders", type=str, default=None,
                   help="renders.npy of an Ultra-NeRF run, to score it on the covered-only pixels too")
    return p


def main(args):
    outdir = os.path.join(args.basedir, args.expname, "eval")
    os.makedirs(outdir, exist_ok=True)
    root = Path(args.data_root)
    tr_f, tr_m, tr_p, probe, grid, tr_idx = load_sweep(root / args.train, args.pose_file,
                                                       args.train_stride, args.downsample)
    te_f, te_m, te_p, _, _, _ = load_sweep(root / args.test, "poses.npy", 1, args.downsample)
    step = args.step_mm or 0.5 * args.train_stride
    print(f"Train: {args.train} ({args.pose_file}), {len(tr_f)} frames | Test: {args.test}, {len(te_f)} frames"
          f" | picture {grid['h']} x {grid['w']}")

    vol, covered, geo = build_volume(tr_f, tr_m, tr_p, probe, grid, step, args.sigma_vox)
    x, y = pixel_probe_mm(probe, grid)
    _, inside = fan_lookup_grid(probe, grid, "cpu")
    inside = inside.numpy()
    xs, ys = x[inside], y[inside]

    # ---- sanity check: cut training frames back out ----
    chk = []
    for i in [0, len(tr_f) // 2, len(tr_f) - 1]:
        v, c = cut_frame(vol, covered, geo, tr_p[i], xs, ys)
        pred = np.zeros_like(tr_f[i]); pred[inside] = v
        msk = tr_m[i] & inside
        chk.append(masked_scores(torch.from_numpy(pred).clamp(0, 1), torch.from_numpy(tr_f[i]),
                                 torch.from_numpy(msk))[0])
    print("Sanity check, training frames cut back out (PSNR dB): " + ", ".join(f"{c:.1f}" for c in chk))
    if min(chk) < 30:
        if args.pose_file == "poses.npy" and "perturbed" not in args.train:
            raise RuntimeError("Training frames are not reproduced -- the volume is built wrong.")
        print("NOTE: training frames are not reproduced exactly. Expected here: wobbled frames do not lie "
              "on the grid planes, and with wrong (nominal) poses they are placed in the wrong spot.")

    un = np.load(args.ultranerf_renders) if args.ultranerf_renders else None
    if un is not None and un.shape != te_f.shape:
        raise ValueError(f"Ultra-NeRF renders {un.shape} do not match test frames {te_f.shape}")

    rows, renders = [], []
    for i in tqdm(range(len(te_f)), desc="cut + score test frames"):
        v, c = cut_frame(vol, covered, geo, te_p[i], xs, ys)
        pred = np.zeros_like(te_f[i]); pred[inside] = v
        cov = np.zeros_like(te_m[i]); cov[inside] = c
        msk = te_m[i] & inside
        tgt = torch.from_numpy(te_f[i])
        p_t = torch.from_numpy(pred).clamp(0, 1)
        r = {"frame": i, "covered_fraction": float((msk & cov).sum() / max(msk.sum(), 1))}
        r["same_mask_psnr"], r["same_mask_ssim"] = masked_scores(p_t, tgt, torch.from_numpy(msk))
        r["covered_psnr"], r["covered_ssim"] = masked_scores(p_t, tgt, torch.from_numpy(msk & cov))
        if un is not None:
            u_t = torch.from_numpy(un[i].astype(np.float32) / 255.0)
            r["ultranerf_covered_psnr"], r["ultranerf_covered_ssim"] = masked_scores(
                u_t, tgt, torch.from_numpy(msk & cov))
        rows.append(r)
        renders.append((255 * np.clip(pred, 0, 1)).astype(np.uint8))
        if i % 10 == 0:
            save_pair(os.path.join(outdir, f"test_{i:04d}.png"), pred, te_f[i], msk)

    def ms(k):
        a = np.array([r[k] for r in rows], float)
        return float(np.nanmean(a)), float(np.nanstd(a))
    summary = {"method": "PNN + normalised-Gaussian hole filling + trilinear slicing",
               "train": args.train, "pose_file": args.pose_file, "train_stride": args.train_stride,
               "train_frames_used": tr_idx.tolist(), "step_mm": step, "sigma_vox": args.sigma_vox,
               "n_frames": len(rows), "sanity_train_psnr": chk,
               "covered_fraction_mean": ms("covered_fraction")[0]}
    for k in ["same_mask_psnr", "same_mask_ssim", "covered_psnr", "covered_ssim"] + \
             (["ultranerf_covered_psnr", "ultranerf_covered_ssim"] if un is not None else []):
        summary[k + "_mean"], summary[k + "_std"] = ms(k)
    summary["per_frame"] = rows
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.save(os.path.join(outdir, "renders.npy"), np.stack(renders))

    print("\n================ RESULTS (test sweep) ================")
    print(f"{'Score':42s} {'PSNR (dB)':>16s} {'SSIM':>16s}")
    print(f"{'Baseline, same pixels as Ultra-NeRF':42s} "
          f"{summary['same_mask_psnr_mean']:7.2f} +/- {summary['same_mask_psnr_std']:5.2f} "
          f"{summary['same_mask_ssim_mean']:7.3f} +/- {summary['same_mask_ssim_std']:5.3f}")
    print(f"{'Baseline, covered pixels only':42s} "
          f"{summary['covered_psnr_mean']:7.2f} +/- {summary['covered_psnr_std']:5.2f} "
          f"{summary['covered_ssim_mean']:7.3f} +/- {summary['covered_ssim_std']:5.3f}")
    if un is not None:
        print(f"{'Ultra-NeRF, covered pixels only':42s} "
              f"{summary['ultranerf_covered_psnr_mean']:7.2f} +/- {summary['ultranerf_covered_psnr_std']:5.2f} "
              f"{summary['ultranerf_covered_ssim_mean']:7.3f} +/- {summary['ultranerf_covered_ssim_std']:5.3f}")
    print(f"Test pixels inside the training coverage: {summary['covered_fraction_mean'] * 100:.1f}% (mean)")
    print(f"Saved to {outdir}")


if __name__ == "__main__":
    main(build_parser().parse_args())
