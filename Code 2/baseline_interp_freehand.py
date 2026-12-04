"""
baseline_interp_freehand.py   (Code 2)
Interpolation baseline for the FREEHAND sweeps (make_sweeps_freehand.py).

It is Code/baseline_interp.py with two changes; everything else is imported from it, so the
volume building (PNN), the frame cutting and the scores are exactly the same code:
  1. Sanity check: freehand frames are wobbled and do not sit on the grid, so a low
     "training frame cut back out" score is printed as a note instead of stopping the run.
  2. --fill_mm : width (mm, same in every direction) of the normalised-Gaussian hole filling.
     The old script fills with 1 voxel (0.125 mm sideways, 0.5 mm along the sweep), far smaller
     than the 2-3 mm gaps between freehand frames. --fill_mm 0 keeps the old behaviour exactly.

Run (from the Code 2 folder), both runs, then compare:
  python baseline_interp_freehand.py --fill_mm 0   --expname baseline_freehand_fill0
  python baseline_interp_freehand.py --fill_mm 1.5 --expname baseline_freehand_fill1p5
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Code"))
import baseline_interp as old                                          # noqa: E402
from ultranerf_fan import BASE, load_sweep, pixel_probe_mm, fan_lookup_grid, masked_scores, save_pair  # noqa: E402

SANITY_PSNR = 30.0       # below this, the old script stopped; here it only prints a note


def build_volume_freehand(frames, masks, poses, probe, grid, step_mm, fill_mm, sigma_vox_old):
    """PNN volume from the old code, then hole filling of width fill_mm (mm) if fill_mm > 0."""
    if fill_mm <= 0:                                                    # old behaviour, unchanged
        return old.build_volume(frames, masks, poses, probe, grid, step_mm, sigma_vox_old)
    vol, hit, geo = old.build_volume(frames, masks, poses, probe, grid, step_mm, 0)  # PNN only
    hit = hit > 0.5
    sigma = fill_mm / geo["spacing"]                                    # mm -> voxels, per axis
    print(f"Hole filling: {fill_mm} mm = {np.round(sigma, 2)} voxels (x, y, z)")
    sm_v = gaussian_filter(vol * hit, sigma)
    sm_w = gaussian_filter(hit.astype(np.float32), sigma)
    fill = (~hit) & (sm_w > 0.05)
    vol[fill] = sm_v[fill] / sm_w[fill]
    print(f"Extra voxels filled from neighbours: {fill.mean() * 100:.2f}% of the grid")
    return vol, (hit | fill).astype(np.float32), geo


def build_parser():
    p = argparse.ArgumentParser(description="Interpolation baseline (PNN + hole filling) on freehand sweeps")
    p.add_argument("--data_root", type=str, default=str(BASE / "Dataset" / "ReMIND_sweeps" / "ReMIND-001_US_pre_dura"))
    p.add_argument("--train", type=str, default="freehand_AB_train")
    p.add_argument("--test", type=str, default="freehand_C_test")
    p.add_argument("--pose_file", type=str, default="poses.npy", help="poses.npy (true) or poses_tracked.npy")
    p.add_argument("--downsample", type=int, default=1)
    p.add_argument("--step_mm", type=float, default=0.5, help="grid voxel size along the mean sweep normal")
    p.add_argument("--fill_mm", type=float, default=1.5, help="hole-filling width in mm; 0 = old 1-voxel filling")
    p.add_argument("--sigma_vox", type=float, default=1.0, help="old filling width in voxels, used only if fill_mm = 0")
    p.add_argument("--basedir", type=str, default=str(Path(__file__).resolve().parent / "runs"))
    p.add_argument("--expname", type=str, default="baseline_freehand")
    p.add_argument("--ultranerf_renders", type=str, default=None,
                   help="renders.npy of an Ultra-NeRF run on the same test sweep, to score it on covered pixels too")
    return p


def main(args):
    outdir = os.path.join(args.basedir, args.expname, "eval")
    os.makedirs(outdir, exist_ok=True)
    root = Path(args.data_root)
    tr_f, tr_m, tr_p, probe, grid, _ = load_sweep(root / args.train, args.pose_file, 1, args.downsample)
    te_f, te_m, te_p, _, _, _ = load_sweep(root / args.test, "poses.npy", 1, args.downsample)   # test = true poses
    print(f"Train: {args.train} ({args.pose_file}), {len(tr_f)} frames | Test: {args.test}, {len(te_f)} frames"
          f" | picture {grid['h']} x {grid['w']}")

    vol, covered, geo = build_volume_freehand(tr_f, tr_m, tr_p, probe, grid, args.step_mm, args.fill_mm, args.sigma_vox)
    x, y = pixel_probe_mm(probe, grid)
    _, inside = fan_lookup_grid(probe, grid, "cpu")
    inside = inside.numpy()
    xs, ys = x[inside], y[inside]

    # ---- sanity check: cut training frames back out (a note, not a stop) ----
    chk = []
    for i in [0, len(tr_f) // 2, len(tr_f) - 1]:
        v, _ = old.cut_frame(vol, covered, geo, tr_p[i], xs, ys)
        pred = np.zeros_like(tr_f[i]); pred[inside] = v
        chk.append(masked_scores(torch.from_numpy(pred).clamp(0, 1), torch.from_numpy(tr_f[i]),
                                 torch.from_numpy(tr_m[i] & inside))[0])
    print("Sanity check, training frames cut back out (PSNR dB): " + ", ".join(f"{c:.1f}" for c in chk))
    if min(chk) < SANITY_PSNR:
        print(f"NOTE: below {SANITY_PSNR} dB. Expected for freehand frames (wobbled, off the grid planes), "
              "but if it is far lower (< 20 dB) the volume is built wrong -- stop and check.")

    un = np.load(args.ultranerf_renders) if args.ultranerf_renders else None
    if un is not None and un.shape != te_f.shape:
        raise ValueError(f"Ultra-NeRF renders {un.shape} do not match test frames {te_f.shape}")

    rows, renders = [], []
    for i in tqdm(range(len(te_f)), desc="cut + score test frames"):
        v, c = old.cut_frame(vol, covered, geo, te_p[i], xs, ys)
        pred = np.zeros_like(te_f[i]); pred[inside] = v
        cov = np.zeros_like(te_m[i]); cov[inside] = c
        msk = te_m[i] & inside
        tgt, p_t = torch.from_numpy(te_f[i]), torch.from_numpy(pred).clamp(0, 1)
        r = {"frame": i, "covered_fraction": float((msk & cov).sum() / max(msk.sum(), 1))}
        r["same_mask_psnr"], r["same_mask_ssim"] = masked_scores(p_t, tgt, torch.from_numpy(msk))
        r["covered_psnr"], r["covered_ssim"] = masked_scores(p_t, tgt, torch.from_numpy(msk & cov))
        if un is not None:
            u_t = torch.from_numpy(un[i].astype(np.float32) / 255.0)
            r["ultranerf_covered_psnr"], r["ultranerf_covered_ssim"] = masked_scores(u_t, tgt, torch.from_numpy(msk & cov))
        rows.append(r)
        renders.append((255 * np.clip(pred, 0, 1)).astype(np.uint8))
        if i % 10 == 0:
            save_pair(os.path.join(outdir, f"test_{i:04d}.png"), pred, te_f[i], msk)

    def ms(k):
        a = np.array([r[k] for r in rows], float)
        return float(np.nanmean(a)), float(np.nanstd(a))
    summary = {"method": "PNN + normalised-Gaussian hole filling + trilinear slicing (freehand version)",
               "train": args.train, "test": args.test, "pose_file": args.pose_file, "step_mm": args.step_mm,
               "fill_mm": args.fill_mm, "sigma_vox_if_fill0": args.sigma_vox, "n_frames": len(rows),
               "sanity_train_psnr": chk, "covered_fraction_mean": ms("covered_fraction")[0]}
    for k in ["same_mask_psnr", "same_mask_ssim", "covered_psnr", "covered_ssim"] + \
             (["ultranerf_covered_psnr", "ultranerf_covered_ssim"] if un is not None else []):
        summary[k + "_mean"], summary[k + "_std"] = ms(k)
    summary["per_frame"] = rows
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.save(os.path.join(outdir, "renders.npy"), np.stack(renders))

    print("\n================ RESULTS (test sweep) ================")
    print(f"{'Score':42s} {'PSNR (dB)':>16s} {'SSIM':>16s}")
    for lab, k in [("Baseline, same pixels as Ultra-NeRF", "same_mask"), ("Baseline, covered pixels only", "covered")] + \
                  ([("Ultra-NeRF, covered pixels only", "ultranerf_covered")] if un is not None else []):
        print(f"{lab:42s} {summary[k + '_psnr_mean']:7.2f} +/- {summary[k + '_psnr_std']:5.2f} "
              f"{summary[k + '_ssim_mean']:7.3f} +/- {summary[k + '_ssim_std']:5.3f}")
    print(f"Test pixels inside the training coverage: {summary['covered_fraction_mean'] * 100:.1f}% (mean)")
    print(f"Old straight sweep for reference: about 42 dB. Saved to {outdir}")


if __name__ == "__main__":
    main(build_parser().parse_args())
