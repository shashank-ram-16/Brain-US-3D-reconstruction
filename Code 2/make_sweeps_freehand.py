"""
make_sweeps_freehand.py   (Code 2)
Cut realistic, freehand-like ultrasound sweeps out of one ReMIND 3D ultrasound volume.

Output folders (inside Dataset/ReMIND_sweeps/<volume>/, next to the old sweeps, which are not touched):
  freehand_A         training sweep A: probe as in the original scan, moves along the contact strip
  freehand_B         training sweep B: probe turned ~80 deg, moves sideways across the strip
  freehand_AB_train  A and B joined into one training set (Ultra-NeRF reads one training folder)
  freehand_C_test    test sweep C: probe turned 45 deg, never used for training
  freehand_checks    gap/wobble plots, coverage map, novelty table, settings.json

Every frame folder holds: frames.npy, masks.npy, poses.npy (TRUE poses), poses_tracked.npy
(true pose + small tracker error), probe.json, frames.csv, fan_png/ -- the same format the old
sweeps use, so ultranerf_fan.py can read them unchanged.

The helper functions (load volume, measure fan, fan pixel grid, cut one frame, build a pose)
are imported from Code/make_sweeps.py, so old and new sweeps share one pose convention:
  pose @ [x_mm, y_mm, 0, 1] = RAS point; x sideways, y depth from the fan apex, origin at the apex.

Run:  python make_sweeps_freehand.py                 (writes into the Dataset folder)
      python make_sweeps_freehand.py --out_root D:/tmp/test   (writes somewhere else, for a trial)
Needs: numpy, scipy, pynrrd, pillow, matplotlib, tqdm
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent              # ...\Project Brain US reconstruction
sys.path.insert(0, str(BASE / "Code"))
import make_sweeps as old                                   # noqa: E402  (old script, only its helpers are used)

# ================================ SETTINGS ================================
VOLUME_NAME = "ReMIND-001_US_pre_dura"
VOLUME_PATH = BASE / "Dataset" / "ReMIND_nrrd" / f"{VOLUME_NAME}.nrrd"
OUT_ROOT = BASE / "Dataset" / "ReMIND_sweeps" / VOLUME_NAME
SEED = 0

# One fixed N13C5 fan for every volume: median of the 14 downloaded volumes (fan check, 4 Dec 2026)
FAN = dict(half_angle_deg=34.5, r_in_mm=24.0, r_out_mm=24.0 + 65.0)

# Contact strip = where the original probe face touched (28 mm wide, whole block long)
FACE_HALF_MM = 14.0       # half of the probe-face length
CONTACT_TOL_MM = 2.0      # how far a face end may stick out of the strip
MIN_VALID = 0.6           # keep a frame only if >= 60% of its fan pixels hold real data

# Hand and tracker (ASSUMED values -- to be agreed with the guide)
TREMOR_DEG = 0.2          # small fast hand shake, per frame, on rock / tilt / twist
TRACK_SD_MM = 0.3         # tracker error added to make poses_tracked.npy
TRACK_SD_DEG = 0.3

# start / end = (sideways mm from strip centre, along-strip mm from the first stored slice)
SWEEPS = {
    "freehand_A":      dict(role="train", twist_deg=0.0,  start=(0.0, 25.0),  end=(0.0, 85.0),
                            gap_mm=(0.5, 3.0), bend_mm=1.0, drift_deg=3.0),
    "freehand_B":      dict(role="train", twist_deg=80.0, start=(-11.0, 52.0), end=(11.0, 52.0),
                            gap_mm=(0.5, 2.0), bend_mm=1.0, drift_deg=3.0),
    "freehand_C_test": dict(role="test",  twist_deg=45.0, start=(-3.0, 38.0),  end=(3.0, 72.0),
                            gap_mm=(0.5, 2.5), bend_mm=0.8, drift_deg=3.0),
}
N_ANCHORS = 5             # anchor points of the smooth path (ends included)
COVER_CELL_MM = 1.0       # cell size of the coverage map
NEAR_COPY_DEG = 10.0      # a test frame is a near-copy if a training frame is within
NEAR_COPY_MM = 2.0        #   10 deg AND 2 mm of it
SAVE_PNG = True
# ==========================================================================

I_HAT, J_HAT, K_HAT = np.eye(3)      # volume axes in mm-space: sideways (cols), depth (rows), slices


def smooth01(rng, n, width):
    """Smooth random curve of n points, scaled to 0..1."""
    z = gaussian_filter1d(rng.normal(size=n), width, mode="nearest")
    return (z - z.min()) / (z.max() - z.min() + 1e-12)


def smooth_signed(rng, n, amp, width):
    """Smooth random curve of n points, largest absolute value = amp."""
    z = gaussian_filter1d(rng.normal(size=n), max(width, 1.0), mode="nearest")
    z -= z.mean()
    return z / (np.abs(z).max() + 1e-12) * amp


def plan_path(cfg, rng):
    """Steps 2-4: face-centre positions (side, along) with a smooth bend and uneven gaps."""
    p0, p1 = np.array(cfg["start"], float), np.array(cfg["end"], float)
    L = np.linalg.norm(p1 - p0)
    d = (p1 - p0) / L
    normal = np.array([-d[1], d[0]])                                   # sideways to the path
    f_anchor = np.linspace(0, 1, N_ANCHORS)
    off_anchor = rng.uniform(-cfg["bend_mm"], cfg["bend_mm"], N_ANCHORS)
    off_anchor[[0, -1]] = 0.0                                          # path starts and ends where asked
    bend = CubicSpline(f_anchor, off_anchor)
    speed = smooth01(rng, 1000, 120)                                   # hand speed along the path, 0..1
    gmin, gmax = cfg["gap_mm"]
    s, pos = 0.0, []
    while s <= L:
        pos.append(s)
        s += gmin + (gmax - gmin) * speed[int(min(s / L, 1) * 999)]
    f = np.array(pos) / L
    return p0[None] + f[:, None] * (p1 - p0)[None] + bend(f)[:, None] * normal[None]


def probe_axes(twist_deg, rock, tilt, twist):
    """Step 1 + 5: probe axes X (sideways), Y (depth), Z (plane normal) after turning and wobble."""
    t = np.radians(twist_deg)
    X = np.cos(t) * I_HAT + np.sin(t) * K_HAT
    Y = J_HAT.copy()
    Z = -np.sin(t) * I_HAT + np.cos(t) * K_HAT
    X, Y, Z = (old.rotate(v, X, rock) for v in (X, Y, Z))             # rock: tip forward / back
    X, Y, Z = (old.rotate(v, Z, tilt) for v in (X, Y, Z))             # tilt: roll sideways
    X, Y, Z = (old.rotate(v, Y, twist) for v in (X, Y, Z))            # twist: turn like a key
    return X, Y, Z


def make_sweep(name, cfg, rng, ctx):
    """Steps 1-7 for one sweep. Returns a dict with everything that was kept."""
    path = plan_path(cfg, rng)
    n = len(path)
    w = n / 4
    drift = np.stack([smooth_signed(rng, n, cfg["drift_deg"], w) for _ in range(3)], 1)
    angles = drift + rng.normal(0, TREMOR_DEG, (n, 3))                 # columns: rock, tilt, twist
    xs, ys = ctx["x"][ctx["fan_mask"]], ctx["y"][ctx["fan_mask"]]
    H, W = ctx["grid"]["H"], ctx["grid"]["W"]
    out = dict(frames=[], masks=[], poses=[], tracked=[], rows=[], axes=[], apex=[], face=[])
    for k in tqdm(range(n), desc=name):
        side, along = path[k]
        face = np.array([ctx["i_c"] + side, ctx["j_face"], along])     # centre of the probe face (mm-space)
        X, Y, Z = probe_axes(cfg["twist_deg"], *angles[k])
        # Step 6: contact check -- both ends of the probe face must stay on the strip
        ends = [face + e * FACE_HALF_MM * X for e in (-1, 1)]
        if any(abs(p[0] - ctx["i_c"]) > FACE_HALF_MM + CONTACT_TOL_MM or
               not -CONTACT_TOL_MM <= p[2] <= ctx["k_max"] + CONTACT_TOL_MM for p in ends):
            continue
        apex = face - FAN["r_in_mm"] * Y                               # fan apex lies above the face
        val, has = old.cut_frame(ctx["vol"], ctx["data"], ctx["spacing"], apex, X, Y, xs, ys)
        frac = float(has.mean())
        if frac < MIN_VALID:
            continue
        img = np.zeros((H, W), np.uint8)
        msk = np.zeros((H, W), bool)
        img[ctx["fan_mask"]] = np.clip(np.rint(val * has), 0, 255).astype(np.uint8)
        msk[ctx["fan_mask"]] = has
        # Step 7: true pose, and a tracked pose with small random error
        e = rng.normal(0, TRACK_SD_DEG, 3)
        Xt, Yt, Zt = X, Y, Z
        for axis, a in zip((X, Y, Z), e):
            Xt, Yt, Zt = (old.rotate(v, axis, a) for v in (Xt, Yt, Zt))
        apex_t = apex + rng.normal(0, TRACK_SD_MM, 3)
        out["frames"].append(img); out["masks"].append(msk)
        out["poses"].append(old.pose_ras(ctx["origin"], ctx["axes"], apex, X, Y, Z))
        out["tracked"].append(old.pose_ras(ctx["origin"], ctx["axes"], apex_t, Xt, Yt, Zt))
        out["axes"].append((X, Y, Z)); out["apex"].append(apex); out["face"].append(face)
        out["rows"].append(dict(frame=len(out["frames"]) - 1, tried=k, side_mm=side, along_mm=along,
                                rock_deg=angles[k, 0], tilt_deg=angles[k, 1], twist_dev_deg=angles[k, 2],
                                angle_to_stored_slices_deg=float(np.degrees(np.arccos(min(1, abs(Z @ K_HAT))))),
                                valid_fraction=frac))
    faces = np.array(out["face"])
    gaps = np.r_[np.nan, np.linalg.norm(np.diff(faces, axis=0), axis=1)]
    for r, g in zip(out["rows"], gaps):
        r["gap_mm"] = g
    return out


def save_sweep(folder, sw, probe, png=True):
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "frames.npy", np.stack(sw["frames"]))
    np.save(folder / "masks.npy", np.stack(sw["masks"]))
    np.save(folder / "poses.npy", np.stack(sw["poses"]))
    np.save(folder / "poses_tracked.npy", np.stack(sw["tracked"]))
    (folder / "probe.json").write_text(json.dumps(probe, indent=2))
    with open(folder / "frames.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(sw["rows"][0].keys()))
        wr.writeheader()
        for r in sw["rows"]:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if png:
        (folder / "fan_png").mkdir(exist_ok=True)
        for i, img in enumerate(sw["frames"]):
            Image.fromarray(img).save(folder / "fan_png" / f"{i:04d}.png")


def fan_points(sw, i, ctx, step=4):
    """mm-space points of every 4th fan pixel of frame i that holds data."""
    keep = np.zeros_like(ctx["fan_mask"])
    keep[::step, ::step] = True
    sel = ctx["fan_mask"] & keep & sw["masks"][i]
    X, Y, _ = sw["axes"][i]
    return sw["apex"][i][None] + ctx["x"][sel][:, None] * X[None] + ctx["y"][sel][:, None] * Y[None]


def coverage(sw, ctx, shape):
    """How many frames of this sweep pass through each COVER_CELL_MM cell."""
    count = np.zeros(shape, np.int16)
    for i in tqdm(range(len(sw["frames"])), desc="coverage", leave=False):
        c = np.floor(fan_points(sw, i, ctx) / COVER_CELL_MM).astype(int)
        c = c[np.all((c >= 0) & (c < np.array(shape)), axis=1)]
        c = np.unique(c, axis=0)
        count[c[:, 0], c[:, 1], c[:, 2]] += 1
    return count


def main(out_root):
    rng_master = np.random.SeedSequence(SEED)
    vol, origin, axes, spacing = old.load_volume(VOLUME_PATH)
    data = (vol > 0).astype(np.float32)
    meas = old.measure_fan(vol, spacing)                   # only used to find where the original probe sat
    x, y, fan_mask, grid = old.make_fan_grid(FAN, px=spacing[0])
    ctx = dict(vol=vol, data=data, origin=origin, axes=axes, spacing=spacing, x=x, y=y, fan_mask=fan_mask,
               grid=grid, i_c=meas["apex_col_vox"] * spacing[0],
               j_face=meas["apex_row_vox"] * spacing[1] + meas["r_in_mm"],
               k_max=(vol.shape[0] - 1) * spacing[2])
    print(f"Volume {VOLUME_NAME}: shape (K,J,I) {vol.shape}, spacing (I,J,K) mm {np.round(spacing, 4)}")
    print(f"Fixed fan {FAN} -> picture {grid['H']} x {grid['W']} at {grid['pixel_mm']:.4f} mm")

    probe = dict(volume=VOLUME_NAME, **FAN, **grid, pose_space="RAS", fan_source="fixed N13C5 median of 14 volumes",
                 pose_meaning="pose @ [x_mm, y_mm, 0, 1] = RAS point; x sideways, y depth from apex, origin at apex")
    sweeps = {}
    for (name, cfg), seq in zip(SWEEPS.items(), rng_master.spawn(len(SWEEPS))):
        sweeps[name] = make_sweep(name, cfg, np.random.default_rng(seq), ctx)
        save_sweep(out_root / name, sweeps[name], dict(probe, sweep=name, **{k: v for k, v in cfg.items()}), SAVE_PNG)

    # ---- joined training set A + B ----
    A, B = sweeps["freehand_A"], sweeps["freehand_B"]
    AB = {k: A[k] + B[k] for k in ("frames", "masks", "poses", "tracked", "axes", "apex", "face")}
    AB["rows"] = [dict(r, sweep="A") for r in A["rows"]] + [dict(r, sweep="B") for r in B["rows"]]
    for i, r in enumerate(AB["rows"]):
        r["frame"] = i
    save_sweep(out_root / "freehand_AB_train", AB, dict(probe, sweep="freehand_A + freehand_B"), png=False)
    np.save(out_root / "freehand_AB_train" / "sweep_id.npy", np.array([0] * len(A["frames"]) + [1] * len(B["frames"])))

    chk = out_root / "freehand_checks"
    chk.mkdir(parents=True, exist_ok=True)

    # ---- check 1: gap and wobble plots ----
    cols = {"freehand_A": "#1f77b4", "freehand_B": "#d62728", "freehand_C_test": "#2ca02c"}
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex="col")
    for j, (name, sw) in enumerate(sweeps.items()):
        g = [r["gap_mm"] for r in sw["rows"]]
        ax[0, j].plot(g, "o-", ms=3, color=cols[name]); ax[0, j].axhline(0.5, ls="--", color="gray")
        ax[0, j].set_title(f"{name}: {len(g)} frames"); ax[0, j].set_ylabel("gap to previous frame (mm)")
        for key, ls in (("rock_deg", "-"), ("tilt_deg", "--"), ("twist_dev_deg", ":")):
            ax[1, j].plot([r[key] for r in sw["rows"]], ls, color=cols[name], label=key.replace("_deg", ""))
        ax[1, j].set_ylabel("hand wobble (deg)"); ax[1, j].set_xlabel("frame"); ax[1, j].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(chk / "gaps_and_wobble.png", dpi=120); plt.close()

    # ---- check 2: coverage map from the training sweeps ----
    shape = tuple(int(np.ceil(v)) for v in (np.array(vol.shape[::-1]) * spacing / COVER_CELL_MM))  # (I, J, K) cells
    cA, cB = coverage(A, ctx, shape), coverage(B, ctx, shape)
    centres = (np.indices(shape).reshape(3, -1).T + 0.5) * COVER_CELL_MM
    has_data = map_coordinates(data, (centres / spacing)[:, ::-1].T, order=0, mode="constant").reshape(shape) > 0.5
    cat = np.select([(cA > 0) & (cB > 0), cA > 0, cB > 0], [3, 1, 2], 0)
    cat = np.where(has_data, cat, -1)
    np.savez_compressed(chk / "coverage.npz", count_A=cA, count_B=cB, has_data=has_data, cell_mm=COVER_CELL_MM)
    names = {3: "seen by A and B", 1: "A only", 2: "B only", 0: "never seen"}
    tot = has_data.sum()
    cov_rows = [dict(region=names[c], cells=int((cat == c).sum()), percent_of_data=round(100 * (cat == c).sum() / tot, 1))
                for c in (3, 1, 2, 0)]
    cmap = matplotlib.colors.ListedColormap(["white", "#bbbbbb", "#1f77b4", "#d62728", "#6a3d9a"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 6))
    for a, depth in zip(ax, (15, 35, 55)):
        j = int((ctx["j_face"] + depth) / COVER_CELL_MM)
        a.imshow(cat[:, j, :].T, origin="lower", cmap=cmap, vmin=-1.5, vmax=3.5, interpolation="nearest")
        a.set_title(f"{depth} mm below the probe face"); a.set_xlabel("sideways (mm)"); a.set_ylabel("along the strip (mm)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(5)]
    fig.legend(handles, ["no data", "never seen", "A only", "B only", "A and B"], loc="lower center", ncol=5)
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(chk / "coverage_map.png", dpi=120); plt.close()

    # ---- check 3: are test frames truly new? ----
    C = sweeps["freehand_C_test"]
    tr_Z = np.array([a[2] for a in AB["axes"]]); tr_face = np.array(AB["face"])
    nov = []
    for i, (X, Y, Z) in enumerate(C["axes"]):
        ang = np.degrees(np.arccos(np.clip(np.abs(tr_Z @ Z), 0, 1)))
        dist = np.linalg.norm(tr_face - C["face"][i], axis=1)
        close = ang < NEAR_COPY_DEG
        c = np.floor(fan_points(C, i, ctx) / COVER_CELL_MM).astype(int)
        c = c[np.all((c >= 0) & (c < np.array(shape)), axis=1)]
        k = cat[c[:, 0], c[:, 1], c[:, 2]]
        nov.append(dict(frame=i, min_angle_to_training_deg=round(float(ang.min()), 2),
                        min_face_distance_similar_angle_mm=round(float(dist[close].min()), 2) if close.any() else "",
                        near_copy=bool((close & (dist < NEAR_COPY_MM)).any()),
                        pct_pixels_seen_A_and_B=round(100 * np.mean(k == 3), 1),
                        pct_pixels_seen_once=round(100 * np.mean((k == 1) | (k == 2)), 1),
                        pct_pixels_never_seen=round(100 * np.mean(k == 0), 1)))
    with open(chk / "novelty.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(nov[0].keys())); wr.writeheader(); wr.writerows(nov)

    # ---- settings record ----
    (chk / "settings.json").write_text(json.dumps(dict(
        volume=VOLUME_NAME, seed=SEED, fan=FAN, face_half_mm=FACE_HALF_MM, contact_tol_mm=CONTACT_TOL_MM,
        min_valid=MIN_VALID, tremor_deg=TREMOR_DEG, track_sd_mm=TRACK_SD_MM, track_sd_deg=TRACK_SD_DEG,
        sweeps=SWEEPS, n_anchors=N_ANCHORS, cover_cell_mm=COVER_CELL_MM, near_copy_deg=NEAR_COPY_DEG,
        near_copy_mm=NEAR_COPY_MM, measured_fan_of_this_volume=meas, coverage=cov_rows), indent=2))

    # ---- summary ----
    print("\n================ CHECKS ================")
    print(f"{'Sweep':18s}{'frames':>8s}{'gap min-max (mm)':>18s}{'wobble max (deg)':>18s}{'valid fan':>11s}")
    for name, sw in sweeps.items():
        g = np.array([r["gap_mm"] for r in sw["rows"]][1:])
        wob = np.abs([[r["rock_deg"], r["tilt_deg"], r["twist_dev_deg"]] for r in sw["rows"]]).max()
        vf = np.mean([r["valid_fraction"] for r in sw["rows"]])
        print(f"{name:18s}{len(sw['frames']):8d}{f'{g.min():.2f}-{g.max():.2f}':>18s}{wob:18.2f}{vf:11.2f}")
    R = np.stack(AB["poses"] + C["poses"])[:, :3, :3]
    print(f"{'Rotation det range (expect 1)':40s}{np.linalg.det(R).min():.6f} .. {np.linalg.det(R).max():.6f}")
    print(f"{'Max |R^T R - I| (expect ~0)':40s}{np.abs(np.einsum('nji,njk->nik', R, R) - np.eye(3)).max():.1e}")
    # pose round trip: one pixel through the saved pose back to a voxel index
    X, Y, Z = C["axes"][len(C["axes"]) // 2]; a0 = C["apex"][len(C["apex"]) // 2]
    ras = C["poses"][len(C["poses"]) // 2] @ np.array([5.0, 40.0, 0.0, 1.0])
    idx_pose = np.linalg.solve(axes * spacing, old.LPS_TO_RAS.T @ ras[:3] - origin)
    print(f"{'Pose round trip error (voxels)':40s}{np.abs(idx_pose - (a0 + 5 * X + 40 * Y) / spacing).max():.1e}")
    print("\nCoverage of the data region by training frames:")
    for r in cov_rows:
        print(f"  {r['region']:18s}{r['percent_of_data']:6.1f} %")
    near = sum(r["near_copy"] for r in nov)
    print(f"\nTest frames: {len(nov)}, near-copies of a training frame: {near}, "
          f"min angle to any training frame: {min(r['min_angle_to_training_deg'] for r in nov):.1f} deg")
    print(f"Saved to {out_root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cut realistic freehand-like sweeps from one ReMIND volume")
    ap.add_argument("--out_root", type=str, default=str(OUT_ROOT))
    main(Path(ap.parse_args().out_root))
