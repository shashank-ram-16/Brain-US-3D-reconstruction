"""
make_sweeps.py
Cut simulated curvilinear (fan-shaped) ultrasound sweeps out of one ReMIND 3D ultrasound volume.

For every frame it saves the fan picture, a mask of which pixels hold real data,
and the probe pose (4x4 matrix: probe coordinates in mm -> patient RAS coordinates in mm).

Three sweeps are made:
  train_straight   : probe planes parallel to the original sweep planes, moving STEP_MM per frame
  test_tiltedXX    : probe turned TEST_TILT_DEG around its depth axis, swept across the block
  train_perturbedX : the straight sweep with a random hand wobble per frame (rock and twist, +/- WOBBLE_DEG)

Run:  python make_sweeps.py
Needs: numpy, scipy, pynrrd, pillow, tqdm
"""

import json
from pathlib import Path

import nrrd
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from tqdm import tqdm

# ============================ SETTINGS ============================
BASE = Path(__file__).resolve().parent.parent          # ...\Project Brain US reconstruction
VOLUME_NAME = "ReMIND-001_US_pre_dura"                  # file in Dataset\ReMIND_nrrd (without .nrrd)
VOLUME_PATH = BASE / "Dataset" / "ReMIND_nrrd" / f"{VOLUME_NAME}.nrrd"
OUT_DIR = BASE / "Dataset" / "ReMIND_sweeps" / VOLUME_NAME

STEP_MM = 0.5            # distance between consecutive frames (mm)
TEST_TILT_DEG = 30.0     # tilt of the test sweep around the probe's depth axis (degrees)
TEST_HALF_RANGE_MM = 60  # test sweep tries apex offsets from -60 to +60 mm around the block centre
MIN_VALID = 0.6          # keep a frame only if at least 60% of its fan pixels hold real data
WOBBLE_DEG = 5.0         # perturbed sweep: random rock and twist per frame, uniform in [-5, +5] degrees
SAVE_PNG = True          # also save every frame as a PNG picture for viewing
SEED = 0                 # random seed for the wobble; recorded with every result
# ==================================================================

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])   # NRRD/DICOM use LPS; Slicer shows RAS


def load_volume(path):
    """Return volume as (K, J, I) array plus origin and 3x3 axis matrix (columns = I, J, K steps in mm, LPS)."""
    vol, hdr = nrrd.read(str(path), index_order="C")          # shape (K, J, I) = (frames, rows, cols)
    steps = np.asarray(hdr["space directions"], float)        # rows = I, J, K step vectors (mm)
    origin = np.asarray(hdr["space origin"], float)
    spacing = np.linalg.norm(steps, axis=1)                   # (s_i, s_j, s_k)
    axes = (steps / spacing[:, None]).T                       # 3x3, columns = unit directions of I, J, K
    return vol, origin, axes, spacing


def measure_fan(vol, spacing):
    """Measure the fan from the data: apex (row, col), inner/outer radius (mm), half angle (rad)."""
    K = vol.shape[0]
    common = (vol[K // 4: 3 * K // 4] > 0).mean(0) > 0.5     # pixels with data in most middle slices
    H, W = common.shape
    rows = np.arange(int(0.2 * H), int(0.5 * H))              # fit the straight fan edges on these rows
    left = np.array([np.argmax(common[r]) for r in rows])
    right = np.array([W - 1 - np.argmax(common[r][::-1]) for r in rows])
    pl, pr = np.polyfit(rows, left, 1), np.polyfit(rows, right, 1)
    apex_row = (pr[1] - pl[1]) / (pl[0] - pr[0])              # where the two edge lines meet
    apex_col = np.polyval(pl, apex_row)
    col = common[:, int(round(apex_col))]
    top = np.argmax(col)
    bottom = len(col) - 1 - np.argmax(col[::-1])
    s = spacing[1]                                            # row spacing (mm)
    r_in = (top - apex_row) * s
    r_out = (bottom - apex_row) * s
    half = 0.5 * (np.arctan(abs(pl[0]) * spacing[0] / s) + np.arctan(abs(pr[0]) * spacing[0] / s))
    return dict(apex_row_vox=float(apex_row), apex_col_vox=float(apex_col),
                r_in_mm=float(r_in), r_out_mm=float(r_out), half_angle_deg=float(np.degrees(half)))


def make_fan_grid(fan, px):
    """Pixel grid of the output fan picture. Returns probe-frame x, y (mm) of every pixel and the fan mask."""
    half = np.radians(fan["half_angle_deg"])
    y_min = fan["r_in_mm"] * np.cos(half)                     # highest point of the fan (its top corners)
    y_max = fan["r_out_mm"]
    x_max = fan["r_out_mm"] * np.sin(half)
    H = int(np.ceil((y_max - y_min) / px)) + 1
    W = int(np.ceil(2 * x_max / px)) + 1
    apex_row = -y_min / px                                    # apex lies above the picture (negative row)
    apex_col = (W - 1) / 2
    r, c = np.mgrid[0:H, 0:W]
    x = (c - apex_col) * px                                   # sideways (mm)
    y = (r - apex_row) * px                                   # depth from apex (mm)
    dist, ang = np.hypot(x, y), np.arctan2(x, y)
    fan_mask = (dist >= fan["r_in_mm"]) & (dist <= fan["r_out_mm"]) & (np.abs(ang) <= half)
    grid = dict(H=H, W=W, pixel_mm=px, apex_row_px=float(apex_row), apex_col_px=float(apex_col))
    return x, y, fan_mask, grid


def cut_frame(vol, data_vol, spacing, apex_u, X, Y, x, y):
    """Steps 2-5: probe-frame (x, y) -> volume mm (u) -> voxel index -> trilinear value."""
    u = apex_u[:, None] + X[:, None] * x[None] + Y[:, None] * y[None]   # 3 x Npix, mm along I, J, K
    idx = u / spacing[:, None]                                        # fractional voxel index (i, j, k)
    coords = idx[::-1]                                                # map_coordinates wants (k, j, i)
    val = map_coordinates(vol, coords, order=1, mode="constant", cval=0.0, output=np.float32)
    has_data = map_coordinates(data_vol, coords, order=1, mode="constant", cval=0.0, output=np.float32) > 0.5
    return val, has_data


def pose_ras(origin, axes, apex_u, X, Y, Z):
    """4x4 pose: probe frame (mm, origin at apex) -> RAS (mm)."""
    T = np.eye(4)
    T[:3, :3] = LPS_TO_RAS @ axes @ np.column_stack([X, Y, Z])
    T[:3, 3] = LPS_TO_RAS @ (origin + axes @ apex_u)
    return T


def rotate(v, axis, deg):
    """Rotate vector v around unit vector axis by deg degrees (Rodrigues formula)."""
    t = np.radians(deg)
    return v * np.cos(t) + np.cross(axis, v) * np.sin(t) + axis * np.dot(axis, v) * (1 - np.cos(t))


def run_sweep(name, probes, vol, data_vol, origin, axes, spacing, x, y, fan_mask, grid, nominal=None):
    """probes: list of (apex_u, X, Y, Z), one per frame. nominal: optional list of the same form,
    saved as poses_nominal.npy (the pose a tracker would have reported without the wobble)."""
    out = OUT_DIR / name
    (out / "fan_png").mkdir(parents=True, exist_ok=True)
    xs, ys = x[fan_mask], y[fan_mask]
    frames, masks, poses, poses_nom, valid_frac, kept = [], [], [], [], [], []
    for n, (apex_u, X, Y, Z) in enumerate(tqdm(probes, desc=name)):
        val, has_data = cut_frame(vol, data_vol, spacing, apex_u, X, Y, xs, ys)
        frac = has_data.mean()
        if frac < MIN_VALID:
            continue
        img = np.zeros((grid["H"], grid["W"]), np.uint8)
        msk = np.zeros((grid["H"], grid["W"]), bool)
        img[fan_mask] = np.clip(np.rint(val * has_data), 0, 255).astype(np.uint8)
        msk[fan_mask] = has_data
        frames.append(img); masks.append(msk); valid_frac.append(frac); kept.append(n)
        poses.append(pose_ras(origin, axes, apex_u, X, Y, Z))
        if nominal is not None:
            poses_nom.append(pose_ras(origin, axes, *nominal[n]))
        if SAVE_PNG:
            Image.fromarray(img).save(out / "fan_png" / f"{len(frames) - 1:04d}.png")
    np.save(out / "frames.npy", np.stack(frames))
    np.save(out / "masks.npy", np.stack(masks))
    np.save(out / "poses.npy", np.stack(poses))
    if nominal is not None:
        np.save(out / "poses_nominal.npy", np.stack(poses_nom))
    return np.stack(frames), np.stack(poses), np.array(valid_frac), kept


def main():
    vol, origin, axes, spacing = load_volume(VOLUME_PATH)
    print(f"Volume {VOLUME_NAME}: shape (K,J,I) = {vol.shape}, spacing (I,J,K) mm = {np.round(spacing, 4)}")
    data_vol = (vol > 0).astype(np.float32)                   # where the block holds real ultrasound

    fan = measure_fan(vol, spacing)
    print("Fan measured:", {k: round(v, 2) for k, v in fan.items()})
    x, y, fan_mask, grid = make_fan_grid(fan, px=spacing[0])
    print(f"Fan picture: {grid['H']} x {grid['W']} pixels at {grid['pixel_mm']:.4f} mm, "
          f"{fan_mask.sum()} pixels inside the fan")

    # Probe position in volume mm (u-space: mm along I, J, K)
    apex_i_mm = fan["apex_col_vox"] * spacing[0]
    apex_j_mm = fan["apex_row_vox"] * spacing[1]
    X, Y, Z = np.eye(3)                                       # straight sweep: probe axes = volume axes

    # ---- train: straight sweep, one frame every STEP_MM along K ----
    k_mm = np.arange(0, (vol.shape[0] - 1) * spacing[2] + 1e-6, STEP_MM)
    apexes = [np.array([apex_i_mm, apex_j_mm, kk]) for kk in k_mm]
    f_tr, p_tr, v_tr, kept_tr = run_sweep("train_straight", [(a, X, Y, Z) for a in apexes], vol, data_vol,
                                 origin, axes, spacing, x, y, fan_mask, grid)

    # ---- test: tilted sweep, probe turned around its depth axis (Y) ----
    t = np.radians(TEST_TILT_DEG)
    Xt = np.cos(t) * X + np.sin(t) * Z
    Zt = -np.sin(t) * X + np.cos(t) * Z
    centre = np.array([apex_i_mm, apex_j_mm, 0.5 * (vol.shape[0] - 1) * spacing[2]])
    offsets = np.arange(-TEST_HALF_RANGE_MM, TEST_HALF_RANGE_MM + 1e-6, STEP_MM)
    apexes_t = [centre + d * Zt for d in offsets]
    test_name = f"test_tilted{int(TEST_TILT_DEG)}"
    f_te, p_te, v_te, _ = run_sweep(test_name, [(a, Xt, Y, Zt) for a in apexes_t], vol, data_vol,
                                 origin, axes, spacing, x, y, fan_mask, grid)

    # ---- perturbed: straight sweep + random hand wobble per frame ----
    # Rock = tip forward/back around the sideways axis X; twist = turn around the depth axis Y.
    # The wobble pivots at the centre of the probe face (where a hand holds the probe on the brain),
    # not at the apex, which lies about 22 mm above the face.
    rng = np.random.default_rng(SEED)
    angles = rng.uniform(-WOBBLE_DEG, WOBBLE_DEG, size=(len(apexes), 2))   # columns: rock, twist (deg)
    probes_p, nominal_p = [], []
    for a, (rock, twist) in zip(apexes, angles):
        Xp, Yp, Zp = (rotate(v, X, rock) for v in (X, Y, Z))           # rock around X
        Xp, Yp, Zp = (rotate(v, Yp, twist) for v in (Xp, Yp, Zp))      # then twist around the new depth axis
        pivot = a + fan["r_in_mm"] * Y                                 # centre of the probe face
        probes_p.append((pivot - fan["r_in_mm"] * Yp, Xp, Yp, Zp))
        nominal_p.append((a, X, Y, Z))
    pert_name = f"train_perturbed{int(WOBBLE_DEG)}"
    f_pe, p_pe, v_pe, kept_pe = run_sweep(pert_name, probes_p, vol, data_vol, origin, axes, spacing,
                                          x, y, fan_mask, grid, nominal=nominal_p)
    np.save(OUT_DIR / pert_name / "wobble_deg.npy", angles[kept_pe])        # rock, twist of each kept frame

    # ---- probe description for the renderer (rays start at the apex) ----
    probe = dict(volume=VOLUME_NAME, **fan, **grid, step_mm=STEP_MM, test_tilt_deg=TEST_TILT_DEG,
                 wobble_deg=WOBBLE_DEG, min_valid=MIN_VALID, seed=SEED, pose_space="RAS",
                 pose_meaning="pose @ [x_mm, y_mm, 0, 1] = RAS point; x sideways, y depth from apex, origin at apex")
    for name in ("train_straight", test_name, pert_name):
        (OUT_DIR / name / "probe.json").write_text(json.dumps(probe, indent=2))

    # ---- checks ----
    step = np.linalg.norm(np.diff(p_tr[:, :3, 3], axis=0), axis=1)
    k_mid = vol.shape[0] // 2
    print("\n=========== CHECKS ===========")
    print(f"{'Check':45s} {'Result':>20s}")
    print(f"{'Train frames kept / tried':45s} {f'{len(f_tr)} / {len(apexes)}':>20s}")
    print(f"{'Test frames kept / tried':45s} {f'{len(f_te)} / {len(apexes_t)}':>20s}")
    print(f"{'Distance between train frames (mm)':45s} {f'{step.min():.3f} to {step.max():.3f}':>20s}")
    print(f"{'Perturbed frames kept / tried':45s} {f'{len(f_pe)} / {len(apexes)}':>20s}")
    print(f"{'Mean valid fan fraction, train / test':45s} {f'{v_tr.mean():.2f} / {v_te.mean():.2f}':>20s}")
    w = angles[kept_pe]
    print(f"{'Wobble range: rock / twist (deg)':45s} {f'{w[:,0].min():.1f}..{w[:,0].max():.1f} / {w[:,1].min():.1f}..{w[:,1].max():.1f}':>20s}")
    print(f"{'Wobble mean |angle| (deg), expect about 2.5':45s} {f'{np.abs(w).mean():.2f}':>20s}")
    # true vs nominal pose: angle between the two image-plane normals, and how far the face centre moved
    pn = np.load(OUT_DIR / pert_name / "poses_nominal.npy")
    ang = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", p_pe[:, :3, 2], pn[:, :3, 2]), -1, 1)))
    face_t = p_pe[:, :3, 3] + fan["r_in_mm"] * p_pe[:, :3, 1]
    face_n = pn[:, :3, 3] + fan["r_in_mm"] * pn[:, :3, 1]
    print(f"{'Plane tilt true vs nominal (deg), max':45s} {f'{ang.max():.2f}':>20s}")
    print(f"{'Probe-face centre shift true vs nominal (mm)':45s} {f'{np.abs(face_t - face_n).max():.1e}':>20s}")
    # Independent check: cut a frame exactly on stored slice k_mid with the 3D code,
    # and read the same pixels from that 2D slice with plain 2D interpolation. They should agree.
    apex_mid = np.array([apex_i_mm, apex_j_mm, k_mid * spacing[2]])
    val3d, ok = cut_frame(vol, data_vol, spacing, apex_mid, X, Y, x[fan_mask], y[fan_mask])
    rows2d = (apex_j_mm + y[fan_mask]) / spacing[1]
    cols2d = (apex_i_mm + x[fan_mask]) / spacing[0]
    val2d = map_coordinates(vol[k_mid].astype(np.float32), [rows2d, cols2d], order=1, mode="constant", cval=0.0)
    diff = np.abs(val3d[ok] - val2d[ok]).mean()
    print(f"{'Mean |3D cut - stored K-slice| (0-255 scale)':45s} {f'{diff:.3f}':>20s}")
    # Pose check: send one test pixel through the saved pose to RAS, then back to a voxel index,
    # and compare with the index the cutting code used for that pixel.
    px_x, px_y = 5.0, 40.0                                   # a pixel 5 mm sideways, 40 mm below the apex
    a0 = apexes_t[len(apexes_t) // 2]
    ras = pose_ras(origin, axes, a0, Xt, Y, Zt) @ np.array([px_x, px_y, 0.0, 1.0])
    idx_from_pose = np.linalg.solve(axes * spacing, LPS_TO_RAS.T @ ras[:3] - origin)
    idx_used = (a0 + Xt * px_x + Y * px_y) / spacing
    print(f"{'Pose check: index error (voxels)':45s} {f'{np.abs(idx_from_pose - idx_used).max():.2e}':>20s}")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
