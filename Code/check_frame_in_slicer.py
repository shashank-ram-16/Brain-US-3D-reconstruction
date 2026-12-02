# Places one saved fan frame into 3D at its pose and overlays it on the original volume.
import json
from pathlib import Path
import numpy as np
import slicer

# ---------- settings ----------
BASE = Path(r"D:\Claude Access\Project Brain US reconstruction")
VOLUME = "ReMIND-001_US_pre_dura"
SWEEP = "train_perturbed5"      # "train_straight", "test_tilted30" or "train_perturbed5"
FRAME = 63                   # frame number = PNG number in fan_png
POSE_FILE = "poses_nominal.npy"      # for train_perturbed5 you can also try "poses_nominal.npy"
# -------------------------------

sw = BASE / "Dataset" / "ReMIND_sweeps" / VOLUME / SWEEP
frame = np.array(np.load(sw / "frames.npy", mmap_mode="r")[FRAME])
pose = np.load(sw / POSE_FILE)[FRAME]
probe = json.loads((sw / "probe.json").read_text())
px = probe["pixel_mm"]

# picture pixel (column, row) -> probe mm (x, y); then the pose takes probe mm -> RAS
pix_to_probe = np.array([[px, 0, 0, -probe["apex_col_px"] * px],
                         [0, px, 0, -probe["apex_row_px"] * px],
                         [0, 0, px, 0],
                         [0, 0, 0, 1]])
ijk_to_ras = pose @ pix_to_probe

us = slicer.util.loadVolume(str(BASE / "Dataset" / "ReMIND_nrrd" / f"{VOLUME}.nrrd"))
fr = slicer.util.addVolumeFromArray(frame[None], name=f"{SWEEP}_{FRAME}")
fr.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(ijk_to_ras))

# same brightness scale for both; hide the black area outside the fan
for v in (us, fr):
    d = v.GetDisplayNode()
    d.SetAutoWindowLevel(False)
    d.SetWindowLevelMinMax(0, 255)
fr.GetDisplayNode().SetApplyThreshold(True)
fr.GetDisplayNode().SetLowerThreshold(1)
fr.GetDisplayNode().SetUpperThreshold(255)

slicer.util.setSliceViewerLayers(background=us, foreground=fr, foregroundOpacity=0.5)

# turn the Red view onto the frame's plane, probe at the top
X, Y, Z = pose[:3, 0], pose[:3, 1], pose[:3, 2]
centre = (pose @ [0, (probe["r_in_mm"] + probe["r_out_mm"]) / 2, 0, 1])[:3]
m = np.eye(4)
m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = X, -Y, -Z, centre
red = slicer.app.layoutManager().sliceWidget("Red").mrmlSliceNode()
red.GetSliceToRAS().DeepCopy(slicer.util.vtkMatrixFromArray(m))
red.UpdateMatrices()
red.SetFieldOfView(120, 90, red.GetFieldOfView()[2])
slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
print("Loaded", SWEEP, "frame", FRAME, "with", POSE_FILE)