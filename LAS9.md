# LAS9 — 3D dental tooth-type classification (3D ConvNet)

> The shortcuts and the things that really matter. Not achievements — règles de métier,
> best practices, what to pay attention to. If a friend had 10 minutes before starting
> a similar project, this file is what you'd tell them.

## Context in one paragraph

An internship project at a 3D-imaging company: classify individual teeth, given as 3D `.obj` meshes
from partner dental clinics, into 7 anatomical types, as a step toward automated dental diagnosis.
The real challenge was **representation** — how do you feed an irregular 3D mesh (variable vertex
count, arbitrary scale/orientation) to a neural network? The whole project hinges on one decision:
voxelize the mesh into a fixed 64³ grid so an ordinary 3D CNN can handle it. Success meant a
working classifier plus a usable demo app; both were achieved (~97% validation accuracy), with the
honest caveat that this is a proof of concept, not clinically validated.

## The things that really matter (3–7 max)

1. **The representation decides the project — voxelization is the pivot.**
   A mesh has no fixed shape a CNN can accept. Normalizing vertices to [0,1] and binning them with
   `np.histogramdd` into a fixed 64³ grid is what makes everything downstream a standard 3D CNN
   problem. Get this step right and the modelling is easy; get it wrong and nothing works.

2. **Normalize scale/position before voxelizing, or the grid is meaningless.**
   Meshes come at different scales and offsets. Min–max normalizing the vertices before histogramming
   is essential so the same tooth always lands in a comparable region of the grid.

3. **A small 3D CNN is plenty for this.**
   Two Conv3D+pool blocks and one dense layer hit ~97% on 7 classes. 3D convs are memory-hungry;
   resist the urge to go deep before you've confirmed a small net is insufficient.

4. **Grid resolution is the core trade-off.**
   64³ balances anatomical detail against memory/compute (a 3D tensor grows with the cube of the
   side). Higher resolution captures finer cusp detail but explodes memory; that dial is the main
   knob to tune.

5. **"97%" is on curated clinic data — treat it as proof of concept.**
   The meshes were quality-controlled (bad scans dropped) and the labels are clean tooth types. Real
   clinical deployment needs external validation on messier scans; don't oversell the number.

## Shortcuts

- **`trimesh`** loads `.obj` (and handles Scene→mesh concatenation) in one call — don't hand-parse OBJ.
- **`np.histogramdd(vertices, bins=(64,64,64))`** is a one-liner voxelizer. No specialized 3D library
  needed to get a usable occupancy grid.
- **Streamlit + `pyvista`** gives you an interactive 3D demo (upload → classify → render) with very
  little code — great for showing a 3D model to non-technical stakeholders.
- Precompute voxel arrays once into `X_data.npy` / `y_data.npy`; re-voxelizing meshes every run is slow.

## Traps — what to pay attention to

- **Absolute paths and hard-coded model paths.** The original code hard-coded the `.h5` path and a
  Windows data directory — a portability trap. Keep paths relative from day one.
- **Voxelization loses surface detail.** A pure occupancy histogram throws away face/normal
  information; for subtle inter-class differences (adjacent tooth types) that lost detail is exactly
  what you'd want. Know what the representation discards.
- **Class confusions follow anatomy.** Adjacent types (e.g. 1st vs 2nd premolar/molar) are the natural
  confusions; read the confusion matrix per-class, not just global accuracy.
- **Memory blows up with resolution.** Doubling the grid side multiplies the tensor by 8. Watch RAM
  before bumping 64³ higher.

## What I'd do differently

- Try point-cloud / mesh-native models (PointNet, mesh CNNs) to keep surface detail voxelization drops.
- Externalize all paths/config; ship a tiny sample mesh so the app runs out of the box.
- Add proper cross-validation and report per-class metrics, not a single accuracy figure.
- Augment meshes (rotations/jitter) before voxelizing to improve orientation robustness.

## Worth stealing

- `data_preparation.ipynb` — the mesh → normalized → `histogramdd` 64³ voxel pipeline. Reusable for
  **any** 3D-mesh classification problem, dental or not.
- `model_training.ipynb` — a minimal, working Conv3D classifier template (Conv3D/MaxPool3D ×2 → Dense).
- `app.py` — a Streamlit + pyvista pattern for "upload a 3D file → classify → render in 3D." Portable
  to any 3D-object demo.
