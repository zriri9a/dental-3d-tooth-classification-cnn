# 3D dental tooth-type classification (3D ConvNet)

Classifies a **3D tooth model (`.obj` mesh) into one of 7 tooth types** (canine, central/lateral
incisor, 1st/2nd premolar, 1st/2nd molar) with a **3D convolutional neural network**. Meshes are
voxelized into a 64×64×64 grid and fed to a small Conv3D network; it reaches **~97% validation
accuracy**. Includes a Streamlit app that classifies an uploaded tooth and renders it in 3D. Built
during an end-of-studies internship at a Moroccan 3D-imaging company (name withheld).

**Author:** @zriri9a
**Period:** 2023-2024 (internship)
**Status:** shipped (defended) — proof of concept toward clinical use, not deployed
**Stack:** Python, TensorFlow/Keras (Conv3D), NumPy, SciPy, scikit-learn, `trimesh` (mesh loading),
Streamlit + `pyvista` (app + 3D rendering), matplotlib/seaborn

## What's interesting here

- **Turning a 3D mesh into something a CNN can eat.** The neat trick is voxelization: normalize the
  mesh vertices, then `np.histogramdd` them into a 64³ occupancy grid — a compact volumetric tensor
  the Conv3D network consumes directly. No point-cloud or graph machinery needed.
- **A deliberately small 3D CNN that works.** `Conv3D(32) → MaxPool3D → Conv3D(64) → MaxPool3D →
  Flatten → Dense(64) → Dense(7, softmax)`, Adam, 50 epochs — enough for ~97% on 7 classes without
  a heavyweight architecture.
- **End-to-end, including a usable app.** `app.py` (Streamlit) takes an uploaded `.obj`, voxelizes
  it, predicts the tooth type with per-class confidence, and renders the mesh in 3D via pyvista.
- **Clean three-notebook split.** Data prep (mesh → voxel arrays) / training / testing are separated,
  so each stage is independently runnable.

## How to run it

The 3D dataset and the trained weights are **not** included (see below), so the notebooks and app
won't run end-to-end as-is. To reproduce, place the `.obj` tooth models under `data/` (one folder
per source, as the prep notebook expects), then:

```bash
pip install tensorflow numpy scipy scikit-learn trimesh matplotlib seaborn streamlit pyvista
# 1) build voxel arrays:   run data_preparation.ipynb  -> X_data.npy / y_data.npy
# 2) train:                run model_training.ipynb     -> teeth_classification_model.h5
# 3) evaluate:             run model_testing.ipynb      (confusion matrix, report)
# 4) demo app:             streamlit run app.py
```

- `data_preparation.ipynb` — load `.obj`, normalize + voxelize to 64³, label by tooth type, save `.npy`.
- `model_training.ipynb` — the Conv3D model, Adam, 50 epochs, saves the `.h5` weights.
- `model_testing.ipynb` — evaluation (accuracy, confusion matrix).
- `app.py` — Streamlit inference + 3D visualization.

## What was removed / sanitized

- **Dataset removed** — the ~1,000 `.obj` tooth meshes (sourced from partner dental clinics) are
  **not** included, nor are the derived `X_data.npy` / `y_data.npy`. Absolute local paths (e.g.
  `C:\…\3D_Teeth_Classification_Using_ConvNet\data`) were rewritten to relative paths.
- **Trained weights removed** — `teeth_classification_model.h5` is not included; `app.py` now points
  to a relative `teeth_classification_model.h5`.
- **All notebook outputs cleared** — 3D renders, plots and the confusion matrix were stripped
  (notebooks shrank from ~3 MB to a few KB each).
- **Employer / supervisor names removed** — the host company and named supervisors from the original
  report are not included; the host is referred to generically as "a Moroccan 3D-imaging company."
- **The PDF report was intentionally left out** (it names the company and partner clinics); its
  methodology is summarized here and in `LAS9.md`.

## Who to ask

@zriri9a — happy to walk anyone through the voxelization step, the Conv3D model, or the Streamlit app.
