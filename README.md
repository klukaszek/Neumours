# Neumors AI Final Submission README

- Kyle Lukaszek

## Quick Start

To quickly get started, I recommend installing the `uv` package manager for
Python. It's much better than using `conda`, and offers pip support out of the
box. The pyproject.toml will still work with other package managers, but I
_highly_ recommend using `uv`.

```bash
# MacOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

After installing `uv`, you can install the required dependencies by running:

```bash
# CPU (Any platform)
uv sync

# Apple GPU (M1+ chips)
uv sync --extra mps

# Nvidia GPU
uv sync --extra cuda
```

Install an ipython kernel for the virtual environment:

```bash
uv run python -m ipykernel install --user --name inr --display-name "Python (inr)"
```

## Dataset Structure

This project includes sample data for both validation and testing:

- **Validation Dataset** (`data/BraTS-2023/`): 2 cases from the BraTS-2023
  dataset
  - `BraTS-GLI-00703-000`
  - `BraTS-GLI-01229-000`

- **Test Dataset** (`data/MU-Glioma-Post/`): 2 cases from the MU-Glioma-Post
  dataset
  - `PatientID_0003` (with multiple timepoints)
  - `PatientID_0047` (with multiple timepoints)

Each case contains 4 MRI modalities (T1, T1CE, T2, FLAIR) and ground truth
segmentation masks with 4 classes:

- Class 0: Background
- Class 1: Non-enhancing tumor core
- Class 2: Peritumoral edema
- Class 3: Enhancing tumor

## Notebooks

This submission includes three Jupyter notebooks for training, evaluation, and
visualization:

### 1. `train.ipynb` - Model Training

Train the Implicit Neural Representation (INR) model on the BraTS-2023 dataset.

**Features:**

- Modular training using `inr.train.train_inr()`
- Configurable hyperparameters (batch size, learning rate, model architecture,
  etc.)
- Optional Weights & Biases logging for experiment tracking
- Automatic checkpoint saving (best model based on validation loss)
- K-fold cross-validation support

**Usage:**

1. Open `train.ipynb` in Jupyter
2. Select the "Python (inr)" kernel
3. Modify the `config` dictionary if needed (optional)
4. Run all cells to start training
5. Checkpoints will be saved to `artifacts/brats-inr-segmentation/<run_id>/`

**Key Configuration Options:**

- `NUM_FOLDS`: Number of cross-validation folds (default: 10)
- `FOLD_INDEX`: Which fold to use for validation (default: 0)
- `GLOBAL_BATCH_SIZE`: Total batch size for gradient accumulation
- `TRAIN_STEPS`: Number of training iterations
- `FOURIER_FREQS`: Number of Fourier feature frequencies for coordinate encoding

### 2. `eval.ipynb` - Model Evaluation

Evaluate trained models on validation or test datasets with comprehensive
metrics.

**Features:**

- Interactive UI for selecting runs, checkpoints, and datasets
- Evaluation on either validation split (BraTS-2023) or test set
  (MU-Glioma-Post)
- Per-class Dice scores, coverage metrics, and mean Dice
- Optional denoising heuristic (removes small connected components)
- Results saved to CSV for further analysis
- Resumable evaluation (skips already-processed cases)
- There's an ipywidget bug that causes the checkpoint dropdown to not work, but
  it can easily be fixed by selecting another run, and then re-selecting the run
  you want to use. This should refresh the list of checkpoints available for
  that run.

**Usage:**

1. Open `eval.ipynb` in your editor of choice
2. Select the "Python (inr)" kernel
3. Run all cells to display the evaluation UI
4. Select a run, checkpoint, and target dataset
5. Click "Evaluate run" to compute metrics
6. Results are displayed in an HTML table and saved to CSV

**Metrics Computed:**

- **Raw predictions**: Direct model output
- **Denoised predictions**: After removing small components (requires scipy)
- Per-class Dice scores for all 4 classes
- Global mean Dice score
- Coverage Dice (measures spatial overlap)
- Inference and denoising time per case

### 3. `visualizer.ipynb` - Interactive Visualization

Interactively explore model predictions with slice-by-slice visualization.

**Features:**

- Load any trained checkpoint from artifacts
- Visualize predictions on BraTS-2023 or MU-Glioma-Post cases
- Interactive slice navigation with real-time metrics
- Overlay ground truth and predictions on MRI modalities
- Toggle false positive/false negative highlighting
- Optional small component removal with adjustable threshold
- Per-slice Dice, precision, recall, and voxel counts
- There's an ipywidget bug that causes the checkpoint dropdown to not work, but
  it can easily be fixed by selecting another run, and then re-selecting the run
  you want to use. This should refresh the list of checkpoints available for
  that run.

**Usage:**

1. Open `visualizer.ipynb` in Jupyter
2. Select the "Python (inr)" kernel
3. Run all cells to display the interactive UI
4. Select dataset, case, run, and checkpoint
5. Click "Load Case & Predict" to run inference
6. Use the slice slider to navigate through the volume
7. Toggle visualization options (FP/FN overlays, denoising)

**Visualization Options:**

- **Show FP/FN overlays**: Highlights false positives (red) and false negatives
  (blue)
- **Remove small components**: Applies 2D connected component filtering per
  slice
- **Min comp voxels**: Threshold for component removal (default: 100 voxels)

## Running the Notebooks

After installing dependencies and the IPython kernel, you can run the notebooks
in two ways:

**Option 1: Jupyter Lab/Notebook**

```bash
uv run jupyter lab
# or
uv run jupyter notebook
```

**Option 2: VS Code**

1. Open the notebook in VS Code
2. Select the "Python (inr)" kernel from the kernel picker
3. Run cells interactively

## Real-Time 3D Renderer

The project includes a GPU-accelerated real-time volume renderer built with
Slang for interactive 3D visualization of brain MRI data and model predictions.

### Features

- **Real-time ray-marching volume rendering** with GPU acceleration
- **Multi-modal MRI visualization** (T1, T1CE, T2, FLAIR)
- **Interactive camera controls** (orbit, pan, zoom)
- **Segmentation overlay** for ground truth labels
- **INR model inference** directly in the viewer
- **Denoising heuristic** with toggleable small component removal
- **Customizable rendering parameters** (window/level, opacity, step size)

### Usage

Run the renderer from the command line:

```bash
# Basic usage - load a specific case
uv run renderer/brats_viewer.py --dir data/BraTS-2023/BraTS-GLI-01229-000/ --up z

# The renderer will automatically find the first available case if --dir is not specified
uv run renderer/brats_viewer.py --up z
```

**Command-line Arguments:**

- `--dir`: Path to a case directory containing `.nii.gz` files
- `--up`: World up axis for camera orientation (default: `Z`) (shouldn't have to
  be touched)
  - Options: `X`, `Y`, `Z`, `-X`, `-Y`, `-Z`
- `--data_root`: Root directory to search for cases (default: `data/BraTS-2023`)

### Loading INR Models in the Renderer

The renderer includes a powerful feature to load trained INR models and
visualize predictions in real-time:

**Steps:**

1. **Launch the renderer** with a case loaded
2. **Locate the UI panel** on the left side of the window (titled "BraTS
   Settings")
3. **Navigate to the "Segmentation" group** at the bottom of the panel
4. **Click "Load INR & Predict..."** button
5. **Select a checkpoint file** using the file dialog:
   - **Option A**: Select `checkpoints.json` from a run directory (e.g.,
     `artifacts/brats-inr-segmentation/<run_id>/checkpoints.json`)
     - This will automatically load the **best** checkpoint
   - **Option B**: Select a specific `.npz` checkpoint file (e.g.,
     `best_checkpoint.npz` or `checkpoint_0000.npz`)
6. **Wait for inference** - The status will update to show progress
7. **Enable prediction overlay** by checking "Show INR Prediction"
8. **Toggle denoising** with "Denoise (Clean Small)" to remove small connected
   components

**Supported Checkpoint Formats:**

- **New format**: Checkpoints managed by `CheckpointManager` with
  `checkpoints.json`

### Renderer Controls

**Mouse Controls:**

- **Left-click + Drag**: Orbit camera around the volume
- **Shift + Left-click + Drag**: Pan camera
- **Scroll wheel**: Zoom in/out

**Keyboard:**

- **ESC**: Close the renderer

**UI Panel Sections:**

1. **Volume**
   - Case information and dimensions
   - "Load NIfTI..." - Load a different case
   - "Frame Volume" - Reset camera to frame the entire volume

2. **Camera**
   - FOV (degrees) - Field of view adjustment
   - Near T / Far T - Clipping planes for depth control

3. **Intensity**
   - Step - Ray-marching step size (lower = higher quality, slower)
   - Intensity Alpha - Opacity of the volume rendering
   - Window Width / Window Level - Contrast adjustment
   - Enable checkboxes for each modality (T1n, T1c, T2w, FLAIR)

4. **Segmentation**
   - "Show Ground Truth" - Toggle ground truth segmentation overlay
   - "Show INR Prediction" - Toggle INR model prediction overlay
   - "Denoise (Clean Small)" - Apply 2D connected component filtering
   - "Load INR & Predict..." - Load and run inference with a trained model

**Segmentation Color Legend:**

- **Blue**: Class 1 - Non-enhancing tumor core (NCR/NET)
- **Green**: Class 2 - Peritumoral edema
- **Red**: Class 3 - Enhancing tumor
- **Transparent**: Class 0 - Background

### Technical Details

The renderer uses:

- **Slang** for GPU shader programming
- **Ray-marching** for volume rendering
- **JAX** for INR model inference to then pass from JAX NPY to Slang NPY (they
  both extend the numpy interface)
- **Z-score normalization** for modality preprocessing (matching training
  pipeline)

The INR inference runs on the CPU/GPU using JAX, then uploads the prediction
volume to the GPU for real-time rendering alongside the original modalities and
ground truth.

## Project Structure

```
final_submission/
├── data/                          # Dataset directory
│   ├── BraTS-2023/               # Validation cases (2 cases)
│   └── MU-Glioma-Post/           # Test cases (2 cases)
├── inr/                          # Core Python modules
│   ├── checkpoint.py             # Checkpoint management
│   ├── dataloader.py             # Data loading utilities
│   ├── eval.py                   # Evaluation functions
│   ├── model.py                  # INR model definition
│   └── train.py                  # Training loop
├── renderer/                     # Real-time 3D visualization
│   ├── brats_viewer.py           # Main renderer application
│   ├── brats_rt.slang            # GPU ray-marching shader
│   └── camera.py                 # Camera controls
├── artifacts/                    # Training outputs and checkpoints
├── train.ipynb                   # Training notebook
├── eval.ipynb                    # Evaluation notebook
├── visualizer.ipynb              # Visualization notebook
├── pyproject.toml                # Project dependencies
└── README.md                     # This file
```
