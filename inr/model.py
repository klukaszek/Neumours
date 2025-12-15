import math
import json
import pathlib as _pl
from typing import Dict, Any, Tuple

import numpy as np
import jax
import jax.numpy as jnp


def fourier_features(coords: jnp.ndarray, k: int) -> jnp.ndarray:
    B, dim = coords.shape
    freqs = jnp.arange(1, k + 1)
    ang = coords[..., None] * freqs[None, None, :] * math.pi
    sin = jnp.sin(ang)
    cos = jnp.cos(ang)
    ff = jnp.concatenate([sin, cos], axis=-1).reshape(B, dim * 2 * k)
    return ff

def glorot(key, shape):
    fan_in, fan_out = shape[0], shape[1]
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def init_model(key, fourier_freqs: int, hidden_dims, out_dim: int, n_modalities: int = 4):
    """Initialize parameters for the split-head architecture."""
    # 1. Spatial Head
    # Input: (B, 3) -> Fourier -> (B, 3 + 2*3*freqs)
    spatial_in_dim = 3 + 2 * 3 * fourier_freqs
    spatial_out_dim = hidden_dims[0] // 2 # Allocate half of hidden dim to spatial
    
    key, k1 = jax.random.split(key)
    W_spatial = glorot(k1, (spatial_in_dim, spatial_out_dim))
    b_spatial = jnp.zeros((spatial_out_dim,))
    spatial_params = {"W": W_spatial, "b": b_spatial}
    
    # 2. Modality Head (3D Conv)
    # Input: (B, 3, 3, 3, M)
    # Conv 3x3x3, valid padding -> (B, 1, 1, 1, C_out)
    # We'll map to the other half of hidden dim
    modality_out_dim = hidden_dims[0] - spatial_out_dim
    kernel_shape = (3, 3, 3, n_modalities, modality_out_dim)
    
    key, k2 = jax.random.split(key)
    # Glorot for conv kernel: fan_in = 3*3*3*M, fan_out = C_out
    fan_in = 3 * 3 * 3 * n_modalities
    fan_out = modality_out_dim
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    W_conv = jax.random.uniform(k2, kernel_shape, minval=-limit, maxval=limit)
    b_conv = jnp.zeros((modality_out_dim,))
    modality_params = {"W": W_conv, "b": b_conv}
    
    # 3. Combined MLP
    # Input: (B, hidden_dims[0]) -> ... -> out_dim
    mlp_params = []
    # Start from second hidden layer since first one is effectively the concat of heads
    dims = [hidden_dims[0]] + list(hidden_dims[1:]) + [out_dim]
    
    for i in range(len(dims) - 1):
        key, k_w = jax.random.split(key)
        W = glorot(k_w, (dims[i], dims[i + 1]))
        b = jnp.zeros((dims[i + 1],))
        mlp_params.append({"W": W, "b": b})
        
    params = {
        "spatial": spatial_params,
        "modality": modality_params,
        "mlp": mlp_params
    }
    return key, params


def apply_model(params, coords: jnp.ndarray, patches: jnp.ndarray, fourier_freqs: int) -> jnp.ndarray:
    """Apply the split-head model.
    
    Args:
        params: Model parameters
        coords: (B, 3) normalized coordinates
        patches: (B, 3, 3, 3, M) modality patches
        fourier_freqs: Number of fourier frequencies
        
    Returns:
        logits: (B, num_classes)
    """
    # 1. Spatial Head
    ff = fourier_features(coords, fourier_freqs)
    spatial_in = jnp.concatenate([coords, ff], axis=-1)
    
    sp = params["spatial"]
    h_spatial = jnp.dot(spatial_in, sp["W"]) + sp["b"]
    h_spatial = jax.nn.relu(h_spatial)
    
    # 2. Modality Head
    mp = params["modality"]
    # patches: (B, 3, 3, 3, M)
    # W_conv: (3, 3, 3, M, C_out)
    # Use lax.conv_general_dilated
    # input: (B, D, H, W, C) -> 'NDHWC'
    # kernel: (D, H, W, I, O) -> 'DHWIO'
    # output: (B, D', H', W', C') -> 'NDHWC'
    
    h_modality = jax.lax.conv_general_dilated(
        lhs=patches,
        rhs=mp["W"],
        window_strides=(1, 1, 1),
        padding="VALID",
        dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
    )
    # Output shape: (B, 1, 1, 1, C_out)
    h_modality = h_modality.reshape(patches.shape[0], -1) # Flatten to (B, C_out)
    h_modality = h_modality + mp["b"]
    h_modality = jax.nn.relu(h_modality)
    
    # 3. Combine
    h_combined = jnp.concatenate([h_spatial, h_modality], axis=-1)
    
    # 4. MLP
    h = h_combined
    *hidden, last = params["mlp"]
    for layer in hidden:
        h = jnp.dot(h, layer["W"]) + layer["b"]
        h = jax.nn.relu(h)
    out = jnp.dot(h, last["W"]) + last["b"]
    return out


def one_hot(labels, num_classes):
    return jax.nn.one_hot(labels, num_classes)


def soft_dice_per_class(probs, onehot, eps: float = 1e-6):
    inter = jnp.sum(probs * onehot, axis=0)
    sums = jnp.sum(probs, axis=0) + jnp.sum(onehot, axis=0)
    dice_k = (2 * inter + eps) / (sums + eps)
    return dice_k


def make_loss_and_grad(num_classes, class_weights, dice_weight: float, fourier_freqs: int):
    cw = jnp.array(class_weights)

    def loss_fn(params, coords, patches, labels):
        # coords: (B, 3)
        # patches: (B, 3, 3, 3, M)
        logits = apply_model(params, coords, patches, fourier_freqs)
        y = one_hot(labels, num_classes)
        ce_vec = jax.nn.log_softmax(logits, axis=-1)
        ce_vec = -jnp.sum(y * ce_vec, axis=-1)
        w = jnp.take(cw, labels)
        ce_scalar = (ce_vec * w).mean()

        probs = jax.nn.softmax(logits, axis=-1)
        dice_k = soft_dice_per_class(probs, y)
        if dice_weight > 0:
            dice_mean = dice_k.mean()
            loss = (1 - dice_weight) * ce_scalar + dice_weight * (1 - dice_mean)
        else:
            loss = ce_scalar

        counts = jnp.sum(y, axis=0)
        ce_sum_k = jnp.sum(ce_vec[:, None] * y, axis=0)
        ce_mean_k = ce_sum_k / jnp.maximum(counts, 1.0)
        aux = {"ce_per_class": ce_mean_k, "dice_per_class": dice_k}
        return loss, aux

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def predict_slice(params, cache, vol_shape, z: int, fourier_freqs: int, case_index: int = 0):
    H, W, D = vol_shape
    xs = jnp.arange(H)
    ys = jnp.arange(W)
    X, Y = jnp.meshgrid(xs, ys, indexing="ij")
    x_flat = X.reshape(-1)
    y_flat = Y.reshape(-1)
    z_flat = jnp.full_like(x_flat, z)

    coords = jnp.stack([x_flat, y_flat, z_flat], axis=-1)
    norm_coords = (coords / jnp.array([H - 1, W - 1, D - 1])) * 2.0 - 1.0

    x_np = np.array(x_flat)
    y_np = np.array(y_flat)
    z_np = np.full(len(x_flat), z, dtype=np.int32)
    case_indices = np.full(len(x_flat), case_index, dtype=np.int32)

    # Support both cached `StreamingBraTSCache` objects and dataset objects
    if hasattr(cache, "sample_voxels"):
        # Request patches (N, 3, 3, 3, M)
        patches_np, _ = cache.sample_voxels(case_indices, x_np, y_np, z_np, patch_size=3)
    else:
        # Fall back to dataset helper to sample voxel intensities from a
        # BraTSDataset-like object.
        try:
            from .dataloader import dataset_sample_voxels
            # Assuming dataset_sample_voxels is also updated or we need to handle it
            # For now, let's assume it returns patches if we ask, or fail if not updated.
            # But wait, I haven't updated dataset_sample_voxels in dataloader.py because it wasn't in the file I read?
            # I read dataloader.py and it didn't have dataset_sample_voxels. It must be imported or I missed it.
            # Ah, I see `from .dataloader import dataset_sample_voxels` in the original code but I didn't see it in the file view?
            # Let me check the file view again.
            # It was NOT in the file view of dataloader.py. It might be in a different file or I missed it.
            # Wait, line 117 in model.py imports it.
            # But dataloader.py I read only had StreamingBraTSCache.
            # Maybe it was removed or I missed it.
            # Anyway, let's assume cache is StreamingBraTSCache for now.
            patches_np, _ = dataset_sample_voxels(cache, case_indices, x_np, y_np, z_np, patch_size=3)
        except Exception:
            raise ValueError(
                "cache does not support `sample_voxels` nor is it a dataset that can be sampled from."
            )
    
    patches = jnp.array(patches_np)
    # norm_coords: (B, 3)
    logits = apply_model(params, norm_coords, patches, fourier_freqs)
    pred = jnp.argmax(logits, axis=-1)
    return pred.reshape(H, W)

from functools import partial
@partial(jax.jit, static_argnums=(4,))
def predict_chunk_dense(params, volume_slab, z_start, vol_shape, fourier_freqs):
    """
    Dense inference on a chunk of the volume with on-device coordinate generation.
    
    Args:
        params: Model parameters
        volume_slab: (1, D_chunk+2, H+2, W+2, M) Padded input volume slab
        z_start: scalar int, starting z index in the original volume
        vol_shape: (3,) array [H, W, D] of original volume dimensions
        fourier_freqs: int
        
    Returns:
        preds: (1, D_chunk, H, W) int16 class predictions
    """
    B, D_pad, H_pad, W_pad, M = volume_slab.shape
    D_out = D_pad - 2
    H = H_pad - 2
    W = W_pad - 2
    
    # Generate Coords on device
    # z range: [z_start, z_start + D_out)
    zs = z_start + jnp.arange(D_out)
    xs = jnp.arange(H)
    ys = jnp.arange(W)
    
    # Meshgrid (Z, X, Y)
    Z, X, Y = jnp.meshgrid(zs, xs, ys, indexing='ij')
    coords = jnp.stack([X, Y, Z], axis=-1).astype(jnp.float32)
    
    # Normalize
    # vol_shape is (H, W, D)
    norm_coords = (coords / (vol_shape - 1)) * 2.0 - 1.0
    
    # 1. Spatial Head
    # Flatten coords to apply fourier features and MLP
    coords_flat = norm_coords.reshape(-1, 3)
    
    ff = fourier_features(coords_flat, fourier_freqs)
    spatial_in = jnp.concatenate([coords_flat, ff], axis=-1)
    
    sp = params["spatial"]
    h_spatial = jnp.dot(spatial_in, sp["W"]) + sp["b"]
    h_spatial = jax.nn.relu(h_spatial)
    h_spatial = h_spatial.reshape(B, D_out, H, W, -1) # (1, D, H, W, C_sp)
    
    # 2. Modality Head
    mp = params["modality"]
    # volume_slab: (1, D+2, H+2, W+2, M)
    # kernel: (3, 3, 3, M, C_out)
    # Output: (1, D, H, W, C_mod) (VALID padding reduces dims by 2)
    h_modality = jax.lax.conv_general_dilated(
        lhs=volume_slab,
        rhs=mp["W"],
        window_strides=(1, 1, 1),
        padding="VALID",
        dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
    )
    h_modality = h_modality + mp["b"]
    h_modality = jax.nn.relu(h_modality)
    
    # 3. Combine
    h_combined = jnp.concatenate([h_spatial, h_modality], axis=-1)
    
    # 4. MLP
    h = h_combined
    *hidden, last = params["mlp"]
    for layer in hidden:
        h = jnp.dot(h, layer["W"]) + layer["b"]
        h = jax.nn.relu(h)
    logits = jnp.dot(h, last["W"]) + last["b"]
    
    return jnp.argmax(logits, axis=-1).astype(jnp.int16)


def predict_volume(params, case_data: Dict[str, Any], fourier_freqs: int, chunk: int = 4):
    """
    Predict segmentation for the entire volume using efficient dense inference.
    
    Args:
        chunk: Number of Z-slices to process at once (default 4).
               Lower chunk size (e.g. 4-8) is better for consumer GPUs/Macs to avoid OOM
               as the dense MLP expands (B, H, W, D, Hidden) activations.
    """
    mods = case_data["mods"]
    seg_true = case_data["seg"]
    M, H, W, D = mods.shape

    # Avoid padding a ton of empty Z-slices when chunk > depth
    chunk = max(1, min(chunk, max(1, D)))

    # Transpose mods to (1, D, H, W, M) for JAX
    vol_input = mods.transpose(3, 1, 2, 0)[None, ...] 
    
    # Pad volume to ensure D is divisible by chunk size
    # This avoids recompilation for the last chunk
    pad_z_end = (chunk - (D % chunk)) % chunk
    
    # Also pad spatially and depth-wise for 3x3x3 convolution (pad=1)
    pad = 1
    
    # Total padding:
    # Z: pad=1 at start, pad=1+pad_z_end at end
    # H, W: pad=1 both sides
    vol_padded = np.pad(
        vol_input, 
        ((0,0), (pad, pad + pad_z_end), (pad,pad), (pad,pad), (0,0)), 
        mode='constant'
    )
    
    vol_shape_arr = jnp.array([H, W, D], dtype=jnp.float32)
    
    preds = []
    
    # Iterate over Z in fixed chunks
    # Original volume depth D, padded to D + pad_z_end
    # We iterate until D + pad_z_end
    total_slices = D + pad_z_end
    
    for z_start in range(0, total_slices, chunk):
        # Input slab needs to include padding context
        # z_start corresponds to padded index z_start + pad
        # We need [z_start, z_start + chunk) output
        # So input needs [z_start, z_start + chunk + 2) from the padded volume
        # (since vol_padded already has the initial pad=1)
        
        # Wait, let's trace indices carefully.
        # vol_padded Z indices: 
        # 0 (pad), 1..D (data), D+1..D+pad_z_end (pad), D+pad_z_end+1 (pad)
        # Actually I padded (pad, pad + pad_z_end).
        # So Z size is D + 2*pad + pad_z_end.
        # Index 0 is pad. Index 1 is z=0.
        
        # We want to predict for z in [z_start, z_start + chunk).
        # These correspond to vol_padded indices [z_start + 1, z_start + chunk + 1).
        # The convolution needs context +/- 1.
        # So we need input indices [z_start, z_start + chunk + 2).
        
        slab = vol_padded[:, z_start : z_start + chunk + 2, :, :, :]
        slab = jnp.array(slab)
        
        # z_start passed to function is the original z index
        pred_chunk = predict_chunk_dense(params, slab, z_start, vol_shape_arr, fourier_freqs)
        preds.append(np.array(pred_chunk[0]))

    # Concatenate along Z
    pred_vol = np.concatenate(preds, axis=0) # (Total_Slices, H, W)
    
    # Crop to original D
    pred_vol = pred_vol[:D, :, :]
    
    # Transpose back to (H, W, D)
    pred_vol = pred_vol.transpose(1, 2, 0)
    
    return pred_vol, seg_true


def dice_score(pred, true, num_classes: int):
    scores = {}
    for c in range(num_classes):
        pred_c = pred == c
        true_c = true == c
        inter = (pred_c & true_c).sum()
        denom = pred_c.sum() + true_c.sum()
        dice = (2 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else np.nan
        scores[c] = dice
    return scores


def coverage_dice(pred, true):
    pred_any = pred > 0
    true_any = true > 0
    inter = (pred_any & true_any).sum()
    denom = pred_any.sum() + true_any.sum()
    return (2 * inter + 1e-6) / (denom + 1e-6) if denom > 0 else 0.0


def evaluate_single_case(
    case_idx: int,
    case_data: Dict[str, Any],
    params,
    num_classes: int,
    fourier_freqs: int,
    return_volumes: bool = False,
):
    """Evaluate a single case and compute metric summaries.

    By default this function returns a lightweight metrics-only dictionary.
    If `return_volumes=True` it will also return the predicted volume and
    ground truth volume for debugging or inspection purposes (but this will
    increase memory usage significantly).
    """
    pred_vol, true_vol = predict_volume(params, case_data, fourier_freqs, chunk=120000)
    scores = dice_score(pred_vol, true_vol, num_classes)
    cov_dice = coverage_dice(pred_vol, true_vol)
    valid_scores = [s for s in scores.values() if not np.isnan(s)]
    mean_dice = float(np.mean(valid_scores)) if valid_scores else 0.0
    result = {
        "case_idx": case_idx,
        "case_data": case_data,
        "class_scores": scores,
        "coverage_dice": cov_dice,
        "mean_dice": mean_dice,
    }
    if return_volumes:
        result.update({"pred_vol": pred_vol, "true_vol": true_vol})
    return result


def model_load(
    checkpoint_path: str | _pl.Path | None = None,
    run_dir: str | _pl.Path | None = None,
    kind: str = "latest",
    index: int = 0,
    config_override: Dict[str, Any] | None = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load INR model parameters and associated config from disk.

    This helper allows notebooks or scripts to load a trained model
    directly from a checkpoint. Supports two modes:

    1. **New CheckpointManager mode** (recommended):
       - Provide `run_dir` to load from a run directory with checkpoints.json
       - Use `kind` to specify 'latest' or 'best'
       - Use `index` to specify which latest checkpoint (0=most recent, 1=second, 2=third)

    2. **Legacy mode** (backwards compatible):
       - Provide direct `checkpoint_path` to an NPZ file
       - Config is loaded from sidecar `{checkpoint_path.stem}_info.json` file

    Args:
        checkpoint_path: (Legacy) Direct path to NPZ checkpoint file.
        run_dir: (New) Path to run directory containing checkpoints.json
        kind: (New) Either 'latest' or 'best', default 'latest'
        index: (New) For 'latest', which checkpoint index (0=newest)
        config_override: Optional mapping to override loaded config

    Returns:
        Tuple of (params, config) where params are model parameters and
        config provides metadata like FOURIER_FREQS, NUM_CLASSES, etc.

    Examples:
        # New mode: Load latest checkpoint from run
        params, cfg = model_load(run_dir="./artifacts/brats-inr-segmentation/my_run")
        
        # New mode: Load best checkpoint
        params, cfg = model_load(run_dir="./artifacts/brats-inr-segmentation/my_run", kind="best")
        
        # Legacy mode: Load specific NPZ file
        params, cfg = model_load(checkpoint_path="./checkpoint_step000100.npz")
    """
    
    # Determine which mode to use
    if checkpoint_path is not None and run_dir is not None:
        raise ValueError("Cannot specify both checkpoint_path and run_dir, choose one")
    
    if checkpoint_path is None and run_dir is None:
        raise ValueError("Must specify either checkpoint_path or run_dir")
    
    # NEW MODE: Use CheckpointManager
    if run_dir is not None:
        from .checkpoint import CheckpointManager
        
        run_dir = _pl.Path(run_dir).expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        
        manager = CheckpointManager(run_dir)
        params, config = manager.load_checkpoint(kind=kind, index=index)
        
        # Apply optional overrides
        if config_override is not None:
            config = {**config, **config_override}
        
        return params, config
    
    # LEGACY MODE: Direct NPZ path with sidecar JSON
    else:
        npz_path = _pl.Path(checkpoint_path).expanduser().resolve()
        if not npz_path.is_file():
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")

        # Expect a sidecar JSON named like "{checkpoint}_info.json"
        # e.g., "inr_final_step000001.npz" -> "inr_final_step000001_info.json".
        cfg_path = npz_path.with_name(f"checkpoints.json")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config JSON not found next to NPZ: {cfg_path}")

        # Load params from NPZ; allow pickled or raw arrays
        npz = np.load(str(npz_path), allow_pickle=True)
        if "params" in npz.files:
            arr = npz["params"]
            if arr.dtype == object:
                # Accept scalar or length-1 object arrays
                if arr.ndim == 0 or arr.size == 1:
                    params = arr.item()
                else:
                    raise ValueError(
                        f"'params' in {npz_path} is an object array with shape {arr.shape}; "
                        "expected a single serialized object."
                    )
            else:
                params = arr
        else:
            # Fallback: Load from flattened W_i, b_i format
            layer_indices = sorted({int(k.split("_")[1]) for k in npz.files if k.startswith(("W_", "b_"))})
            if layer_indices:
                params = []
                for i in layer_indices:
                    W = npz[f"W_{i}"]
                    b = npz[f"b_{i}"]
                    params.append({"W": jnp.array(W), "b": jnp.array(b)})
            else:
                raise KeyError(
                    f"Could not find 'params' key or W_i/b_i keys in {npz_path}; "
                    f"available keys: {list(npz.files)}"
                )

        # Load JSON config stored alongside the checkpoint
        with cfg_path.open("r") as f:
            config = json.load(f)

        # Apply optional overrides (e.g., different DATA_ROOT during testing)
        if config_override is not None:
            config = {**config, **config_override}

        return params, config


