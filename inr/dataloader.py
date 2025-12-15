import pathlib
from typing import List, Tuple, Dict, Any

import numpy as np
import jax
import jax.numpy as jnp
import nibabel as nib


MODALITY_SUFFIXES = ["t1n", "t1c", "t2w", "t2f"]
SEG_SUFFIX = "seg"


def find_cases(root: pathlib.Path) -> List[pathlib.Path]:
    # 1. Check for processed .npy files in root
    npy_cases = sorted(list(root.glob("*_imgs.npy")))
    if npy_cases:
        return npy_cases
    
    # 2. Check for processed .npy files in 'processed' subdir
    processed_dir = root / "processed"
    if processed_dir.exists() and processed_dir.is_dir():
        npy_cases = sorted(list(processed_dir.glob("*_imgs.npy")))
        if npy_cases:
            return npy_cases

    # 3. Fallback to original NIfTI folders
    cases: List[pathlib.Path] = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            if any((p / f"{p.name}-{m}.nii.gz").exists() for m in MODALITY_SUFFIXES):
                cases.append(p)
    return cases


def load_case(case_path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    # Handle processed .npy files
    if case_path.is_file() and case_path.name.endswith("_imgs.npy"):
        mask_path = case_path.with_name(case_path.name.replace("_imgs.npy", "_mask.npy"))
        
        # Load with mmap to avoid reading full volume into RAM
        imgs = np.load(str(case_path), mmap_mode='r')
        seg = np.load(str(mask_path), mmap_mode='r')
        
        return imgs, seg

    # Original NIfTI loading logic
    case_dir = case_path
    base = case_dir.name
    mods = []
    for suf in MODALITY_SUFFIXES:
        fp = case_dir / f"{base}-{suf}.nii.gz"
        img = nib.load(str(fp))
        arr = img.get_fdata().astype(np.float32)
        mask = arr != 0
        if mask.any():
            mu = arr[mask].mean()
            sigma = arr[mask].std() + 1e-6
            arr = (arr - mu) / sigma
        mods.append(arr)
    seg_fp = case_dir / f"{base}-{SEG_SUFFIX}.nii.gz"
    seg = nib.load(str(seg_fp)).get_fdata().astype(np.int16)
    mods_arr = np.stack(mods, axis=0)
    return mods_arr, seg


def load_mu_glioma_manifest(manifest_path: pathlib.Path):
    """Load MU-Glioma-Post manifest as a pandas DataFrame.

    The manifest is expected to contain at least `case_id` and `relative_path`
    columns, where `relative_path` points to the case directory relative to
    the manifest's parent folder.
    """
    import pandas as pd

    manifest_path = pathlib.Path(manifest_path)
    df = pd.read_csv(manifest_path)
    return df


def load_mu_glioma_case(case_dir: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a single MU-Glioma-Post case.
    
    MU-Glioma-Post uses naming pattern: PatientID_Timepoint_brain_modality.nii.gz
    Example: PatientID_0003_Timepoint_1_brain_t1c.nii.gz
    Segmentation: PatientID_0003_Timepoint_1_tumorMask.nii.gz
    """
    # Extract patient ID and timepoint from the path
    # Path is like: .../MU-Glioma-Post/PatientID_0003/Timepoint_1
    timepoint_dir = case_dir.name  # e.g., "Timepoint_1"
    patient_dir = case_dir.parent.name  # e.g., "PatientID_0003"
    base = f"{patient_dir}_{timepoint_dir}_brain"  # e.g., "PatientID_0003_Timepoint_1_brain"
    
    mods = []
    for suf in MODALITY_SUFFIXES:
        fp = case_dir / f"{base}_{suf}.nii.gz"
        img = nib.load(str(fp))
        arr = img.get_fdata().astype(np.float32)
        mask = arr != 0
        if mask.any():
            mu = arr[mask].mean()
            sigma = arr[mask].std() + 1e-6
            arr = (arr - mu) / sigma
        mods.append(arr)
    
    # Segmentation uses different naming: PatientID_Timepoint_tumorMask.nii.gz
    seg_base = f"{patient_dir}_{timepoint_dir}"
    seg_fp = case_dir / f"{seg_base}_tumorMask.nii.gz"
    seg = nib.load(str(seg_fp)).get_fdata().astype(np.int16)
    mods_arr = np.stack(mods, axis=0)
    return mods_arr, seg


class StreamingBraTSCache:
    """Memory-efficient streaming dataloader using working sets.
    
    Instead of loading all cases into memory, this loads chunks of cases
    (working sets) and generates batches from them before moving to the next chunk.
    """
    def __init__(
        self, 
        case_paths, 
        name: str = "cache",
        cache_size: int = 10,
        batches_per_case: int = 100,
        foreground_ratio: float = 0.5,
        rng_seed: int = 42,
    ):
        self.case_paths = list(case_paths)
        self.name = name
        self.n_cases = len(self.case_paths)
        self.cache_size = cache_size
        self.batches_per_case = batches_per_case
        self.foreground_ratio = foreground_ratio
        self.rng = np.random.default_rng(rng_seed)
        
        # For backward compatibility with evaluation code
        self.cache = None
        
        # Load first case to get metadata
        print(f"Initializing {name} streaming cache: {self.n_cases} cases...")
        if self.n_cases > 0:
            try:
                mods, seg = load_case(self.case_paths[0])
                self.vol_shape = mods.shape[1:]
                self.n_modalities = mods.shape[0]
                bytes_per_case = mods.nbytes + seg.nbytes
                # Memory usage is cache_size * bytes_per_case, not total
                effective_gb = (bytes_per_case * min(cache_size, self.n_cases)) / 1e9
                print(f"{name} initialized: {self.n_cases} cases, ~{effective_gb:.2f} GB in memory at a time (cache_size={cache_size})")
            except Exception as e:
                print(f"Warning: Could not load first case: {e}")
                self.vol_shape = (240, 240, 155)
                self.n_modalities = 4
        else:
            self.vol_shape = (240, 240, 155)
            self.n_modalities = 4
        
        # Current working set state
        self.current_chunk_idx = -1
        self.current_mods = None
        self.current_segs = None
        self.fg_indices = None
        
        # Track batches from current chunk for automatic cycling
        self.batches_from_current_chunk = 0
        self.num_chunks = (self.n_cases + self.cache_size - 1) // self.cache_size

    def _load_chunk(self, chunk_idx: int):
        """Load a working set (chunk) of cases into memory."""
        start_idx = chunk_idx * self.cache_size
        end_idx = min(start_idx + self.cache_size, self.n_cases)
        chunk_paths = self.case_paths[start_idx:end_idx]
        
        loaded_mods = []
        loaded_segs = []
        
        for p in chunk_paths:
            try:
                m, s = load_case(p)
                loaded_mods.append(m)
                loaded_segs.append(s)
            except Exception as e:
                print(f"Error loading {p}: {e}")
                continue
        
        if not loaded_mods:
            return False
        
        try:
            self.current_mods = np.stack(loaded_mods, axis=0)  # (N, M, H, W, D)
            self.current_segs = np.stack(loaded_segs, axis=0)  # (N, H, W, D)
        except ValueError as e:
            print(f"Shape mismatch in chunk {chunk_idx}: {e}")
            return False
        
        # Pre-calculate foreground indices for balanced sampling
        if self.foreground_ratio > 0:
            self.fg_indices = np.argwhere(self.current_segs > 0)
        else:
            self.fg_indices = None
        
        self.current_chunk_idx = chunk_idx
        self.batches_from_current_chunk = 0  # Reset batch counter for new chunk
        return True

    def _ensure_all_loaded(self):
        """Load all cases into memory for evaluation - backward compatibility."""
        if self.cache is not None:
            return
        
        print(f"Loading all {self.n_cases} {self.name} cases for evaluation...")
        self.cache = []
        for i, case_path in enumerate(self.case_paths):
            if i % 20 == 0 and i > 0:
                print(f"  Loaded {i}/{self.n_cases}...")
            try:
                mods, seg = load_case(case_path)
                self.cache.append({"mods": mods, "seg": seg})
            except Exception as e:
                print(f"Error loading {case_path}: {e}")
                # Add dummy entry to maintain indexing
                self.cache.append({"mods": np.zeros((self.n_modalities, *self.vol_shape), dtype=np.float32),
                                   "seg": np.zeros(self.vol_shape, dtype=np.int16)})
        print(f"{self.name} evaluation cache complete: {len(self.cache)} cases loaded")

    def sample_voxels(self, case_indices, h_coords, w_coords, d_coords, patch_size: int = 3):
        """Compatible with old API - samples from currently loaded chunk.
        Returns patches of shape (N, patch_size, patch_size, patch_size, M).
        """
        N = len(case_indices)
        M = self.n_modalities
        pad = patch_size // 2
        
        # Output shape: (N, P, P, P, M)
        mods_out = np.zeros((N, patch_size, patch_size, patch_size, M), dtype=np.float32)
        segs_out = np.zeros(N, dtype=np.int16)
        
        # If we don't have data loaded, load the first chunk
        if self.current_mods is None:
            self._load_chunk(0)
        
        for i in range(N):
            # Map global case index to local chunk index
            c_idx = case_indices[i]
            h, w, d = h_coords[i], w_coords[i], d_coords[i]
            
            # Check if we need to load a different chunk
            chunk_idx = c_idx // self.cache_size
            if chunk_idx != self.current_chunk_idx:
                self._load_chunk(chunk_idx)
            
            local_idx = c_idx % len(self.current_mods)
            
            # Extract patch with padding handling
            # We can simply pad the specific case on the fly or handle bounds
            # For efficiency in inference, simple bounds handling:
            
            # Define ranges
            h_start, h_end = h - pad, h + pad + 1
            w_start, w_end = w - pad, w + pad + 1
            d_start, d_end = d - pad, d + pad + 1
            
            # Get volume shape
            _, _, H_vol, W_vol, D_vol = self.current_mods.shape
            
            # Calculate valid ranges in source
            h_s = max(0, h_start)
            h_e = min(H_vol, h_end)
            w_s = max(0, w_start)
            w_e = min(W_vol, w_end)
            d_s = max(0, d_start)
            d_e = min(D_vol, d_end)
            
            # Calculate valid ranges in destination
            dh_s = h_s - h_start
            dh_e = dh_s + (h_e - h_s)
            dw_s = w_s - w_start
            dw_e = dw_s + (w_e - w_s)
            dd_s = d_s - d_start
            dd_e = dd_s + (d_e - d_s)
            
            # Extract slice (M, H, W, D) -> (H, W, D, M)
            patch = self.current_mods[local_idx, :, h_s:h_e, w_s:w_e, d_s:d_e]
            patch = patch.transpose(1, 2, 3, 0)
            
            mods_out[i, dh_s:dh_e, dw_s:dw_e, dd_s:dd_e, :] = patch
            segs_out[i] = self.current_segs[local_idx, h, w, d]
        
        # IMPORTANT: mods_out shape is (N, 3, 3, 3, M) which is (N, H, W, D, M) due to extraction order.
        # But apply_model expects (N, D, H, W, M). Transpose to fix this.
        mods_out = mods_out.transpose(0, 3, 1, 2, 4)  # (N, D, H, W, M)
        
        return mods_out, segs_out

    def get_batch_generator(self):
        """Generator that yields batches efficiently using working sets."""
        num_chunks = (self.n_cases + self.cache_size - 1) // self.cache_size
        
        for chunk_idx in range(num_chunks):
            if not self._load_chunk(chunk_idx):
                continue
            
            n_loaded = len(self.current_mods)
            H, W, D = self.vol_shape
            has_fg = self.fg_indices is not None and len(self.fg_indices) > 0
            
            # Generate batches from this chunk
            total_batches = self.batches_per_case * n_loaded
            
            for _ in range(total_batches):
                yield self._sample_batch_from_chunk(n_loaded, H, W, D, has_fg)

    def _sample_batch_from_chunk(self, n_loaded, H, W, D, has_fg, batch_size=None, patch_size=3):
        """Sample a single batch from the current chunk."""
        if batch_size is None:
            batch_size = 4096  # Default
        
        # Balanced sampling logic (omitted for brevity, same as before)
        if has_fg and self.foreground_ratio > 0:
            n_fg = int(batch_size * self.foreground_ratio)
            n_bg = batch_size - n_fg
            
            # Sample foreground
            fg_choices = self.rng.integers(0, len(self.fg_indices), size=n_fg)
            fg_coords = self.fg_indices[fg_choices]  # (n_fg, 4) -> (n, h, w, d)
            
            ci_fg = fg_coords[:, 0]
            xs_fg = fg_coords[:, 1]
            ys_fg = fg_coords[:, 2]
            zs_fg = fg_coords[:, 3]
            
            # Sample background
            ci_bg = self.rng.integers(0, n_loaded, size=n_bg)
            xs_bg = self.rng.integers(0, H, size=n_bg)
            ys_bg = self.rng.integers(0, W, size=n_bg)
            zs_bg = self.rng.integers(0, D, size=n_bg)
            
            # Combine and shuffle
            ci = np.concatenate([ci_fg, ci_bg])
            xs = np.concatenate([xs_fg, xs_bg])
            ys = np.concatenate([ys_fg, ys_bg])
            zs = np.concatenate([zs_fg, zs_bg])
            
            perm = self.rng.permutation(batch_size)
            ci = ci[perm]
            xs = xs[perm]
            ys = ys[perm]
            zs = zs[perm]
        else:
            # Uniform sampling
            ci = self.rng.integers(0, n_loaded, size=batch_size)
            xs = self.rng.integers(0, H, size=batch_size)
            ys = self.rng.integers(0, W, size=batch_size)
            zs = self.rng.integers(0, D, size=batch_size)
        
        # Sample patches from current chunk
        # Pad the volume first to handle boundaries efficiently
        pad = patch_size // 2
        # (N, M, H, W, D) -> (N, M, H+2p, W+2p, D+2p)
        # Note: This padding is expensive if done every batch. Ideally done once per chunk load.
        # But for now, let's try to be smart.
        # Actually, padding the whole chunk is memory intensive.
        # Let's use a loop or advanced indexing with clipping/padding logic?
        # Or just advanced indexing on padded view?
        
        # Let's assume we can pad the current_mods once when loading? 
        # No, let's just do it here but optimize.
        # Actually, for batch_size=4096, a loop might be slow.
        # Let's construct a grid of indices.
        
        # Offsets: (P, P, P)
        # xs: (B,)
        # xs + offsets: (B, P, P, P)
        
        offsets = np.arange(-pad, pad + 1)
        # grid of offsets (3, 3, 3)
        ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing='ij')
        
        # (B, 3, 3, 3)
        xs_patch = xs[:, None, None, None] + ox[None, ...]
        ys_patch = ys[:, None, None, None] + oy[None, ...]
        zs_patch = zs[:, None, None, None] + oz[None, ...]
        
        # Clip to valid range
        xs_patch = np.clip(xs_patch, 0, H - 1)
        ys_patch = np.clip(ys_patch, 0, W - 1)
        zs_patch = np.clip(zs_patch, 0, D - 1)
        
        # (B, 3, 3, 3)
        ci_patch = ci[:, None, None, None] # Broadcast case indices
        
        # Extract: (B, 3, 3, 3, M)
        # current_mods is (N, M, H, W, D)
        # We want (B, P, P, P, M)
        # Transpose mods to (N, H, W, D, M) for easier indexing?
        # Or just index:
        
        batch_mods = self.current_mods[ci_patch, :, xs_patch, ys_patch, zs_patch]
        # Result shape: (B, 3, 3, 3, M) - wait, indexing with (B, 3, 3, 3) on dim 0 (N) works?
        # No, ci_patch is (B, 1, 1, 1).
        # We need to be careful with indexing.
        # mods: (N, M, H, W, D)
        # index 0: ci_patch (B, 3, 3, 3)
        # index 1: : (all modalities) -> this puts M at the beginning or end?
        # If we use advanced indexing for all dims, we get the shape of the broadcasted indices.
        # So we need M indices too?
        
        # Let's transpose current_mods to (N, H, W, D, M) first? No, expensive.
        # Let's just use the fact that we want all M.
        
        # batch_mods = self.current_mods[ci_patch, :, xs_patch, ys_patch, zs_patch]
        # This might return (B, 3, 3, 3, M) or (M, B, 3, 3, 3).
        # Let's verify: 
        # A[ind1, :, ind2] -> shape is ind1.shape + (M,) + ind2.shape? No.
        # Advanced indexing rules are complex.
        
        # Safer approach:
        # Extract (B, M) for each offset and stack?
        # 27 lookups.
        
        patches = []
        for dx in offsets:
            for dy in offsets:
                for dz in offsets:
                    # Coords for this offset
                    xc = np.clip(xs + dx, 0, H - 1)
                    yc = np.clip(ys + dy, 0, W - 1)
                    zc = np.clip(zs + dz, 0, D - 1)
                    
                    # (B, M)
                    val = self.current_mods[ci, :, xc, yc, zc]
                    patches.append(val)
        
        # Stack: (27, B, M) -> (B, 27, M) -> (B, 3, 3, 3, M)
        batch_mods = np.stack(patches, axis=1) # (B, 27, M)
        batch_mods = batch_mods.reshape(batch_size, patch_size, patch_size, patch_size, -1)
        
        # IMPORTANT: The above reshape gives us (B, H, W, D, M) because the loop order was dx, dy, dz.
        # But JAX's conv expects (B, D, H, W, M). Transpose to fix this.
        batch_mods = batch_mods.transpose(0, 3, 1, 2, 4)  # (B, D, H, W, M)
        
        batch_segs = self.current_segs[ci, xs, ys, zs]     # (B,)
        
        # Compute normalized coordinates
        norm_coords = np.stack([xs, ys, zs], axis=-1)
        norm_coords = (norm_coords / np.array([H - 1, W - 1, D - 1])) * 2.0 - 1.0
        
        return norm_coords.astype(np.float32), batch_mods.astype(np.float32), batch_segs.astype(np.int32)


def build_train_val_caches(
    data_root: pathlib.Path,
    case_limit: int,
    num_folds: int,
    fold_index: int,
    rng_seed: int,
    cache_size: int = 10,
    batches_per_case: int = 100,
    foreground_ratio: float = 0.5,
):
    all_cases_full = find_cases(data_root)
    subset_cases = all_cases_full[:case_limit]
    print("Total discovered:", len(all_cases_full), "Subset used:", len(subset_cases))

    rng = np.random.default_rng(rng_seed)
    shuffled = list(subset_cases)
    rng.shuffle(shuffled)
    folds = np.array_split(shuffled, num_folds)
    assert 0 <= fold_index < len(folds), "FOLD_INDEX out of range"
    val_cases = list(folds[fold_index])
    train_cases = [c for i, f in enumerate(folds) if i != fold_index for c in f]
    print(f"Fold sizes: {[len(f) for f in folds]} | Train={len(train_cases)} Val={len(val_cases)}")

    train_cache = StreamingBraTSCache(
        train_cases, 
        name="train",
        cache_size=cache_size,
        batches_per_case=batches_per_case,
        foreground_ratio=foreground_ratio,
        rng_seed=rng_seed,
    )
    
    val_cache = StreamingBraTSCache(
        val_cases, 
        name="val",
        cache_size=cache_size,
        batches_per_case=batches_per_case,
        foreground_ratio=0.0,  # Validation uses uniform sampling
        rng_seed=rng_seed,
    ) if val_cases else None

    vol_shape = train_cache.vol_shape

    info = {
        "all_cases_full": all_cases_full,
        "train_cases": train_cases,
        "val_cases": val_cases,
        "folds": folds,
    }
    return train_cache, val_cache, vol_shape, info


def sample_batch(rng_key, batch_size: int, cache: StreamingBraTSCache, vol_shape):
    """Sample a batch using balanced foreground/background sampling.
    
    Automatically cycles through chunks to ensure all data is seen during training.
    After batches_per_case batches from current chunk, loads the next chunk.
    """
    H, W, D = vol_shape
    
    # If cache doesn't have current chunk loaded, load first chunk
    if cache.current_mods is None:
        cache._load_chunk(0)
    
    # Check if we should advance to next chunk
    # After batches_per_case batches, move to next chunk
    if cache.batches_from_current_chunk >= cache.batches_per_case:
        next_chunk = (cache.current_chunk_idx + 1) % cache.num_chunks
        cache._load_chunk(next_chunk)
    
    n_loaded = len(cache.current_mods) if cache.current_mods is not None else cache.n_cases
    has_fg = cache.fg_indices is not None and len(cache.fg_indices) > 0
    
    # Get batch from current chunk
    norm_coords_np, intens_np, labels_np = cache._sample_batch_from_chunk(
        n_loaded, H, W, D, has_fg, batch_size
    )
    
    # Increment batch counter
    cache.batches_from_current_chunk += 1
    
    # Convert to JAX arrays
    norm_coords = jnp.array(norm_coords_np)
    intens = jnp.array(intens_np)
    labels = jnp.array(labels_np, dtype=jnp.int32)
    
    return norm_coords, intens, labels