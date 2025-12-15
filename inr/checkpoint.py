import json
import time
import pathlib
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import jax.numpy as jnp
import jax


class CheckpointManager:
    """Manages checkpoint saving, loading, and tracking for INR training.
    
    Maintains a single JSON file that tracks:
    - The 3 most recent checkpoints
    - The current best checkpoint
    - Run metadata (config, creation time, etc.)
    
    Checkpoints are serialized to NPZ files with flattened model parameters.
    """
    
    def __init__(self, run_dir: str | pathlib.Path, config: Optional[Dict[str, Any]] = None):
        """Initialize checkpoint manager.
        
        Args:
            run_dir: Directory where checkpoints and tracker JSON will be stored
            config: Optional training configuration to store in metadata
        """
        self.run_dir = pathlib.Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        self.tracker_path = self.run_dir / "checkpoints.json"
        
        # Initialize or load tracker
        if self.tracker_path.exists():
            with open(self.tracker_path, "r", encoding="utf-8") as f:
                self.tracker = json.load(f)
        else:
            self.tracker = {
                "run_metadata": {
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "config": config or {}
                },
                "latest": [],
                "best": None
            }
            self._save_tracker()
    
    def _save_tracker(self):
        """Save tracker JSON to disk."""
        with open(self.tracker_path, "w", encoding="utf-8") as f:
            json.dump(self.tracker, f, indent=2)
    
    def _flatten_params(self, params: Any) -> Dict[str, np.ndarray]:
        """Flatten model parameters for NPZ serialization.
        
        Args:
            params: List of layer dicts with 'W' and 'b' keys
            
        Returns:
            Flat dict with keys like 'W_0', 'b_0', 'W_1', 'b_1', etc.
        """
        """
        Support both list-of-layers (legacy) and nested dict/list pytrees.

        For legacy list-of-layers, keys remain `W_i`/`b_i`.
        For nested dicts, we don't attempt to flatmap keys to W/b pairs; instead
        callers should rely on the `params` object being saved directly in
        NPZ under the 'params' key (see save_checkpoint) — this function will
        only perform legacy flattening for backward compatibility.
        """
        flat = {}
        # Legacy format: list of dicts with 'W' and 'b'
        if isinstance(params, list):
            for i, layer in enumerate(params):
                flat[f"W_{i}"] = np.array(layer["W"])
                flat[f"b_{i}"] = np.array(layer["b"])
        # If dict-like, do not produce W_i keys; keep flat empty and rely on
        # saving the 'params' object for full fidelity.
        return flat
    
    def _unflatten_params(self, flat: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
        """Reconstruct model parameters from flattened NPZ format.
        
        Args:
            flat: Flat dict with keys like 'W_0', 'b_0', etc.
            
        Returns:
            List of layer dicts with 'W' and 'b' keys
        """
        # Find all unique layer indices (legacy format)
        layer_indices = sorted({int(k.split("_")[1]) for k in flat.keys() if k.startswith(("W_", "b_"))})

        params = []
        for i in layer_indices:
            W = flat[f"W_{i}"]
            b = flat[f"b_{i}"]
            params.append({"W": jnp.array(W), "b": jnp.array(b)})
        
        return params
    
    def save_checkpoint(
        self,
        params: Any,
        step: int,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False
    ) -> str:
        """Save a checkpoint and update tracker.
        
        Args:
            params: Model parameters to save
            step: Training step number
            metrics: Optional metrics dict (e.g., loss, dice scores)
            is_best: If True, save as best checkpoint
            
        Returns:
            Path to saved checkpoint file
        """
        metrics = metrics or {}
        
        # Generate filename
        if is_best:
            filename = "checkpoint_best.npz"
        else:
            filename = f"checkpoint_step{step:06d}.npz"
        
        checkpoint_path = self.run_dir / filename
        
        # Serialize parameters to NPZ. We support two representations for
        # backward compatibility:
        # 1) A pickled 'params' object (recommended) saved under the key
        #    'params' (this enables saving nested pytrees and JAX arrays)
        # 2) Legacy flattened 'W_i'/'b_i' keys for older checkpoints
        flat_params = self._flatten_params(params)

        # Convert params to numpy arrays recursively for pickling
        def _to_numpy(obj):
            if isinstance(obj, dict):
                return {k: _to_numpy(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_to_numpy(v) for v in obj)
            if isinstance(obj, (jnp.ndarray, np.ndarray)):
                return np.array(obj)
            return obj

        try:
            params_np = _to_numpy(params)
            # Store the picklable 'params' object; we wrap it in an object ndarray
            # so it can be written into the NPZ alongside other arrays.
            np.savez_compressed(checkpoint_path, params=np.array(params_np, dtype=object), **flat_params)
        except Exception:
            # Fall back to writing only flattened arrays if pickling fails
            np.savez_compressed(checkpoint_path, **flat_params)
        
        # Update tracker
        checkpoint_info = {
            "step": int(step),
            "filename": filename,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "metrics": {k: float(v) for k, v in metrics.items()}
        }
        
        if is_best:
            # Simply update the best entry (file gets overwritten)
            self.tracker["best"] = checkpoint_info
        else:
            # Add to latest list
            self.tracker["latest"].append(checkpoint_info)
            
            # Keep only 3 most recent (by step number)
            self.tracker["latest"] = sorted(
                self.tracker["latest"],
                key=lambda x: x["step"],
                reverse=True
            )[:3]
            
            # Remove old checkpoint files that are no longer tracked
            self._prune_old_checkpoints()
        
        self._save_tracker()
        return str(checkpoint_path)
    
    def _prune_old_checkpoints(self):
        """Remove checkpoint files that are no longer in the latest list."""
        # Get filenames that should be kept
        keep_filenames = {ckpt["filename"] for ckpt in self.tracker["latest"]}
        if self.tracker["best"] is not None:
            keep_filenames.add(self.tracker["best"]["filename"])
        
        # Find all checkpoint files in run directory
        for ckpt_file in self.run_dir.glob("checkpoints.npz"):
            if ckpt_file.name not in keep_filenames:
                try:
                    ckpt_file.unlink()
                except Exception:
                    pass
    
    def load_checkpoint(
        self,
        kind: str = "latest",
        index: int = 0
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Load a checkpoint.
        
        Args:
            kind: Either 'latest' or 'best'
            index: For 'latest', which checkpoint to load (0=most recent, 1=second most recent, 2=third)
            
        Returns:
            Tuple of (params, config) where params are model parameters and config is training config
        """
        if kind == "best":
            if self.tracker["best"] is None:
                raise ValueError("No best checkpoint available")
            checkpoint_info = self.tracker["best"]
        elif kind == "latest":
            if not self.tracker["latest"]:
                raise ValueError("No latest checkpoints available")
            if index >= len(self.tracker["latest"]):
                raise ValueError(f"Latest checkpoint index {index} out of range (have {len(self.tracker['latest'])})")
            checkpoint_info = self.tracker["latest"][index]
        else:
            raise ValueError(f"Invalid kind '{kind}', must be 'latest' or 'best'")
        
        # Load NPZ file
        checkpoint_path = self.run_dir / checkpoint_info["filename"]
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
        npz = np.load(str(checkpoint_path), allow_pickle=True)
        # Prefer the 'params' object if present
        if "params" in npz.files:
            arr = npz["params"]
            if arr.dtype == object and (arr.ndim == 0 or arr.size == 1):
                params = arr.item()
            else:
                params = arr
            # Convert numpy arrays to jax arrays recursively
            def _to_jnp(obj):
                if isinstance(obj, dict):
                    return {k: _to_jnp(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_to_jnp(v) for v in obj]
                if isinstance(obj, tuple):
                    return tuple(_to_jnp(v) for v in obj)
                if isinstance(obj, np.ndarray):
                    return jnp.array(obj)
                return obj

            params = _to_jnp(params)
        else:
            flat_params = {k: npz[k] for k in npz.files}
            params = self._unflatten_params(flat_params)
        
        # Get config from tracker
        config = self.tracker["run_metadata"]["config"]
        
        return params, config
    
    def get_checkpoint_info(self) -> Dict[str, Any]:
        """Get information about all tracked checkpoints.
        
        Returns:
            Dict with 'run_metadata', 'latest', and 'best' keys
        """
        return self.tracker.copy()
    
    def list_checkpoints(self) -> List[str]:
        """List available checkpoint kinds for UI display.
        
        Returns:
            List of strings like ['latest-0', 'latest-1', 'latest-2', 'best']
        """
        checkpoints = []
        for i in range(len(self.tracker["latest"])):
            checkpoints.append(f"latest-{i}")
        if self.tracker["best"] is not None:
            checkpoints.append("best")
        return checkpoints
    
    def parse_checkpoint_kind(self, checkpoint_str: str) -> Tuple[str, int]:
        """Parse a checkpoint string like 'latest-0' or 'best' into (kind, index).
        
        Args:
            checkpoint_str: String like 'latest-0', 'latest-1', or 'best'
            
        Returns:
            Tuple of (kind, index) where kind is 'latest' or 'best' and index is the checkpoint index
        """
        if checkpoint_str == "best":
            return ("best", 0)
        elif checkpoint_str.startswith("latest-"):
            try:
                index = int(checkpoint_str.split("-")[1])
                return ("latest", index)
            except (IndexError, ValueError):
                raise ValueError(f"Invalid checkpoint string: {checkpoint_str}")
        else:
            raise ValueError(f"Invalid checkpoint string: {checkpoint_str}")
