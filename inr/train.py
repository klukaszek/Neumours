import os
import json
import time
import pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple

import numpy as np
import jax
import jax.numpy as jnp
import optax
import wandb

from .dataloader import build_train_val_caches, sample_batch
from .checkpoint import CheckpointManager
# Optional jax-dataloader import is no longer used in this file; kept for compatibility
try:
    from jax_dataloader import DataLoader as JaxDataLoader  # noqa: F401
except Exception:
    JaxDataLoader = None  # noqa: F401
from .model import init_model, make_loss_and_grad, predict_slice, evaluate_single_case
from .eval import evaluate_inr as evaluate_inr_fn


def train_inr(config: Dict[str, Any], use_wandb: bool = True, resume_from: str | pathlib.Path | None = None):
    data_root = pathlib.Path(config["DATA_ROOT"])
    num_folds = int(config["NUM_FOLDS"])
    fold_index = int(config["FOLD_INDEX"])
    global_batch_size = int(config["GLOBAL_BATCH_SIZE"])
    micro_batch_size = int(config["MICRO_BATCH_SIZE"])
    fourier_freqs = int(config["FOURIER_FREQS"])
    hidden_dims = list(config["HIDDEN_DIMS"])
    lr = float(config["LR"])
    min_lr = float(config["MIN_LR"])
    warmup_steps = int(config["WARMUP_STEPS"])
    train_steps = int(config["TRAIN_STEPS"])
    rng_seed = int(config["RNG_SEED"])
    num_classes = int(config["NUM_CLASSES"])
    dice_weight = float(config["DICE_WEIGHT"])
    class_weights = list(config["CLASS_WEIGHTS"])
    # We always use the full dataset; remove case limit usage
    clip_norm = float(config["CLIP_NORM"])
    optimizer_choice = config.get("OPTIMIZER_CHOICE", "adamw")

    jax_key = jax.random.PRNGKey(rng_seed)

    # We always use the in-memory StreamingBraTSCache in `dataloader.py`
    train_cache, val_cache, vol_shape, info = build_train_val_caches(
        data_root=data_root,
        case_limit=None,
        num_folds=num_folds,
        fold_index=fold_index,
        rng_seed=rng_seed,
        cache_size=int(config.get("CACHE_SIZE", 10)),
        batches_per_case=int(config.get("BATCHES_PER_CASE", 100)),
        foreground_ratio=float(config.get("FOREGROUND_RATIO", 0.5)),
    )

    H, W, D = vol_shape

    all_cases_full = info["all_cases_full"]
    train_cases = info["train_cases"]
    val_cases = info["val_cases"]
    folds = info["folds"]

    accum_steps = int((global_batch_size + micro_batch_size - 1) // micro_batch_size)

    log_config = dict(config)
    # num_modalities comes from the cache
    n_modalities = train_cache.n_modalities
    log_config.update(
        {
            "accum_steps": accum_steps,
            "volume_shape": vol_shape,
               # These may be dataset-backed or cache-backed
               "num_modalities": train_cache.n_modalities,
               "total_cases": len(info.get("all_cases_full", [])),
               "train_cases": len(info.get("train_cases", [])),
               "val_cases": len(info.get("val_cases", [])),
            "fold_sizes": [len(f) for f in folds],
        }
    )

    run = None
    save_path = None
    if use_wandb:
        # Prefer a thread-based background sender if available; this helps avoid
        # interactive hangs that can happen in certain W&B/network/thread setups
        # (e.g., notebooks on macOS where forked IPC can cause issues).
        wandb_settings = None
        try:
            from wandb import Settings as WandbSettings  # type: ignore

            wandb_settings = WandbSettings(start_method="thread")
        except Exception:
            wandb_settings = None

        if wandb_settings is not None:
            run = wandb.init(
                project=config.get("WANDB_PROJECT", "brats-inr-segmentation"),
                entity=config.get("WANDB_ENTITY"),
                name=config.get("WANDB_RUN_NAME"),
                config=log_config,
                tags=config.get("WANDB_TAGS"),
                notes=config.get("WANDB_NOTES"),
                settings=wandb_settings,
            )
        else:
            run = wandb.init(
                project=config.get("WANDB_PROJECT", "brats-inr-segmentation"),
                entity=config.get("WANDB_ENTITY"),
                name=config.get("WANDB_RUN_NAME"),
                config=log_config,
                tags=config.get("WANDB_TAGS"),
                notes=config.get("WANDB_NOTES"),
            )
        save_path = pathlib.Path(f"./artifacts/brats-inr-segmentation/{run.name}/")
        print(f"W&B run initialized: {getattr(run, 'name', None)}", flush=True)
    else:
        save_path = pathlib.Path("./artifacts/brats-inr-segmentation/offline/")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.mkdir(parents=True, exist_ok=True)

    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(save_path, config=log_config)

    # Sample a small batch to initialize the model input dimension
    jax_key, sample_key = jax.random.split(jax_key)
    # sample_batch now returns patches: (B, 3, 3, 3, M)
    coords_s, patches_s, _ = sample_batch(sample_key, 4, train_cache, vol_shape)
    
    # FIX: Define in_dim from the sampled coordinates (likely 3)
    in_dim = coords_s.shape[-1]
    
    jax_key, params_key = jax.random.split(jax_key)
    jax_key, params = init_model(params_key, fourier_freqs, hidden_dims, num_classes, n_modalities=n_modalities)

    # Calculate total parameters for nested dict structure
    def count_params(p):
        if isinstance(p, dict):
            if "W" in p and "b" in p:
                return p["W"].size + p["b"].size
            return sum(count_params(v) for v in p.values())
        elif isinstance(p, list):
            return sum(count_params(v) for v in p)
        return 0

    sum_params = count_params(params)
    print("Total parameters:", sum_params)
    if run is not None:
        run.config.update({"input_dim": in_dim, "total_parameters": sum_params})
        run.summary["model_parameters"] = sum_params

    # The optax `warmup_cosine_decay_schedule` expects `decay_steps` to be the
    # total schedule length (including warmup), so pass `train_steps` here.
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=warmup_steps,
        decay_steps=max(1, train_steps),
        end_value=min_lr,
    )

    if optimizer_choice == "muon":
        # Muon applies Newton-Schulz orthogonalization to 2D matrices (MLP weights),
        # while non-2D params (conv kernels, biases) fall back to AdamW automatically.
        optimizer = optax.chain(
            optax.clip_by_global_norm(clip_norm),
            optax.contrib.muon(learning_rate=schedule, weight_decay=0.01)
        )
    else:
        optimizer = optax.chain(optax.clip_by_global_norm(clip_norm), optax.adamw(schedule))

    opt_state = optimizer.init(params)
    loss_and_grad = make_loss_and_grad(num_classes, class_weights, dice_weight, fourier_freqs)

    # Warm-up JIT compile and time it so we can observe delays that occur during
    # the first call (compilation). This can be slow, especially if run within
    # an environment that spawns networked threads (e.g. W&B). Use a small sample
    # batch from either the dataset or cache path so we can trigger compilation.
    try:
        import time as _time
        _t0 = _time.time()
        jax_key, sample_key = jax.random.split(jax_key)
        coords_tmp, patches_tmp, labs_tmp = sample_batch(sample_key, min(8, micro_batch_size), train_cache, vol_shape)
        # Ensure types are correct
        coords_tmp = jnp.array(coords_tmp)
        patches_tmp = jnp.array(patches_tmp)
        labs_tmp = jnp.array(labs_tmp, dtype=jnp.int32)
        # Call once to force JIT compile and measure time
        _ = loss_and_grad(params, coords_tmp, patches_tmp, labs_tmp)
        _t1 = _time.time()
        print(f"loss_and_grad JIT compile+call took {_t1 - _t0:.2f}s", flush=True)
    except Exception as _e:
        print("Warning: warmup JIT compile failed:", _e, flush=True)

    # The microbatch logic uses the cache-based `sample_batch` function below

    def microbatch_step(local_params, local_opt_state, rng_key_inner):
        # Initialize gradient accumulator with same structure as params
        grads_acc = jax.tree_util.tree_map(lambda x: jnp.zeros_like(x), local_params)
        
        loss_acc = 0.0
        ce_pc_acc = jnp.zeros((num_classes,))
        dice_pc_acc = jnp.zeros((num_classes,))
        key_inner = rng_key_inner
        for _ in range(accum_steps):
            key_inner, sub = jax.random.split(key_inner)
            coords, patches, labels = sample_batch(sub, micro_batch_size, train_cache, vol_shape)
            (loss_val, aux), grads = loss_and_grad(local_params, coords, patches, labels)
            loss_acc += float(loss_val)
            ce_pc_acc = ce_pc_acc + aux["ce_per_class"]
            dice_pc_acc = dice_pc_acc + aux["dice_per_class"]
            
            # Accumulate gradients
            grads_acc = jax.tree_util.tree_map(lambda ga, g: ga + g, grads_acc, grads)
            
        # Average gradients
        grads_mean = jax.tree_util.tree_map(lambda g: g / accum_steps, grads_acc)
        updates, local_opt_state = optimizer.update(grads_mean, local_opt_state, local_params)
        local_params = optax.apply_updates(local_params, updates)
        aux_mean = {
            "ce_per_class": ce_pc_acc / accum_steps,
            "dice_per_class": dice_pc_acc / accum_steps,
        }
        return local_params, local_opt_state, loss_acc / accum_steps, aux_mean

    loss_history = []
    dice_history = [[] for _ in range(num_classes)]
    ce_history = [[] for _ in range(num_classes)]

    start_step = 0
    if resume_from is not None:
        ckpt_path = pathlib.Path(resume_from)
        if ckpt_path.is_file():
            npz = np.load(str(ckpt_path), allow_pickle=True)
            if "params" in npz.files:
                arr = npz["params"]
                if arr.dtype == object and (arr.ndim == 0 or arr.size == 1):
                    params = arr.item()
                else:
                    params = arr
            else:
                try:
                    pass
                except Exception:
                    pass
                # raise NotImplementedError("Loading old flat checkpoints into new architecture is not supported.")
                pass
            print(f"Resuming training from checkpoint {ckpt_path}")
        else:
            print(f"Warning: resume_from path not found: {ckpt_path}")

    best_val_dice = None
    best_step = None

    checkpoint_every_steps = int(config.get("CHECKPOINT_EVERY_STEPS", 200))
    eval_every_steps = int(config.get("EVAL_EVERY_STEPS", 0))

    start = time.time()
    mid_z = D // 2
    vis_cache = val_cache if val_cache else train_cache
    vis_case_index = 0

    for step in range(1, train_steps + 1):
        jax_key, step_key = jax.random.split(jax_key)
        params, opt_state, loss_val, aux = microbatch_step(params, opt_state, step_key)
        loss_history.append(float(loss_val))
        dice_k = aux["dice_per_class"]
        ce_k = aux["ce_per_class"]

        metrics = {"train/loss": float(loss_val), "train/step": step}
        for k in range(num_classes):
            dice_history[k].append(float(dice_k[k]))
            ce_history[k].append(float(ce_k[k]))
            metrics[f"train/dice_class_{k}"] = float(dice_k[k])
            metrics[f"train/ce_class_{k}"] = float(ce_k[k])
        metrics["train/dice_mean"] = float(dice_k.mean())
        metrics["train/ce_mean"] = float(ce_k.mean())

        if run is not None:
            wandb.log(metrics, step=step)

        # Track best training dice and save as best checkpoint if improved (EVERY STEP)
        current_train_dice = float(dice_k.mean())
        if best_val_dice is None or current_train_dice > best_val_dice:
            best_val_dice = current_train_dice
            best_step = int(step)
            # Save best checkpoint with full metrics
            best_metrics = {
                "train_loss": float(loss_val),
                "train_dice_mean": best_val_dice,
            }
            # Add per-class dice scores to best metrics
            for k in range(num_classes):
                best_metrics[f"train_dice_class_{k}"] = float(dice_k[k])
            
            checkpoint_manager.save_checkpoint(params, step, best_metrics, is_best=True)
            print(f"Saved new best checkpoint at step {step} with train_dice_mean={best_val_dice:.4f}")

        if step % checkpoint_every_steps == 0:
            # Save checkpoint using checkpoint manager
            checkpoint_metrics = {
                "train_loss": float(loss_val),
                "train_dice_mean": float(dice_k.mean()),
            }
            # Add per-class dice scores
            for k in range(num_classes):
                checkpoint_metrics[f"train_dice_class_{k}"] = float(dice_k[k])
            
            checkpoint_path = checkpoint_manager.save_checkpoint(params, step, checkpoint_metrics)
            print(f"Saved checkpoint to {checkpoint_path}")

        if step % max(train_steps // 10, 1) == 0:
            pred_slice = predict_slice(
                params,
                cache=vis_cache,
                vol_shape=vol_shape,
                z=mid_z,
                fourier_freqs=fourier_freqs,
                case_index=vis_case_index,
            )
            print(
                f"Step {step}/{train_steps} loss={loss_val:.4f} dice_mean={float(dice_k.mean()):.4f}",
                f"slice_pred_shape={np.array(pred_slice).shape}",
            )



        # Optionally run evaluation during training every `eval_every_steps`
        if eval_every_steps and (step % eval_every_steps == 0):
            # Build a temporary state for evaluation
            temp_state = {
                "params": params,
                "train_cache": train_cache,
                "val_cache": val_cache,
                "vol_shape": vol_shape,
            }
            metrics, artifacts = evaluate_inr_fn(params, temp_state, config, use_wandb=use_wandb)
            # If validation mean dice improved, save checkpoint_best (overrides training dice)
            val_dice_mean = metrics.get("val/dice_mean")
            if val_dice_mean is not None and (best_val_dice is None or val_dice_mean > best_val_dice):
                best_val_dice = float(val_dice_mean)
                best_step = int(step)
                # Save best checkpoint using checkpoint manager
                best_metrics = {"val_dice_mean": best_val_dice}
                checkpoint_manager.save_checkpoint(params, step, best_metrics, is_best=True)
                print(f"Saved new best checkpoint at step {step} with val_dice_mean={best_val_dice:.4f}")

    training_time = time.time() - start
    print(f"Training time: {training_time:.2f}s")
    if run is not None:
        run.summary["training_time_seconds"] = training_time



    state = {
        "params": params,
        "train_cache": train_cache,
        "val_cache": val_cache,
        "vol_shape": vol_shape,
        "loss_history": loss_history,
        "dice_history": dice_history,
        "ce_history": ce_history,
        "best_val_dice": best_val_dice,
        "best_step": best_step,
        "save_path": save_path,
        "checkpoint_manager": checkpoint_manager,
    }
    return params, state


def evaluate_inr(params, state, config: Dict[str, Any], use_wandb: bool = True):
    return evaluate_inr_fn(params, state, config, use_wandb=use_wandb)