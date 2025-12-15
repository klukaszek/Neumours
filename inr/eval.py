import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any

import numpy as np

from .model import evaluate_single_case


def evaluate_inr(params, state, config: Dict[str, Any], use_wandb: bool = True):
    """Optimized evaluation entrypoint that supports both dataset and cache
    backends and returns a compact metrics dict plus artifacts info.

    This function intentionally only returns metrics (no raw volumes) for
    memory efficiency and supports deterministic or first-N-case sampling.
    """
    num_classes = int(config["NUM_CLASSES"])
    fourier_freqs = int(config["FOURIER_FREQS"])  # may be None in some contexts

    train_cache = state.get("train_cache")
    val_cache = state.get("val_cache") or train_cache
    save_path = state.get("save_path")
    training_json_path = state.get("training_json_path")

    eval_cache = val_cache or train_cache
    is_dataset = hasattr(eval_cache, "case_paths") if eval_cache is not None else False

    eval_max_cases = int(config.get("EVAL_MAX_CASES", 32))
    eval_workers = int(config.get("EVAL_MAX_WORKERS", 4))
    eval_sample_mode = config.get("EVAL_SAMPLE_MODE", "random")

    if is_dataset:
        n_total_cases = len(eval_cache.case_paths)
        eval_set = "validation"
    else:
        if val_cache and getattr(val_cache, "n_cases", 0) > 0:
            eval_cache = val_cache
            n_total_cases = val_cache.n_cases
            eval_set = "validation"
        else:
            eval_cache = train_cache
            n_total_cases = min(5, train_cache.n_cases)
            eval_set = "training"

    # Determine which case indices to evaluate
    if eval_max_cases is None or eval_max_cases <= 0 or eval_max_cases >= n_total_cases:
        case_idx_list = list(range(n_total_cases))
    else:
        if eval_sample_mode == "first":
            case_idx_list = list(range(eval_max_cases))
        else:
            rng = np.random.default_rng(int(config.get("RNG_SEED", 0)))
            case_idx_list = list(rng.choice(n_total_cases, size=eval_max_cases, replace=False))

    n_cases = len(case_idx_list)
    print(f"Evaluating {n_cases} {eval_set} cases in parallel (subset of {n_total_cases} total)...")

    results = []
    results = []
    # Run sequentially to avoid resource throttling
    for case_idx in case_idx_list:
        if is_dataset:
            mods, seg = eval_cache._load_case_cached(case_idx)
            case_data = {"mods": mods, "seg": seg}
        else:
            case_data = eval_cache.cache[case_idx]
        
        # Run evaluation
        result = evaluate_single_case(case_idx, case_data, params, num_classes, fourier_freqs)
        results.append(result)

    results.sort(key=lambda x: x["case_idx"])

    # Aggregate metrics
    all_dice_scores = {c: [] for c in range(num_classes)}
    all_coverage_dice = []
    case_mean_dice = []

    for result in results:
        scores = result["class_scores"]
        cov_dice = result["coverage_dice"]
        mean_dice = result["mean_dice"]
        for c, score in scores.items():
            all_dice_scores[c].append(score)
        all_coverage_dice.append(cov_dice)
        case_mean_dice.append(mean_dice)

    mean_dice_per_class = {}
    for c in range(num_classes):
        valid_scores = [s for s in all_dice_scores[c] if not np.isnan(s)]
        if valid_scores:
            mean_dice_per_class[c] = float(np.mean(valid_scores))
        else:
            mean_dice_per_class[c] = 0.0

    overall_mean_dice = float(np.mean(case_mean_dice)) if case_mean_dice else 0.0
    overall_coverage_dice = float(np.mean(all_coverage_dice)) if all_coverage_dice else 0.0

    metrics = {
        **{f"val/dice_class_{c}": mean_dice_per_class[c] for c in range(num_classes)},
        "val/dice_mean": overall_mean_dice,
        "val/coverage_dice": overall_coverage_dice,
    }

    artifacts = {"num_eval_cases": n_cases}

    # Update training info sidecar JSON if present
    try:
        if training_json_path:
            try:
                with open(training_json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except FileNotFoundError:
                payload = {}
            payload.setdefault("results", {})
            payload["results"].update({
                "eval_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "val_dice_mean": overall_mean_dice,
                "val_dice_per_class": {int(c): float(v) for c, v in mean_dice_per_class.items()},
                "val_coverage_dice": overall_coverage_dice,
            })
            with open(training_json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
    except Exception as e:
        print(f"Warning: failed to update training_json_path: {e}")

    return metrics, artifacts
