# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


SUMMARY_COLUMNS = [
    "run_id", "source", "target", "seed", "mc_dropout_rate", "mc_num_passes", "status",
    "final_weighted_f1", "final_macro_f1", "final_accuracy",
    "total_training_time_seconds", "total_mc_scoring_time_seconds",
    "total_evaluation_time_seconds", "total_runtime_seconds", "working_directory", "log_path",
]
ROUND_METRIC_COLUMNS = [
    "run_id", "source", "target", "seed", "round", "config_index", "data_percentage",
    "mc_dropout_rate", "mc_num_passes", "weighted_f1", "macro_f1", "accuracy",
]
EPOCH_TIMING_COLUMNS = [
    "run_id", "source", "target", "seed", "round", "epoch", "mc_dropout_rate", "mc_num_passes",
    "training_time_seconds", "validation_time_seconds", "mc_scoring_time_seconds",
    "total_epoch_time_seconds",
]
ROUND_TIMING_COLUMNS = [
    "run_id", "source", "target", "seed", "round", "mc_dropout_rate", "mc_num_passes",
    "training_time_seconds", "validation_time_seconds", "mc_scoring_time_seconds",
    "evaluation_time_seconds", "total_round_time_seconds",
]
PSEUDO_COLUMNS = [
    "run_id", "source", "target", "seed", "round", "mc_dropout_rate", "mc_num_passes",
    "q_all", "q_selected", "coverage", "churn", "selection_jaccard",
]
PER_CLASS_COLUMNS = [
    "run_id", "source", "target", "seed", "round", "mc_dropout_rate", "mc_num_passes",
    "class_id", "class_name", "predicted_count", "selected_count",
    "pseudo_accuracy", "selected_pseudo_accuracy", "coverage",
]


def ensure_run_dirs(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "mc_sample_diagnostics").mkdir(parents=True, exist_ok=True)
    return run_dir


def metrics_dir(ctx: dict) -> Path:
    return ensure_run_dirs(ctx["run_dir"]) / "metrics"


def append_csv(path: str | Path, row: dict, columns: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in columns})


def write_json(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def _base_row(ctx: dict) -> dict:
    return {
        "run_id": ctx.get("run_id"),
        "source": ctx.get("source"),
        "target": ctx.get("target"),
        "seed": ctx.get("seed"),
        "round": ctx.get("round"),
        "config_index": ctx.get("config_index"),
        "data_percentage": ctx.get("data_percentage"),
        "mc_dropout_rate": ctx.get("mc_dropout_rate", 0.5),
        "mc_num_passes": ctx.get("mc_num_passes", 100),
    }


def save_epoch_timing(ctx: dict, row: dict) -> None:
    out = {**_base_row(ctx), **row}
    append_csv(metrics_dir(ctx) / "epoch_timing.csv", out, EPOCH_TIMING_COLUMNS)


def save_round_timing(ctx: dict, row: dict) -> None:
    out = {**_base_row(ctx), **row}
    append_csv(metrics_dir(ctx) / "round_timing.csv", out, ROUND_TIMING_COLUMNS)


def save_round_metrics(ctx: dict, eval_results: dict) -> None:
    row = {
        **_base_row(ctx),
        "weighted_f1": eval_results.get("F1 Weighted"),
        "macro_f1": eval_results.get("F1 Macro"),
        "accuracy": eval_results.get("Accuracy"),
    }
    append_csv(metrics_dir(ctx) / "round_metrics.csv", row, ROUND_METRIC_COLUMNS)


def save_pseudo_label_diagnostics(ctx: dict, true_one_hot, pred_labels, selected_indices,
                                  reliability_scores, mean_prob, std_prob=None) -> None:
    run_dir = ensure_run_dirs(ctx["run_dir"])
    true_labels = np.asarray(true_one_hot).argmax(axis=1).astype(np.int16)
    pred_labels = np.asarray(pred_labels).astype(np.int16)
    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    selected = np.zeros(len(pred_labels), dtype=bool)
    selected[selected_indices] = True
    sample_index = np.arange(len(pred_labels), dtype=np.int64)
    reliability_scores = np.asarray(reliability_scores, dtype=np.float32)
    mean_prob = np.asarray(mean_prob, dtype=np.float32)

    q_all = float(np.mean(pred_labels == true_labels)) if len(pred_labels) else np.nan
    q_selected = float(np.mean(pred_labels[selected] == true_labels[selected])) if selected.any() else np.nan
    coverage = float(selected.mean()) if len(selected) else np.nan

    prev_pred = ctx.get("_previous_pseudo_label")
    prev_selected = ctx.get("_previous_selected_indices")
    churn = float(np.mean(pred_labels != prev_pred)) if prev_pred is not None and len(prev_pred) == len(pred_labels) else np.nan
    if prev_selected is None:
        selection_jaccard = np.nan
    else:
        a, b = set(map(int, selected_indices)), set(map(int, prev_selected))
        union = len(a | b)
        selection_jaccard = float(len(a & b) / union) if union else np.nan
    ctx["_previous_pseudo_label"] = pred_labels.copy()
    ctx["_previous_selected_indices"] = selected_indices.copy()

    append_csv(run_dir / "metrics" / "pseudo_label_metrics.csv", {
        **_base_row(ctx), "q_all": q_all, "q_selected": q_selected,
        "coverage": coverage, "churn": churn, "selection_jaccard": selection_jaccard,
    }, PSEUDO_COLUMNS)

    class_names = ctx.get("class_names") or [str(i) for i in range(mean_prob.shape[1])]
    for class_id, class_name in enumerate(class_names):
        pred_mask = pred_labels == class_id
        sel_mask = selected & pred_mask
        # Per-class diagnostics are grouped by predicted class because selection is per predicted class.
        append_csv(run_dir / "metrics" / "per_class_pseudo_label_metrics.csv", {
            **_base_row(ctx),
            "class_id": class_id,
            "class_name": class_name,
            "predicted_count": int(pred_mask.sum()),
            "selected_count": int(sel_mask.sum()),
            "pseudo_accuracy": float(np.mean(pred_labels[pred_mask] == true_labels[pred_mask])) if pred_mask.any() else np.nan,
            "selected_pseudo_accuracy": float(np.mean(pred_labels[sel_mask] == true_labels[sel_mask])) if sel_mask.any() else np.nan,
            "coverage": float(sel_mask.sum() / pred_mask.sum()) if pred_mask.any() else np.nan,
        }, PER_CLASS_COLUMNS)

    npz_data = {
        "sample_index": sample_index,
        "true_label": true_labels,
        "pseudo_label": pred_labels,
        "selected": selected,
        "mc_reliability_score": reliability_scores,
        "mean_prob": mean_prob,
    }
    if std_prob is not None:
        npz_data["std_prob"] = np.asarray(std_prob, dtype=np.float32)
    np.savez_compressed(run_dir / "mc_sample_diagnostics" / f"round_{int(ctx.get('round', 0)):03d}.npz", **npz_data)


def save_experiment_summary(ctx: dict, status: str, final_metrics: dict | None = None, error: str | None = None) -> None:
    totals = ctx.get("totals", {})
    final_metrics = final_metrics or {}
    row = {
        **_base_row(ctx),
        "status": status,
        "final_weighted_f1": final_metrics.get("F1 Weighted"),
        "final_macro_f1": final_metrics.get("F1 Macro"),
        "final_accuracy": final_metrics.get("Accuracy"),
        "total_training_time_seconds": totals.get("training", 0.0),
        "total_mc_scoring_time_seconds": totals.get("mc_scoring", 0.0),
        "total_evaluation_time_seconds": totals.get("evaluation", 0.0),
        "total_runtime_seconds": totals.get("runtime", 0.0),
        "working_directory": ctx.get("working_directory"),
        "log_path": ctx.get("log_path"),
    }
    append_csv(metrics_dir(ctx) / "experiment_summary.csv", row, SUMMARY_COLUMNS)
    write_json(Path(ctx["run_dir"]) / "status.json", {"status": status, "error": error, **row})
