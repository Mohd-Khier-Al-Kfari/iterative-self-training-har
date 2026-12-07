# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import sys
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[2]
SUPERVISED_ROOT = ROOT / "run" / "supervised"
PROCESSED_DATASETS_DIR = ROOT / "run" / "processed_datasets"

SUMMARY_PATTERN = "*_Fully_Supervised_results_summary.json"
SEED_RE = re.compile(r"_seed(\d+)_")
TRANSFER_RE = re.compile(r"^source\s+(.+?)\s+target\s+(.+)$")

ACTIVITY_MAPPING = {
    "sitting": "sitting",
    "Sitting and relaxing": "sitting",
    "sit": "sitting",
    "standing": "standing",
    "Standing still": "standing",
    "std": "standing",
    "stand": "standing",
    "lying": "lying",
    "Lying down": "lying",
    "running": "running",
    "jog": "running",
    "Jogging": "running",
    "Running": "running",
    "walking": "walking",
    "Walking": "walking",
    "walk": "walking",
    "wlk": "walking",
}

RAW_COLUMNS = [
    "source",
    "target",
    "transfer",
    "seed",
    "seed_run_index",
    "subject_index",
    "subject",
    "f1_weighted",
    "f1_macro",
    "accuracy",
    "file",
]

SUBJECT_COLUMNS = [
    "source",
    "target",
    "transfer",
    "subject_index",
    "subject",
    "n",
    "mean_f1_weighted",
    "std_f1_weighted",
    "mean_f1_macro",
    "std_f1_macro",
    "mean_accuracy",
    "std_accuracy",
    "files_used",
]

TRANSFER_COLUMNS = [
    "source",
    "target",
    "transfer",
    "n",
    "subjects",
    "seeds_or_runs",
    "mean_f1_weighted",
    "std_f1_weighted",
    "mean_f1_macro",
    "std_f1_macro",
    "mean_accuracy",
    "std_accuracy",
    "files_used",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report supervised LOSO labeled/test performance by transfer and subject."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=SUPERVISED_ROOT,
        help="Root directory containing supervised 'source <src> target <tgt>' folders.",
    )
    parser.add_argument(
        "--processed-datasets-dir",
        type=Path,
        default=PROCESSED_DATASETS_DIR,
        help="Directory containing processed dataset pickle files.",
    )
    parser.add_argument(
        "--pattern",
        default=SUMMARY_PATTERN,
        help="Summary JSON filename glob to scan inside transfer folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output CSVs. Defaults to <root>.",
    )
    return parser.parse_args()


def add_repo_to_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def clean_dataset_name(name: str) -> str:
    return name.replace("_processed", "")


def processed_dataset_name(name: str) -> str:
    return name if name.endswith("_processed") else f"{name}_processed"


def parse_transfer_dir(path: Path) -> tuple[str, str] | None:
    match = TRANSFER_RE.match(path.name)
    if not match:
        return None
    return clean_dataset_name(match.group(1)), clean_dataset_name(match.group(2))


def parse_seed(path: Path) -> str:
    match = SEED_RE.search(path.name)
    return match.group(1) if match else ""


def load_subject_order(source: str, processed_datasets_dir: Path) -> list[str]:
    add_repo_to_path()
    import data_pre_processing

    dataset_path = processed_datasets_dir / f"{processed_dataset_name(source)}.pkl"
    with dataset_path.open("rb") as f:
        dataset_dict = pickle.load(f)

    user_datasets, _ = data_pre_processing.select_and_rename_target_activities(
        dataset_dict["user_split"],
        ACTIVITY_MAPPING,
        verbose=0,
    )
    return list(user_datasets.keys())


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def eval_entry(configs: list[dict]) -> dict | None:
    for entry in reversed(configs):
        if entry.get("type") == "har_full_train" and isinstance(entry.get("eval_results"), dict):
            return entry
    for entry in reversed(configs):
        if isinstance(entry.get("eval_results"), dict):
            return entry
    return None


def read_metrics(path: Path) -> dict | None:
    try:
        configs = json.loads(path.read_text())
    except Exception:
        return None
    if not isinstance(configs, list):
        return None

    entry = eval_entry(configs)
    if entry is None:
        return None

    metrics = entry["eval_results"]
    return {
        "f1_weighted": as_float(metrics.get("F1 Weighted")),
        "f1_macro": as_float(metrics.get("F1 Macro")),
        "accuracy": as_float(metrics.get("Accuracy")),
    }


def subject_mapping_for_files(files: list[Path], subjects: list[str]) -> list[tuple[Path, str, int, str]]:
    if not subjects:
        return []

    with_seed: dict[str, list[Path]] = {}
    without_seed: list[Path] = []
    for path in files:
        seed = parse_seed(path)
        if seed:
            with_seed.setdefault(seed, []).append(path)
        else:
            without_seed.append(path)

    mapped: list[tuple[Path, str, int, str]] = []
    for seed in sorted(with_seed):
        seed_files = sorted(with_seed[seed])
        for index, path in enumerate(seed_files):
            subject_index = index % len(subjects)
            mapped.append((path, seed, subject_index, subjects[subject_index]))

    for index, path in enumerate(sorted(without_seed)):
        subject_index = index % len(subjects)
        seed_run_index = index // len(subjects)
        mapped.append((path, f"run{seed_run_index}", subject_index, subjects[subject_index]))

    return sorted(mapped, key=lambda item: item[0].name)


def collect_raw_rows(root: Path, processed_datasets_dir: Path, pattern: str) -> list[dict]:
    rows: list[dict] = []
    subject_cache: dict[str, list[str]] = {}

    for transfer_dir in sorted(path for path in root.glob("source * target *") if path.is_dir()):
        transfer = parse_transfer_dir(transfer_dir)
        if transfer is None:
            continue
        source, target = transfer
        if source not in subject_cache:
            subject_cache[source] = load_subject_order(source, processed_datasets_dir)
        subjects = subject_cache[source]
        files = sorted(transfer_dir.glob(pattern))

        for path, seed, subject_index, subject in subject_mapping_for_files(files, subjects):
            metrics = read_metrics(path)
            if metrics is None:
                continue
            rows.append({
                "source": source,
                "target": target,
                "transfer": f"{source}_to_{target}",
                "seed": seed if not seed.startswith("run") else "",
                "seed_run_index": seed if seed.startswith("run") else "",
                "subject_index": subject_index,
                "subject": subject,
                **metrics,
                "file": str(path),
            })

    return rows


def finite_values(rows: list[dict], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key, math.nan)
        if isinstance(value, float) and math.isfinite(value):
            values.append(value)
    return values


def sample_mean(values: list[float]) -> float:
    return mean(values) if values else math.nan


def sample_std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else math.nan


def fmt_float(value: float) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.10g}"


def aggregate_rows(rows: list[dict], group_keys: list[str], extra_fields: dict[str, callable]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    output = []
    for group, group_rows in sorted(grouped.items()):
        out = dict(zip(group_keys, group))
        weighted = finite_values(group_rows, "f1_weighted")
        macro = finite_values(group_rows, "f1_macro")
        accuracy = finite_values(group_rows, "accuracy")
        out.update({
            "n": len(group_rows),
            "mean_f1_weighted": sample_mean(weighted),
            "std_f1_weighted": sample_std(weighted),
            "mean_f1_macro": sample_mean(macro),
            "std_f1_macro": sample_std(macro),
            "mean_accuracy": sample_mean(accuracy),
            "std_accuracy": sample_std(accuracy),
            "files_used": len(group_rows),
        })
        for field, builder in extra_fields.items():
            out[field] = builder(group_rows)
        output.append(out)
    return output


def build_subject_rows(raw_rows: list[dict]) -> list[dict]:
    return aggregate_rows(
        raw_rows,
        ["source", "target", "transfer", "subject_index", "subject"],
        {},
    )


def build_transfer_rows(raw_rows: list[dict]) -> list[dict]:
    return aggregate_rows(
        raw_rows,
        ["source", "target", "transfer"],
        {
            "subjects": lambda rows: ",".join(sorted({str(row["subject"]) for row in rows})),
            "seeds_or_runs": lambda rows: ",".join(sorted({
                str(row["seed"] or row["seed_run_index"]) for row in rows
                if row.get("seed") or row.get("seed_run_index")
            })),
        },
    )


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            clean_row = {}
            for column in columns:
                value = row.get(column, "")
                clean_row[column] = fmt_float(value) if isinstance(value, float) else value
            writer.writerow(clean_row)


def main() -> int:
    args = parse_args()
    root = args.root
    output_dir = args.output_dir or root

    raw_rows = collect_raw_rows(root, args.processed_datasets_dir, args.pattern)
    subject_rows = build_subject_rows(raw_rows)
    transfer_rows = build_transfer_rows(raw_rows)

    write_csv(output_dir / "supervised_loso_subject_results.csv", raw_rows, RAW_COLUMNS)
    write_csv(output_dir / "supervised_loso_subject_mean_std.csv", subject_rows, SUBJECT_COLUMNS)
    write_csv(output_dir / "supervised_loso_transfer_mean_std.csv", transfer_rows, TRANSFER_COLUMNS)

    print(f"Read {len(raw_rows)} supervised LOSO result files from {root}")
    print(f"Wrote {output_dir / 'supervised_loso_subject_results.csv'}")
    print(f"Wrote {output_dir / 'supervised_loso_subject_mean_std.csv'}")
    print(f"Wrote {output_dir / 'supervised_loso_transfer_mean_std.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
