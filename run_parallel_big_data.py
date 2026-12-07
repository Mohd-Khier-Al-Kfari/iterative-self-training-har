# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

"""
Run big-data SelfHAR transfer jobs in parallel.

This launcher keeps try_big_data.py as the single-run reference configuration,
but splits its seed/source/target loop into independent worker processes.
"""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing as mp
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Iterable


EXPERIMENT_CONFIG = "self_har_big_data"
DATASETS = ["mhealth_processed", "RealWorld_processed", "Pamap2_processed"]
DEFAULT_SEED_INDEXES = [0, 1, 2, 3, 4]
WINDOW_SIZE = 50 * 3
MAX_UNLABELLED_WINDOWS = 40000000
LEAVE_ONE_SUBJECT_OUT_CROSS_VALIDATION = False
TEST_SUBJECT_NUMBER = 0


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run try_big_data-style jobs with bounded parallelism.")
    parser.add_argument("--max-workers", type=int, default=4, help="Maximum parallel runs.")
    parser.add_argument(
        "--seed-indexes",
        type=int,
        nargs="+",
        default=DEFAULT_SEED_INDEXES,
        help="Seed indexes passed to generate_seed('experiment_seed_<i>'). Default matches try_big_data.py.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "parallel_big_data_logs",
        help="Directory for one log file per run.",
    )
    return parser.parse_args()


def build_jobs(seed_indexes: Iterable[int]) -> list[dict]:
    import self_har_utilities

    jobs: list[dict] = []
    for seed_index in seed_indexes:
        seed = self_har_utilities.generate_seed(f"experiment_seed_{seed_index}")
        for source in DATASETS:
            for target in DATASETS:
                if source == target:
                    continue
                jobs.append({
                    "seed_index": seed_index,
                    "seed": seed,
                    "source": source,
                    "target": target,
                })
    return jobs


def run_one(job: dict, logs_dir_str: str) -> dict:
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    from run_self_har import main

    logs_dir = Path(logs_dir_str)
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = (
        logs_dir
        / f"{timestamp}__seed{job['seed']}__{job['source']}_to_{job['target']}__{EXPERIMENT_CONFIG}.log"
    )

    with open(log_file, "w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            print(
                f"[START] config={EXPERIMENT_CONFIG} seed_index={job['seed_index']} "
                f"seed={job['seed']} source={job['source']} target={job['target']}"
            )
            try:
                main(
                    config=EXPERIMENT_CONFIG,
                    labelled_dataset_path=job["source"],
                    unlabelled_dataset_path=job["target"],
                    window_size=WINDOW_SIZE,
                    max_unlabelled_windows=MAX_UNLABELLED_WINDOWS,
                    leave_one_subject_out_cross_validation=LEAVE_ONE_SUBJECT_OUT_CROSS_VALIDATION,
                    test_subject_number=TEST_SUBJECT_NUMBER,
                    activity_mapping=ACTIVITY_MAPPING,
                    eval_on_unlabeled_dataset=True,
                    seed=job["seed"],
                )
                print("[DONE] status=ok")
                return {**job, "status": "ok", "log": str(log_file)}
            except Exception:
                traceback.print_exc()
                return {**job, "status": "failed", "log": str(log_file)}


def main() -> int:
    args = parse_args()
    jobs = build_jobs(args.seed_indexes)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] config={EXPERIMENT_CONFIG}")
    print(f"[INFO] jobs={len(jobs)} max_workers={args.max_workers}")
    print(f"[INFO] seed_indexes={args.seed_indexes}")
    print(f"[INFO] logs_dir={args.logs_dir.resolve()}")

    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=ctx) as executor:
        futures = [executor.submit(run_one, job, str(args.logs_dir.resolve())) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[RESULT] {result['status']} | seed={result['seed']} | "
                f"{result['source']} -> {result['target']} | log={result['log']}"
            )

    ok = sum(1 for result in results if result["status"] == "ok")
    failed = sum(1 for result in results if result["status"] == "failed")
    print(f"[SUMMARY] ok={ok} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
