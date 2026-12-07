# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

"""
run_parallel_experiment_sets.py

- Imports main_multi_exp from run_multiple_self_har_experiments.py
- Runs your 6 (config, dataset_pair) jobs in parallel
- Max 4 concurrent workers
- Writes one log per job under ./parallel_experiment_logs/
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List, Tuple


# -------------------------
# Your requested experiment sets
# (cfg, dataset_pair, leave_one_subject_out_cross_validation)
# -------------------------
JOBS: List[Tuple[str, List[str], bool]] = [

    # -------------------------
    # supervised (LOSO=True only here)
    # -------------------------
    # ("supervised", ["Pamap2_processed", "RealWorld_processed"], True),
    # ("supervised", ["mhealth_processed", "RealWorld_processed"], True),
    # ("supervised", ["mhealth_processed", "Pamap2_processed"], True),
    #
    # ("self_har_big_data", ["mhealth_processed", "Pamap2_processed"], False),
    # ("self_har_big_data", ["Pamap2_processed", "RealWorld_processed"], False),
    # ("self_har_big_data", ["mhealth_processed", "RealWorld_processed"], False),

    # ("self_har_ssm_loop_testing_consistency", ["Pamap2_processed", "RealWorld_processed"], False),
    # ("self_har_ssm_loop_consistency", ["Pamap2_processed", "RealWorld_processed"], False),
    #
    # ("self_har_ssm_loop_testing_consistency", ["mhealth_processed", "RealWorld_processed"], False),

    # ("self_har_ssm_loop_consistency", ["mhealth_processed", "Pamap2_processed"], False),
    # ("self_har_ssm_loop_testing_consistency", ["mhealth_processed", "Pamap2_processed"], False),
    ("self_har_ssm_loop_consistency", ["mhealth_processed", "RealWorld_processed"], False),

    ("self_har_ssm_loop_probability", ["mhealth_processed", "Pamap2_processed"], False),
    #("self_har_ssm_loop_probability", ["Pamap2_processed", "RealWorld_processed"], False),
    ("self_har_ssm_loop_probability", ["mhealth_processed", "RealWorld_processed"], False),
]


MAX_WORKERS = 3


def _run_one(cfg: str, datasets: List[str], logs_dir_str: str, loso_cv: bool) -> dict:
    """
    Worker entrypoint (runs in a separate process).
    Imports your multi-exp module and calls main_multi_exp(...).
    """
    # Ensure module import works even if cwd is different
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))

    import run_multiple_self_har_experiments as multi  # same folder import

    logs_dir = Path(logs_dir_str)
    logs_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = logs_dir / f"{ts}__{cfg}__{datasets[0]}_and_{datasets[1]}__loso_{int(loso_cv)}.log"

    with open(log_file, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        print(f"[START] cfg={cfg} datasets={datasets} loso_cv={loso_cv}")
        try:
            multi.main_multi_exp(
                activity_mapping=None,
                datasets=datasets,
                experiment_config=cfg,
                leave_one_subject_out_cross_validation=loso_cv,
            )
            print("[DONE] status=ok")
            return {"cfg": cfg, "datasets": datasets, "loso_cv": loso_cv, "status": "ok", "log": str(log_file)}
        except Exception:
            traceback.print_exc()
            return {"cfg": cfg, "datasets": datasets, "loso_cv": loso_cv, "status": "failed", "log": str(log_file)}


def main() -> None:
    logs_dir = (Path(__file__).resolve().parent / "parallel_experiment_logs").resolve()
    print(f"[INFO] jobs={len(JOBS)} max_workers={MAX_WORKERS}")
    print(f"[INFO] logs_dir={logs_dir}")

    # "spawn" is safer than "fork" for CUDA-heavy workloads
    ctx = mp.get_context("spawn")

    results = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        futs = [ex.submit(_run_one, cfg, ds, str(logs_dir), loso) for cfg, ds, loso in JOBS]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[RESULT] {r['status']} | {r['cfg']} | {r['datasets']} | loso_cv={r['loso_cv']} | log={r['log']}")

    ok = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] == "failed")
    print(f"\n[SUMMARY] ok={ok} failed={failed}")


if __name__ == "__main__":
    main()
