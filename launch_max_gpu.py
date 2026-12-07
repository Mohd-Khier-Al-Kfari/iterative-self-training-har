#!/usr/bin/env python3
# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

"""
Launch multiple experiments while ensuring you never have more than MAX_PARALLEL
python processes running under your user at the same time.

- Counts *all* python processes owned by the current user (CPU or GPU).
- The launcher process itself is NOT counted.
- Launches jobs in a fixed order.
- Detaches jobs (nohup-like) by using start_new_session=True and log redirection.

Usage:
  nohup python -u launch_max3_python.py > output_launcher_max3_python.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Job:
    script: str
    log_path: str


# ---------------------------------------------------------------------
# Launch order (your requested order + the two added at the end)
# ---------------------------------------------------------------------
JOBS_IN_ORDER: List[Job] = [
    Job("try_prob.py", "output_self_har_ssm_loop_prob.log"),
    Job("run_multiple_self_har_experiments.py", "output_self_har_ssm_loop_combined.log"),
    Job("try_cons.py", "output_self_har_ssm_loop_cons.log"),
    Job("try_cons_testing.py", "output_self_har_ssm_loop_testing_consistency.log"),
    Job("try_big_data.py", "output_self_har_ssm_data.log"),
    Job("try_supervised.py", "output_supervised.log"),
]


def _get_user() -> str:
    return os.environ.get("USER") or subprocess.check_output(["whoami"]).decode().strip()


def _list_user_python_procs(user: str) -> List[Tuple[int, str]]:
    """
    Return a list of (pid, cmdline) for python processes owned by `user`.
    """
    # pid, comm, args (comm is executable name like python/python3)
    out = subprocess.check_output(["ps", "-u", user, "-o", "pid=,comm=,args="]).decode("utf-8", "replace")
    procs: List[Tuple[int, str]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            continue
        pid_s, comm = parts[0], parts[1]
        args = parts[2] if len(parts) >= 3 else comm
        try:
            pid = int(pid_s)
        except ValueError:
            continue

        # Count only python executables
        if "python" not in comm.lower():
            continue

        procs.append((pid, args))
    return procs


def _count_user_python_procs_excluding_launcher(user: str, launcher_pid: int, launcher_name: str) -> int:
    """
    Count python processes owned by user, excluding:
      - the launcher PID itself
      - any python process whose cmdline contains the launcher script name
    """
    procs = _list_user_python_procs(user)
    count = 0
    for pid, cmd in procs:
        if pid == launcher_pid:
            continue
        if launcher_name and launcher_name in cmd:
            continue
        count += 1
    return count


def _script_is_already_running(user: str, script: str) -> bool:
    """
    If the script is already running (under python), do not launch again.
    """
    try:
        subprocess.check_call(
            ["pgrep", "-u", user, "-f", rf"python.*{script}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def _rotate_log_if_exists(path: str) -> None:
    if not os.path.exists(path):
        return
    ts = time.strftime("%Y%m%d-%H%M%S")
    os.rename(path, f"{path}.bak_{ts}")


def _launch_detached(job: Job, workdir: str, python_exe: str, dry_run: bool) -> None:
    """
    Launch a python script detached (nohup-like) and redirect stdout/stderr to a log file.
    """
    log_abs = os.path.join(workdir, job.log_path)
    script_abs = os.path.join(workdir, job.script)

    _rotate_log_if_exists(log_abs)

    cmd = [python_exe, "-u", script_abs]
    print(f"[LAUNCH] {time.strftime('%F %T')} -> {' '.join(cmd)}  > {job.log_path}")

    if dry_run:
        return

    # Open in append-binary, unbuffered
    log_f = open(log_abs, "ab", buffering=0)

    subprocess.Popen(
        cmd,
        cwd=workdir,
        stdout=log_f,
        stderr=log_f,
        start_new_session=True,  # detach from terminal (nohup-like)
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-parallel", type=int, default=3, help="Max python processes by you (default: 3)")
    ap.add_argument("--poll-secs", type=int, default=60*60, help="Re-check interval seconds (default: 10)")
    ap.add_argument("--workdir", type=str, default=os.getcwd(), help="Directory of scripts (default: cwd)")
    ap.add_argument("--dry-run", action="store_true", help="Only print, do not launch")
    args = ap.parse_args()

    user = _get_user()
    launcher_pid = os.getpid()
    launcher_name = os.path.basename(__file__)
    python_exe = sys.executable  # uses the current conda env python

    print(f"[INFO] user={user}")
    print(f"[INFO] workdir={args.workdir}")
    print(f"[INFO] python_exe={python_exe}")
    print(f"[INFO] launcher_pid={launcher_pid} (not counted)")
    print(f"[INFO] max_parallel={args.max_parallel}")
    print("[INFO] job order:")
    for i, j in enumerate(JOBS_IN_ORDER, 1):
        print(f"  {i}) {j.script} -> {j.log_path}")

    for job in JOBS_IN_ORDER:
        if _script_is_already_running(user, job.script):
            print(f"[SKIP] already running: {job.script}")
            continue

        while True:
            running_cnt = _count_user_python_procs_excluding_launcher(user, launcher_pid, launcher_name)
            if running_cnt < args.max_parallel:
                break
            print(
                f"[WAIT] {time.strftime('%F %T')} running_python_by_you={running_cnt} "
                f">= {args.max_parallel}. Sleeping {args.poll_secs}s..."
            )
            time.sleep(args.poll_secs)

        _launch_detached(job, workdir=args.workdir, python_exe=python_exe, dry_run=args.dry_run)
        time.sleep(60)

    print("[DONE] All jobs launched respecting max_parallel.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
