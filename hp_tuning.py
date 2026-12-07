# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

"""
Sequential HP tuning (sigmoid schedule) for SelfHAR.

This script is intentionally simple and function-based. It does **not** talk to
wandb yet. It just:

0) Defines all global paths, HP ranges, and constants.
1) Reads the base experiment JSON (polynomial template).
2) Creates a sigmoid data-percentage schedule.
3) Builds one hyperparameter combination (the "first" one).
4) Saves 3 JSON configs (one per selection method) under:
       /home/mkfari/har/sample_configs/hp tuning
5) Runs SelfHAR using RealWorld male → RealWorld female for:
       - 3 selection methods
       - 3 seeds per method  (9 runs total, seeds parallel within a method)
6) Parses the unlabelled summary JSON from each run, extracts the **last**
   F1 Weighted, and reports:
       - mean last F1w per selection method
       - global mean last F1w over all 9 runs

Later, this can be wrapped by wandb as the evaluation function for Bayesian
hyperparameter optimization.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

import self_har_utilities
from run_self_har import main as run_self_har_main

import shutil

try:
    import wandb  # optional dependency
except ImportError:  # pragma: no cover - optional
    wandb = None  # type: ignore

# ============================================================================
# 0) Global constants and configuration
# ============================================================================

# Path to the polynomial-based base config (existing template)
BASE_CONFIG_PATH = Path(
    "/home/mkfari/har/sample_configs/hp_tuning_polynomial_self_har.json"
)

# Output folder for the new sigmoid-based HP configs
HP_OUTPUT_DIR = Path("/home/mkfari/har/sample_configs/hp tuning")

# Base directory where the DE exp is
SELFHAR_DEFAULT_ROOT = Path("/home/mkfari/har/run/selfhar_sigmoid_hp")

# Base directory to store SelfHAR runs for these HP trials
SELFHAR_RUN_ROOT = Path("/home/mkfari/har/run/hp tuning")

# Pattern of the summary file for the *unlabelled* set
UNLABELLED_SUMMARY_PATTERN = "*Self_HAR_results_summary_unlabelled*.json"

# Selection methods for which we create configs
SELECTION_METHODS: List[str] = [
    "probability",
    "consistency",
    "testing consistency",
]

# Sigmoid schedule defaults
NUM_CLASSES_DEFAULT = 5
NUM_STEPS_DEFAULT = 30

# Hyperparameter ranges (can be expanded later)
HP_RANGES: Dict[str, List[Any]] = {
    "learning_rate": [1e-2, 5e-3, 1e-3, 5e-4],
    "disc_lr": [1e-2, 5e-3, 1e-3, 5e-4],
    "batch_size": [32],
    "weight_decay": [1e-4, 1e-5, 1e-6],
    "shape": [1,2,3,4,5],
    "num_epochs": [5],          # single value for now
    "optimizer": ["adam"],      # can be extended later
}

# ============================================================================
# W&B / Bayesian optimization globals
# ============================================================================

# Name of the metric we optimize with bayesian sweeps
WANDB_METRIC_NAME = "f1_mean"

# Default project name for these sigmoid-based HP-tuning runs
WANDB_PROJECT_NAME = "SelfHAR_Sigmoid_HP old CNN"
# WANDB_PROJECT_NAME = "SelfHAR_Exponential_HP"

# Sweep configuration for wandb Bayesian optimization.
# You can import this from another script that creates & runs the sweep.
SWEEP_CONFIG: Dict[str, Any] = {
    "method": "bayes",
    "metric": {"name": WANDB_METRIC_NAME, "goal": "maximize"},
    "parameters": {
        "learning_rate": {"values": HP_RANGES["learning_rate"]},
        "disc_lr": {"values": HP_RANGES["disc_lr"]},
        "batch_size": {"values": HP_RANGES["batch_size"]},
        "weight_decay": {"values": HP_RANGES["weight_decay"]},
        "shape": {"values": HP_RANGES["shape"]},
        "num_epochs": {"values": HP_RANGES["num_epochs"]},
        "optimizer": {"values": HP_RANGES["optimizer"]},
    },
}

# Default dataset paths for training (RealWorld male -> female)
DEFAULT_LABELLED_DATASET_PATH = "RealWorld_male_processed"
DEFAULT_UNLABELLED_DATASET_PATH = "RealWorld_female_processed"

# Training defaults
DEFAULT_FREQ = 50
DEFAULT_SEC = 3
DEFAULT_MAX_UNLABELLED_WINDOWS = 40_000_000
DEFAULT_LEAVE_ONE_SUBJECT_OUT = False
DEFAULT_TEST_SUBJECT_NUMBER = 0
DEFAULT_EVAL_ON_UNLABELED = True

# Activity mapping (synchronized with other scripts)
ACTIVITY_MAPPING: Dict[str, str] = {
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
    "Running": "running",
    "jog": "running",
    "walking": "walking",
    "Walking": "walking",
    "walk": "walking",
    "wlk": "walking",
}


# ============================================================================
# 1) Utility helpers
# ============================================================================

def ensure_directory(path: Path) -> None:
    """
    Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.
    """
    path.mkdir(parents=True, exist_ok=True)


def sanitize_for_path_component(name: str) -> str:
    """
    Sanitize a string for safe use in filenames.

    Keeps alphanumeric characters, '-', '_', and '.'; everything else becomes '_'.

    Args:
        name: Original string.

    Returns:
        Sanitized string.
    """
    return "".join(
        c if (c.isalnum() or c in "-_.") else "_"
        for c in str(name)
    )


def format_value_for_filename(value: Any) -> str:
    """
    Format a value (especially a float) into a filename-safe, non-scientific string.

    Examples:
        0.01   -> "0p01"
        0.0001 -> "0p0001"
        512    -> "512"
        "adam" -> "adam"

    Args:
        value: Value to format.

    Returns:
        String suitable for embedding in filenames.
    """
    if isinstance(value, float):
        s = f"{value:.8f}".rstrip("0").rstrip(".")
        if s == "":
            s = "0"
    else:
        s = str(value)
    s = s.replace(".", "p")
    return sanitize_for_path_component(s)


# ============================================================================
# 2) Read base experiment JSON (polynomial template)
# ============================================================================

def read_base_experiment_config(path: Path = BASE_CONFIG_PATH) -> Dict[str, Any]:
    """
    Read the main (polynomial) HP tuning experiment JSON file.

    This file must contain an 'experiment_configs' list that defines:
        - Teacher_Train
        - Pre-train
        - self_har on source
        - self_har on source+target (used as template for iterative schedule)

    Args:
        path: Path to the base JSON config.

    Returns:
        Parsed JSON content as a dictionary.
    """
    if not path.exists():
        raise FileNotFoundError(f"Base config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if "experiment_configs" not in cfg:
        raise ValueError(
            f"Base config at {path} must contain 'experiment_configs' key."
        )

    return cfg


# ============================================================================
# 3) Sigmoid & Exponential schedule builder
# ============================================================================

def build_exponential_schedule(
    shape: float,
    num_classes: int = NUM_CLASSES_DEFAULT,
    num_steps: int = NUM_STEPS_DEFAULT,
) -> np.ndarray:
    """
    Create an exponential schedule for data_percentage ∈ [0, 1/num_classes].

    Formula (stable, normalized):

        t = linspace(0, 1, num_steps)
        s = expm1(shape * t) / expm1(shape)     if |shape| > eps
            t                                               otherwise
        schedule = (1 / num_classes) * s

    Interpretation:
        - shape > 0  : slow start, fast end (more steps packed early near 0)
        - shape < 0  : fast start, slow end
        - shape ≈ 0  : linear

    Args:
        shape: Controls the curvature of the exponential mapping.
        num_classes: Used to scale the max to 1/num_classes.
        num_steps: Number of steps (stages) in the schedule.

    Returns:
        Numpy array of shape (num_steps,) with schedule values.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be > 0, got {num_classes}")
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}")

    t = np.linspace(0.0, 1.0, num_steps)

    eps = 1e-12
    if abs(shape) <= eps:
        s = t  # linear fallback
    else:
        denom = np.expm1(shape)
        if denom == 0.0 or not np.isfinite(denom):
            # Extremely small/large shape -> fallback to linear rather than crashing
            s = t
        else:
            s = np.expm1(shape * t) / denom

    schedule = (1.0 / float(num_classes)) * s
    return schedule

def build_sigmoid_schedule(
    shape: float,
    num_classes: int = NUM_CLASSES_DEFAULT,
    num_steps: int = NUM_STEPS_DEFAULT,

) -> np.ndarray:
    """
    Create a sigmoid-based schedule for data_percentage ∈ [0, 1/num_classes].

    Formula:

        x = linspace(-shape/2, shape/2, num_steps)
        s = 1 / (1 + exp(-x))
        s = s - s[0]
        s = s / s[-1]
        schedule = (1 / num_classes) * s

    Args:
        shape: Controls how "sharp" the sigmoid is.
        num_classes: Used to scale the max to 1/num_classes.
        num_steps: Number of steps (stages) in the schedule.

    Returns:
        Numpy array of shape (num_steps,) with schedule values.
    """
    x = np.linspace(-shape / 2.0, shape / 2.0, num_steps)
    s = 1.0 / (1.0 + np.exp(-x))
    s = s - s[0]
    s = s / s[-1]
    schedule = (1.0 / float(num_classes)) * s
    return schedule


# ============================================================================
# 4) Hyperparameters structure and default HP creation
# ============================================================================

@dataclass
class Hyperparameters:
    """
    Container for one hyperparameter combination.

    Typical fields match HP_RANGES.
    """
    learning_rate: float
    disc_lr: float
    batch_size: int
    weight_decay: float
    shape: int
    num_epochs: int
    optimizer: str

    def as_dict(self) -> Dict[str, Any]:
        """Return hyperparameters as a plain dictionary."""
        return asdict(self)


def create_default_hyperparameters() -> Hyperparameters:
    """
    Create the "first" HP combination from HP_RANGES.

    We simply take the 0-th element of each list.
    This is the HP setting we currently use for one trial.
    """
    hp = Hyperparameters(
        learning_rate=float(HP_RANGES["learning_rate"][0]),
        disc_lr=float(HP_RANGES["disc_lr"][0]),
        batch_size=int(HP_RANGES["batch_size"][0]),
        weight_decay=float(HP_RANGES["weight_decay"][0]),
        shape=int(HP_RANGES["shape"][0]),
        num_epochs=int(HP_RANGES["num_epochs"][0]),
        optimizer=str(HP_RANGES["optimizer"][0]),
    )
    return hp


# ============================================================================
# 5) Build config for ONE selection method (base config + HPs + sigmoid schedule)
# ============================================================================

def build_config_for_selection_method(
    base_cfg: Dict[str, Any],
    hp: Hyperparameters,
    selection_method: str,
    num_classes: int = NUM_CLASSES_DEFAULT,
    num_steps: int = NUM_STEPS_DEFAULT,
) -> Dict[str, Any]:
    """
    Take the base config and build a new config for one selection method
    using a sigmoid schedule for data_percentage.

    Logic:
      - Keep Teacher_Train and self_har on source as single experiments.
      - For self_har on source+target:
          use it as a template and create 'num_steps' stages with:
            percentage = True
            data_percentage from sigmoid schedule [0, 1/num_classes]
            selection flags set based on selection_method
            HPs (lr, batch_size, etc.) applied to every stage.

    Args:
        base_cfg: Base JSON configuration (with 'experiment_configs').
        hp: Hyperparameters to inject into all experiments.
        selection_method: One of SELECTION_METHODS.
        num_classes: Used for scaling the sigmoid schedule.
        num_steps: Number of iterative self_har stages.

    Returns:
        New config dictionary ready to be written as JSON.
    """
    cfg = dict(base_cfg)  # shallow copy top-level
    experiments = cfg.get("experiment_configs", [])
    if not experiments:
        raise ValueError("Base config must contain non-empty 'experiment_configs'.")

    hp_dict = hp.as_dict()

    # --- small helpers -------------------------------------------------------

    def _sanitize(exp: Dict[str, Any]) -> None:
        """Normalize flags and handle 'none' placeholders."""
        for flag in [
            "probability_evaluation",
            "consistency_evaluation",
            "testing_consistency_evaluation",
            "consistency_over_time_evaluation",
        ]:
            if isinstance(exp.get(flag), str):
                exp[flag] = False

        if isinstance(exp.get("data_percentage"), str):
            exp["data_percentage"] = 0.0

    def _set_eval(exp: Dict[str, Any]) -> None:
        """Set which evaluation flag is active for this selection_method."""
        exp["probability_evaluation"] = False
        exp["consistency_evaluation"] = False
        exp["testing_consistency_evaluation"] = False
        exp["consistency_over_time_evaluation"] = False

        if selection_method == "probability":
            exp["probability_evaluation"] = True
        elif selection_method == "consistency":
            exp["consistency_evaluation"] = True
        elif selection_method == "testing consistency":
            exp["testing_consistency_evaluation"] = True
        else:
            raise ValueError(f"Unknown selection_method: {selection_method}")

        exp["selection_method"] = selection_method

    def _apply_hps(exp: Dict[str, Any]) -> None:
        """Inject hyperparameters into a single experiment dict."""
        exp["optimizer"] = hp_dict["optimizer"]
        exp["initial_learning_rate"] = hp_dict["learning_rate"]
        exp["batch_size"] = hp_dict["batch_size"]
        exp["epochs"] = hp_dict["num_epochs"]
        exp["weight_decay"] = hp_dict["weight_decay"]
        exp["disc_lr"] = hp_dict["disc_lr"]

    # --- split template vs others -------------------------------------------

    base_selfhar_source_target: Optional[Dict[str, Any]] = None
    new_experiments: List[Dict[str, Any]] = []

    for exp in experiments:
        exp = dict(exp)  # shallow copy each experiment
        exp_type = exp.get("type")
        data_type = exp.get("data_type")

        # Template for iterative self_har on source+target
        if exp_type == "self_har" and data_type == "source and target":
            if base_selfhar_source_target is None:
                base_selfhar_source_target = dict(exp)
            # do not keep the original template in the list
            continue

        _sanitize(exp)
        _apply_hps(exp)

        if exp_type == "self_har":
            # self_har on source: set selection flags
            _set_eval(exp)

        new_experiments.append(exp)

    if base_selfhar_source_target is None:
        raise ValueError(
            "Base config must contain a 'self_har' experiment with "
            "data_type='source and target' to use as iterative template."
        )

    # --- create iterative stages with sigmoid schedule -----------------------

    schedule = build_sigmoid_schedule(
    # schedule = build_exponential_schedule(
        shape=hp_dict["shape"],
        num_classes=num_classes,
        num_steps=num_steps,
    )

    for p in schedule:
        stage = dict(base_selfhar_source_target)
        _sanitize(stage)
        _apply_hps(stage)
        _set_eval(stage)

        stage["percentage"] = True
        stage["data_percentage"] = float(np.round(p, 6))

        new_experiments.append(stage)

    cfg["experiment_configs"] = new_experiments
    return cfg


# ============================================================================
# 6) Build & save JSONs for ALL selection methods (one HP trial)
# ============================================================================

def build_and_save_configs_for_hyperparameters(
    base_cfg: Dict[str, Any],
    hp: Hyperparameters,
    output_dir: Path = HP_OUTPUT_DIR,
    selection_methods: List[str] = SELECTION_METHODS,
    trial_index: int = 1,
) -> Dict[str, Path]:
    """
    For a given HP combination, build and save one JSON file per selection method.

    Files are saved under:
        /home/mkfari/har/sample_configs/hp tuning/

    Naming pattern:
        <selection_method_safe>_<trial_index>.json

    Examples:
        "testing consistency", trial_index=1 -> "testing_consistency_1.json"
        "consistency",        trial_index=2 -> "consistency_2.json"
    """
    ensure_directory(output_dir)

    method_to_path: Dict[str, Path] = {}

    for method in selection_methods:
        cfg_for_method = build_config_for_selection_method(
            base_cfg=base_cfg,
            hp=hp,
            selection_method=method,
        )

        method_safe = method.replace(" ", "_")
        filename = f"{method_safe}_{trial_index}.json"
        filepath = output_dir / filename

        with filepath.open("w", encoding="utf-8") as f:
            json.dump(cfg_for_method, f, indent=2, sort_keys=True)

        method_to_path[method] = filepath

    return method_to_path

# ============================================================================
# 7) Find the latest JSON config(s) per selection method
# ============================================================================
def find_latest_config_for_method(
    method: str,
    output_dir: Path = HP_OUTPUT_DIR,
) -> Path:
    """
    Find the *latest* JSON config for a given selection method, based on
    modification time, and return a **config stub** (no .json) that can be
    passed directly to `run_self_har.main(config=...)`.

    Example JSON files on disk:
        /home/mkfari/har/sample_configs/hp tuning/probability_1.json
        /home/mkfari/har/sample_configs/hp tuning/probability_2.json

    Return value for method="probability" (latest is _2):
        Path("hp tuning/probability_2")

    So:
        - It strips the '.json' suffix
        - It returns a relative path starting with 'hp tuning'.
    """
    method_safe = method.replace(" ", "_")
    pattern = f"{method_safe}_*.json"
    candidates = list(output_dir.glob(pattern))

    if not candidates:
        raise FileNotFoundError(
            f"No JSON configs found for method='{method}' in {output_dir} "
            f"(pattern: {pattern})"
        )

    # Sort by modification time and pick the newest JSON file
    candidates.sort(key=lambda p: p.stat().st_mtime)
    latest_file = candidates[-1]          # e.g. /home/.../hp tuning/probability_1.json
    stem = latest_file.stem               # "probability_1"

    # Return stub: "hp tuning/probability_1"
    return Path(output_dir.name) / stem


def find_latest_configs_for_all_methods(
    selection_methods: List[str] = SELECTION_METHODS,
    output_dir: Path = HP_OUTPUT_DIR,
) -> Dict[str, Path]:
    """
    For each selection method, find the latest JSON config.

    Args:
        selection_methods: List of selection method names.
        output_dir: Directory to search for JSON configs.

    Returns:
        Dictionary mapping selection_method -> JSON file path.
    """
    method_to_path: Dict[str, Path] = {}
    for method in selection_methods:
        path = find_latest_config_for_method(method, output_dir=output_dir)
        method_to_path[method] = path
    return method_to_path


# ============================================================================
# 8) Seed generation and F1 summary helpers
# ============================================================================

def generate_experiment_seeds(num_seeds: int = 3) -> List[int]:
    """
    Generate a list of seeds using self_har_utilities.generate_seed.

    Seeds are labelled as:
        "experiment_seed_0", "experiment_seed_1", ...
    """
    seeds = [
        self_har_utilities.generate_seed(f"experiment_seed_{i}")
        for i in range(num_seeds)
    ]
    return seeds


def find_unlabelled_summary_file(working_directory: Path) -> Optional[Path]:
    """
    Search for the unlabelled summary JSON file in `working_directory`.

    We look for files matching:
        *Self_HAR_results_summary_unlabelled*.json

    and return the most recently modified one (if any).
    """
    candidates = list(working_directory.rglob(UNLABELLED_SUMMARY_PATTERN))
    if not candidates:
        return None

    candidates.sort(key=lambda p: p.stat().st_mtime)
    return candidates[-1]


def extract_last_f1_weighted_from_summary(summary_path: Path) -> Optional[float]:
    """
    Given a path to a Self_HAR_results_summary_unlabelled.json file,
    return the *last* 'F1 Weighted' value found.

    Assumes the JSON is a list of entries like:
        {
            "type": "...",
            ...
            "eval_results": {
                "F1 Weighted": <float>,
                ...
            }
        }

    We iterate from the end and take the first entry that has 'F1 Weighted'.
    """
    with summary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return None

    for entry in reversed(data):
        eval_results = entry.get("eval_results", {})
        if "F1 Weighted" in eval_results:
            try:
                return float(eval_results["F1 Weighted"])
            except (TypeError, ValueError):
                continue

    return None


# ============================================================================
# 9) SelfHAR worker: single run (one method, one seed)
# ============================================================================

def _selfhar_worker(
    method: str,
    config_path: str,
    seed: int,
    working_directory: str,
    labelled_dataset_path: str,
    unlabelled_dataset_path: str,
    sec: int = DEFAULT_SEC,
    freq: int = DEFAULT_FREQ,
    max_unlabelled_windows: int = DEFAULT_MAX_UNLABELLED_WINDOWS,
    leave_one_subject_out_cross_validation: bool = DEFAULT_LEAVE_ONE_SUBJECT_OUT,
    test_subject_number: int = DEFAULT_TEST_SUBJECT_NUMBER,
    activity_mapping: Dict[str, str] = ACTIVITY_MAPPING,
    eval_on_unlabeled_dataset: bool = DEFAULT_EVAL_ON_UNLABELED,
) -> Dict[str, Any]:
    """
    Single SelfHAR run for one selection method + one seed.

    This function:
      - calls `run_self_har.main(...)` with the given config and dataset paths,
      - then looks for the unlabelled summary JSON file in the working directory,
      - extracts the last F1 Weighted from it,
      - and returns a small metadata dict including F1 Weighted.

    It is intended to be run in a separate process via ProcessPoolExecutor.
    """
    working_dir_path = Path(working_directory)
    ensure_directory(working_dir_path)

    window_size = sec * freq

    print(
        f"[WORKER] Starting SelfHAR | method={method}, seed={seed}, "
        f"config={config_path}, workdir={working_directory}"
    )

    # Run training
    run_self_har_main(
        config=config_path,
        labelled_dataset_path=labelled_dataset_path,
        unlabelled_dataset_path=unlabelled_dataset_path,
        window_size=window_size,
        max_unlabelled_windows=max_unlabelled_windows,
        leave_one_subject_out_cross_validation=leave_one_subject_out_cross_validation,
        test_subject_number=test_subject_number,
        activity_mapping=activity_mapping,
        eval_on_unlabeled_dataset=eval_on_unlabeled_dataset,
        seed=seed,
        )

    # After training, locate and parse the unlabelled summary
    summary_path = find_unlabelled_summary_file(working_dir_path)
    f1_weighted = None
    if summary_path is not None:
        f1_weighted = extract_last_f1_weighted_from_summary(summary_path)

    print(
        f"[WORKER] Finished SelfHAR | method={method}, seed={seed}, "
        f"config={config_path}, F1w={f1_weighted}"
    )

    return {
        "method": method,
        "config_path": config_path,
        "seed": seed,
        "working_directory": working_directory,
        "summary_path": str(summary_path) if summary_path is not None else None,
        "f1_weighted": f1_weighted,
    }

# ============================================================================
# 10) Orchestrator: run SelfHAR on latest configs (methods parallel per seed)
# ============================================================================

def run_selfhar_for_latest_jsons(
    max_workers_per_seed: int = 3,
    labelled_dataset_path: str = DEFAULT_LABELLED_DATASET_PATH,
    unlabelled_dataset_path: str = DEFAULT_UNLABELLED_DATASET_PATH,
) -> List[Dict[str, Any]]:
    """
    Run SelfHAR for the latest HP JSONs (one per selection method).

    Steps:
      1) Find the latest JSON stub for each selection method in HP_OUTPUT_DIR.
         (e.g. 'hp_tuning/probability_1', 'hp_tuning/consistency_1', ...)
      2) Infer the trial index N from the config stub name (the numeric suffix).
      3) For each SEED:
           - run ALL selection methods in parallel for that seed using
             ProcessPoolExecutor(max_workers_per_seed).
           - Working directories are:
                 SELFHAR_RUN_ROOT / f"{method_safe}_{N}" / f"seed_{seed}"
      4) Return the list of per-run metadata dicts (no F1 aggregation here).

    Returns:
        List of dicts, each containing keys like:
          - 'method'
          - 'config_path'
          - 'seed'
          - 'working_directory'
          - 'summary_path'
          - 'f1_weighted'
    """
    ensure_directory(SELFHAR_RUN_ROOT)

    # 1) Find latest configs for all methods
    print("\n[TRAIN] Finding latest configs for each selection method...")
    method_to_config = find_latest_configs_for_all_methods()
    for m, p in method_to_config.items():
        print(f"[TRAIN]  - {m}: {p}")

    # 2) Infer trial index from any config stub name (e.g. 'probability_1')
    trial_index: Optional[int] = None
    if method_to_config:
        # Take the first stub and parse its stem
        first_stub = next(iter(method_to_config.values()))
        stem = first_stub.stem  # e.g. "probability_1"
        parts = stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            trial_index = int(parts[1])
    if trial_index is None:
        print("[TRAIN] WARNING: Could not parse trial index from config names; defaulting to 1.")
        trial_index = 1

    print(f"[TRAIN] Using trial index: {trial_index}")

    # 3) Generate seeds
    seeds = generate_experiment_seeds(num_seeds=3)
    print(f"\n[TRAIN] Using seeds: {seeds}")

    all_run_results: List[Dict[str, Any]] = []

    # 4) For each seed, run ALL methods in parallel
    for seed in seeds:
        print(f"\n[TRAIN] === Seed: {seed} ===")

        jobs: List[Dict[str, Any]] = []
        for method, config_path in method_to_config.items():
            method_safe = method.replace(" ", "_")
            workdir = SELFHAR_RUN_ROOT / f"{method_safe}_{trial_index}"
            jobs.append(
                {
                    "method": method,
                    "config_path": str(config_path),
                    "seed": int(seed),
                    "working_directory": str(workdir),
                }
            )

        # Use "spawn" start method so CUDA is initialized cleanly in each worker
        ctx = get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=max_workers_per_seed,
            mp_context=ctx,
        ) as executor:
            future_to_job = {
                executor.submit(
                    _selfhar_worker,
                    job["method"],
                    job["config_path"],
                    job["seed"],
                    job["working_directory"],
                    labelled_dataset_path,
                    unlabelled_dataset_path,
                ): job
                for job in jobs
            }

            for future in as_completed(future_to_job):
                job = future_to_job[future]
                try:
                    res = future.result()
                except Exception as e:
                    print(
                        f"[ERROR] SelfHAR run failed | "
                        f"method={job['method']}, seed={job['seed']}, "
                        f"config={job['config_path']}, error={e!r}"
                    )
                    res = {
                        "method": job["method"],
                        "config_path": job["config_path"],
                        "seed": job["seed"],
                        "working_directory": job["working_directory"],
                        "summary_path": None,
                        "f1_weighted": None,
                        "error": repr(e),
                    }
                all_run_results.append(res)

    # No aggregation here – just return raw run metadata
    return all_run_results

# ============================================================================
# 11) Aggregation: summarize F1 Weighted from latest hp_tuning trial
# ============================================================================

def find_latest_trial_index(
    base_run_dir: Path,
    selection_methods: List[str],
) -> int:
    """
    Inspect subfolders in `base_run_dir` and determine the latest trial index.

    We assume folders are named like:
        probability_1, consistency_1, testing_consistency_1, ...
        probability_2, consistency_2, testing_consistency_2, ...
    and we pick the **maximum** numeric suffix as the latest trial.

    Args:
        base_run_dir: Root directory containing method_N subfolders.
        selection_methods: List of selection method names.

    Returns:
        Integer trial index (e.g. 1, 2, 3, ...).

    Raises:
        RuntimeError if no matching folders are found.
    """
    max_index: Optional[int] = None

    for method in selection_methods:
        method_safe = method.replace(" ", "_")
        pattern = f"{method_safe}_*"
        for subdir in base_run_dir.glob(pattern):
            if not subdir.is_dir():
                continue
            suffix = subdir.name.rsplit("_", 1)[-1]
            if suffix.isdigit():
                idx = int(suffix)
                if max_index is None or idx > max_index:
                    max_index = idx

    if max_index is None:
        raise RuntimeError(
            f"No trial index found in {base_run_dir}. "
            f"Expected folders like 'probability_1', 'consistency_2', ..."
        )

    return max_index


def _dataset_display_name(dataset_path: str) -> str:
    """
    Convert a dataset file path into the name used in the run directory.

    Example:
        '/home/.../RealWorld_male_processed.pkl'
        -> 'RealWorld_male'
    """
    stem = Path(dataset_path).stem  # e.g. 'RealWorld_male_processed'
    if stem.endswith("_processed"):
        stem = stem[: -len("_processed")]
    return stem


def summarize_latest_unlabelled_results(
    selection_methods: List[str] = SELECTION_METHODS,
) -> Dict[str, Any]:
    """
    For the latest hp_tuning trial, collect F1 Weighted values from all
    *unlabelled* summary JSON files across all selection methods.

    Directory pattern (per method):
        SELFHAR_RUN_ROOT /
            f"{method_safe}_{trial_index}" /
            f"source {src_name} target {tgt_name}" /
            *Self_HAR_results_summary_unlabelled*.json

    where:
        - method_safe  = method.replace(" ", "_")
        - src_name     = _dataset_display_name(DEFAULT_LABELLED_DATASET_PATH)
        - tgt_name     = _dataset_display_name(DEFAULT_UNLABELLED_DATASET_PATH)

    Over *all* such JSON files from *all* methods, we compute:
        - mean F1 Weighted
        - std F1 Weighted
        - min F1 Weighted
        - max F1 Weighted

    Args:
        selection_methods: List of selection method names.

    Returns:
        Dictionary with keys:
            - 'trial_index': latest trial index (int)
            - 'per_method_f1': {method: [values]}
            - 'all_f1': [values across all methods]
            - 'mean_f1': float or None
            - 'std_f1': float or None
            - 'min_f1': float or None
            - 'max_f1': float or None
    """
    # 1) Determine latest trial index from the hp_tuning run root
    trial_index = find_latest_trial_index(SELFHAR_RUN_ROOT, selection_methods)
    print(f"[ANALYSIS] Latest trial index detected: {trial_index}")

    # 2) Build dataset-specific directory name
    src_name = _dataset_display_name(DEFAULT_LABELLED_DATASET_PATH)
    tgt_name = _dataset_display_name(DEFAULT_UNLABELLED_DATASET_PATH)
    dataset_dirname = f"source {src_name} target {tgt_name}"

    per_method_f1: Dict[str, List[float]] = {m: [] for m in selection_methods}
    all_f1: List[float] = []

    # 3) Collect F1 Weighted from all methods
    for method in selection_methods:
        method_safe = method.replace(" ", "_")
        method_trial_dir = SELFHAR_RUN_ROOT / f"{method_safe}_{trial_index}"

        if not method_trial_dir.exists():
            print(f"[ANALYSIS] WARNING: trial dir does not exist: {method_trial_dir}")
            continue

        # Expected dataset-specific subdirectory
        dataset_dir = method_trial_dir / dataset_dirname

        search_dirs: List[Path] = []
        if dataset_dir.exists() and dataset_dir.is_dir():
            # Happy path: exact directory exists
            search_dirs.append(dataset_dir)
        else:
            # Fallback: find any dir whose name matches dataset_dirname under method_trial_dir
            fallback_dirs = [
                d
                for d in method_trial_dir.rglob(dataset_dirname)
                if d.is_dir()
            ]
            if fallback_dirs:
                search_dirs.extend(fallback_dirs)
            else:
                # As a last resort, search directly under method_trial_dir
                search_dirs.append(method_trial_dir)
                print(
                    f"[ANALYSIS] WARNING: dataset dir '{dataset_dirname}' not found "
                    f"under {method_trial_dir}, searching in {method_trial_dir}."
                )

        print(f"[ANALYSIS] Scanning unlabelled summaries for method={method}...")
        summary_files: List[Path] = []
        for d in search_dirs:
            summary_files.extend(d.rglob(UNLABELLED_SUMMARY_PATTERN))

        if not summary_files:
            print(f"[ANALYSIS]   No unlabelled summary JSON files found for method={method}.")
            continue

        summary_files.sort()
        for path in summary_files:
            f1 = extract_last_f1_weighted_from_summary(path)
            if f1 is not None:
                per_method_f1[method].append(f1)
                all_f1.append(f1)
                print(f"[ANALYSIS]   {method}: {path} -> last F1 Weighted = {f1:.6f}")
            else:
                print(f"[ANALYSIS]   {method}: {path} -> F1 Weighted NOT FOUND")

    # 4) Aggregate statistics over all F1 values
    if all_f1:
        arr = np.array(all_f1, dtype=float)
        mean_f1 = float(arr.mean())
        std_f1 = float(arr.std())
        min_f1 = float(arr.min())
        max_f1 = float(arr.max())
    else:
        mean_f1 = std_f1 = min_f1 = max_f1 = None

    print("\n[ANALYSIS] ================= F1 Weighted summary =================")
    print(f"[ANALYSIS] Trial index: {trial_index}")
    for method in selection_methods:
        vals = per_method_f1[method]
        if vals:
            arr_m = np.array(vals, dtype=float)
            print(
                f"[ANALYSIS]  - {method}: {len(vals)} runs, "
                f"mean={arr_m.mean():.6f}, std={arr_m.std():.6f}, "
                f"min={arr_m.min():.6f}, max={arr_m.max():.6f}"
            )
        else:
            print(f"[ANALYSIS]  - {method}: NO F1 Weighted values.")

    if mean_f1 is not None:
        print(
            f"\n[ANALYSIS] Overall across all methods: "
            f"{len(all_f1)} runs, mean={mean_f1:.6f}, std={std_f1:.6f}, "
            f"min={min_f1:.6f}, max={max_f1:.6f}"
        )
    else:
        print("\n[ANALYSIS] Overall: NO F1 Weighted values found.")
    print("[ANALYSIS] ======================================================\n")

    return {
        "trial_index": trial_index,
        "per_method_f1": per_method_f1,
        "all_f1": all_f1,
        "mean_f1": mean_f1,
        "std_f1": std_f1,
        "min_f1": min_f1,
        "max_f1": max_f1,
    }

# ============================================================================
# 12) Helpers for Bayesian HP tuning with wandb
# ============================================================================

def cleanup_hp_tuning_directories() -> None:
    """
    Step 0.
    Remove previous hp-tuning configs and run directories.

    Call this ONCE at the beginning of a new Bayesian optimization session,
    so that trial indices restart from 1 and old runs don't interfere.
    """
    for path in [HP_OUTPUT_DIR, SELFHAR_RUN_ROOT]:
        if path.exists():
            print(f"[CLEANUP] Removing directory tree: {path}")
            shutil.rmtree(path, ignore_errors=True)

def get_next_trial_index_from_configs(output_dir: Path = HP_OUTPUT_DIR) -> int:
    """
    Determine the next trial index based on JSON config files in `output_dir`.

    Files are expected to be named like:
        probability_1.json, consistency_1.json, testing_consistency_1.json,
        probability_2.json, ...

    If no configs exist yet, returns 1.
    """
    if not output_dir.exists():
        return 1

    max_index = 0
    for json_path in output_dir.glob("*.json"):
        stem = json_path.stem  # e.g. "probability_3"
        parts = stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            idx = int(parts[1])
            if idx > max_index:
                max_index = idx

    return max_index + 1 if max_index > 0 else 1

def run_single_hp_trial(
    hp: Hyperparameters,
    trial_index: Optional[int] = None,
    max_workers_per_seed: int = 3,
    labelled_dataset_path: str = DEFAULT_LABELLED_DATASET_PATH,
    unlabelled_dataset_path: str = DEFAULT_UNLABELLED_DATASET_PATH,
) -> Dict[str, Any]:
    """
    Convenience wrapper for one HP trial.

    It does:
      1) Build & save JSON configs for all selection methods for these HPs
         (with an auto-incremented trial index if `trial_index` is None).
      2) Run SelfHAR for the latest JSONs (3 seeds × 3 methods) using
         `run_selfhar_for_latest_jsons`.
      3) Summarize F1 Weighted for the *latest* hp_tuning trial using
         `summarize_latest_unlabelled_results`.

    This is the evaluation function you can plug into a wandb Bayesian sweep.

    Args:
        hp: Hyperparameters to evaluate.
        trial_index: Optional explicit index. If None, next index is inferred
            from the JSON filenames in HP_OUTPUT_DIR.
        max_workers_per_seed: Passed to `run_selfhar_for_latest_jsons`.
        labelled_dataset_path: Source dataset name (processed).
        unlabelled_dataset_path: Target dataset name (processed).

    Returns:
        The dictionary returned by `summarize_latest_unlabelled_results`, e.g.:
            {
                "trial_index": int,
                "per_method_f1": {...},
                "all_f1": [...],
                "mean_f1": float or None,
                "std_f1": float or None,
                "min_f1": float or None,
                "max_f1": float or None,
            }
    """
    print("[TRIAL] Starting single HP trial...")
    print(f"[TRIAL]  hp = {hp.as_dict()}")

    base_cfg = read_base_experiment_config()

    if trial_index is None:
        trial_index = get_next_trial_index_from_configs()
    print(f"[TRIAL]  Using trial_index = {trial_index}")

    # (Step 2) Save JSON configs for all selection methods
    paths = build_and_save_configs_for_hyperparameters(
        base_cfg=base_cfg,
        hp=hp,
        output_dir=HP_OUTPUT_DIR,
        selection_methods=SELECTION_METHODS,
        trial_index=trial_index,
    )

    print("[TRIAL]  Written JSON files:")
    for method, path in paths.items():
        print(f"[TRIAL]   - {method}: {path}")

    # (Step 3) Run training for these configs
    print("\n[TRIAL]  Running SelfHAR for latest hp_tuning JSONs...")
    _ = run_selfhar_for_latest_jsons(
        max_workers_per_seed=max_workers_per_seed,
        labelled_dataset_path=labelled_dataset_path,
        unlabelled_dataset_path=unlabelled_dataset_path,
    )

    # Summarize unlabelled-set F1 Weighted for the latest trial
    summary_stats = summarize_latest_unlabelled_results(
        selection_methods=SELECTION_METHODS,
    )

    f1_mean = summary_stats["mean_f1"]
    if f1_mean is not None:
        print(
            f"[TRIAL]  Trial {summary_stats['trial_index']} finished: "
            f"F1 Weighted mean = {f1_mean:.6f}"
        )
    else:
        print("[TRIAL]  WARNING: No F1 Weighted values found for this trial.")

    return summary_stats

def wandb_train_one_trial() -> Optional[float]:
    """
    Training function intended to be used as the wandb sweep "agent" function.

    Typical usage in a separate launcher script:

        import wandb
        import hp_tuning

        if __name__ == "__main__":
            # Step 0 (optional, once per sweep)
            hp_tuning.cleanup_hp_tuning_directories()

            sweep_id = wandb.sweep(hp_tuning.SWEEP_CONFIG,
                                   project=hp_tuning.WANDB_PROJECT_NAME)
            wandb.agent(sweep_id, function=hp_tuning.wandb_train_one_trial,
                        count=20)

    This function:
      - reads hyperparameters from wandb.config,
      - runs one full SelfHAR HP trial,
      - computes f1_mean using `summarize_latest_unlabelled_results`,
      - logs the metrics to wandb so that Bayesian optimization can propose
        the next hyperparameter set.

    Returns:
        The f1_mean for convenience (wandb itself uses the logged value).
    """
    if wandb is None:
        raise ImportError(
            "wandb is not installed in this environment, but "
            "`wandb_train_one_trial` was called."
        )

    with wandb.init(project=WANDB_PROJECT_NAME) as run:  # type: ignore
        cfg = wandb.config  # type: ignore

        # Map wandb.config -> Hyperparameters dataclass
        hp = Hyperparameters(
            learning_rate=float(cfg.learning_rate),
            disc_lr=float(cfg.disc_lr),
            batch_size=int(cfg.batch_size),
            weight_decay=float(cfg.weight_decay),
            shape=int(cfg.shape),
            num_epochs=int(cfg.num_epochs),
            optimizer=str(cfg.optimizer),
        )

        # Evaluate this HP setting (Steps 2 + 3)
        summary_stats = run_single_hp_trial(hp)
        f1_mean = summary_stats["mean_f1"]

        # Prepare payload for wandb
        log_payload: Dict[str, Any] = {
            WANDB_METRIC_NAME: f1_mean if f1_mean is not None else float("nan"),
            "f1_std": summary_stats["std_f1"],
            "f1_min": summary_stats["min_f1"],
            "f1_max": summary_stats["max_f1"],
        }

        # Also log per-method means (if available)
        for method, vals in summary_stats["per_method_f1"].items():
            if vals:
                arr = np.asarray(vals, dtype=float)
                key_prefix = method.replace(" ", "_")
                log_payload[f"{key_prefix}_f1_mean"] = float(arr.mean())
                log_payload[f"{key_prefix}_f1_std"] = float(arr.std())

        wandb.log(log_payload)  # type: ignore

    return f1_mean

# ============================================================================
# 12) Helpers to inspect ALL hp_tuning trials
# ============================================================================

def list_all_trial_indices(
    base_run_dir: Path = SELFHAR_RUN_ROOT,
    selection_methods: List[str] = SELECTION_METHODS,
) -> List[int]:
    """
    Inspect the hp_tuning run directory tree and return all trial indices
    that appear in subfolders like:

        <method_safe>_<trial_index>

    Example:
        probability_1, consistency_1, testing_consistency_1,
        probability_2, ...

    Args:
        base_run_dir: Root directory containing method_N subfolders.
        selection_methods: List of selection method names.

    Returns:
        Sorted list of integer trial indices.

    Raises:
        RuntimeError if no trial index can be found.
    """
    trial_indices: set[int] = set()

    for method in selection_methods:
        method_safe = method.replace(" ", "_")
        pattern = f"{method_safe}_*"
        for subdir in base_run_dir.glob(pattern):
            if not subdir.is_dir():
                continue
            suffix = subdir.name.rsplit("_", 1)[-1]
            if suffix.isdigit():
                trial_indices.add(int(suffix))

    if not trial_indices:
        raise RuntimeError(
            f"No hp_tuning trials found in {base_run_dir}. "
            f"Expected folders like 'probability_1', 'consistency_2', ..."
        )

    return sorted(trial_indices)

def summarize_unlabelled_results_for_trial_index(
    trial_index: int,
    selection_methods: List[str] = SELECTION_METHODS,
) -> Dict[str, Any]:
    """
    For a *specific* hp_tuning trial index, collect F1 Weighted values from all
    unlabelled summary JSON files across all selection methods.

    Directory pattern (per method):
        SELFHAR_RUN_ROOT /
            f"{method_safe}_{trial_index}" /
            f"source {src_name} target {tgt_name}" /
            *Self_HAR_results_summary_unlabelled*.json

    where:
        - method_safe  = method.replace(" ", "_")
        - src_name     = _dataset_display_name(DEFAULT_LABELLED_DATASET_PATH)
        - tgt_name     = _dataset_display_name(DEFAULT_UNLABELLED_DATASET_PATH)

    For each method and trial_index, we scan all matching unlabelled_summary
    files, extract the **last** F1 Weighted, and aggregate:

        - `per_method_f1[method]`  -> list of F1 values (one per run/seed)
        - `all_f1`                 -> concatenation over all methods
        - `mean_f1`, `std_f1`, `min_f1`, `max_f1` over `all_f1`

    Returns:
        {
            "trial_index": trial_index,
            "per_method_f1": Dict[str, List[float]],
            "all_f1": List[float],
            "mean_f1": float or None,
            "std_f1": float or None,
            "min_f1": float or None,
            "max_f1": float or None,
        }
    """
    print(f"\n[ANALYSIS] Summarizing unlabelled results for trial_index={trial_index}...")

    # 1) Dataset directory name as used in run folders
    src_name = _dataset_display_name(DEFAULT_LABELLED_DATASET_PATH)
    tgt_name = _dataset_display_name(DEFAULT_UNLABELLED_DATASET_PATH)
    dataset_dirname = f"source {src_name} target {tgt_name}"

    # 2) Per-method and global containers
    per_method_f1: Dict[str, List[float]] = {m: [] for m in selection_methods}
    all_f1: List[float] = []

    # 3) Iterate over selection methods
    for method in selection_methods:
        method_safe = method.replace(" ", "_")
        method_trial_dir = SELFHAR_RUN_ROOT / f"{method_safe}_{trial_index}"

        print(f"[ANALYSIS] Method={method}, trial_dir={method_trial_dir}")

        if not method_trial_dir.is_dir():
            print(
                f"[ANALYSIS]   WARNING: directory not found for method={method}, "
                f"trial_index={trial_index} -> {method_trial_dir}"
            )
            continue

        # Standard location for this dataset pair
        standard_dir = method_trial_dir / dataset_dirname

        search_dirs: List[Path] = []
        if standard_dir.is_dir():
            search_dirs.append(standard_dir)
        else:
            # Fallback: look for any nested directory matching dataset_dirname
            fallback_dirs = [
                d
                for d in method_trial_dir.rglob(dataset_dirname)
                if d.is_dir()
            ]
            if fallback_dirs:
                search_dirs.extend(fallback_dirs)
            else:
                # As a last resort, search directly under method_trial_dir
                search_dirs.append(method_trial_dir)
                print(
                    f"[ANALYSIS]   WARNING: dataset dir '{dataset_dirname}' not "
                    f"found under {method_trial_dir}, searching in {method_trial_dir}."
                )

        print(f"[ANALYSIS]   Scanning unlabelled summaries for method={method}...")
        summary_files: List[Path] = []
        for d in search_dirs:
            summary_files.extend(d.rglob(UNLABELLED_SUMMARY_PATTERN))

        if not summary_files:
            print(
                f"[ANALYSIS]   No unlabelled summary JSON files found for "
                f"method={method}, trial_index={trial_index}."
            )
            continue

        summary_files.sort()
        for path in summary_files:
            f1 = extract_last_f1_weighted_from_summary(path)
            if f1 is not None:
                per_method_f1[method].append(f1)
                all_f1.append(f1)
                print(
                    f"[ANALYSIS]   {method}: {path} -> "
                    f"last F1 Weighted = {f1:.6f}"
                )
            else:
                print(
                    f"[ANALYSIS]   {method}: {path} -> "
                    f"F1 Weighted NOT FOUND"
                )

    # 4) Aggregate statistics over all F1 values for this trial
    if all_f1:
        arr = np.array(all_f1, dtype=float)
        mean_f1 = float(arr.mean())
        std_f1 = float(arr.std())
        min_f1 = float(arr.min())
        max_f1 = float(arr.max())
    else:
        mean_f1 = std_f1 = min_f1 = max_f1 = None

    print("\n[ANALYSIS] ================= F1 Weighted summary =================")
    print(f"[ANALYSIS] Trial index: {trial_index}")
    for method in selection_methods:
        vals = per_method_f1[method]
        if vals:
            arr_m = np.array(vals, dtype=float)
            print(
                f"[ANALYSIS]  - {method}: {len(vals)} runs, "
                f"mean={arr_m.mean():.6f}, std={arr_m.std():.6f}, "
                f"min={arr_m.min():.6f}, max={arr_m.max():.6f}"
            )
        else:
            print(f"[ANALYSIS]  - {method}: NO F1 Weighted values.")

    if mean_f1 is not None:
        print(
            f"\n[ANALYSIS] Overall across all methods: "
            f"{len(all_f1)} runs, mean={mean_f1:.6f}, std={std_f1:.6f}, "
            f"min={min_f1:.6f}, max={max_f1:.6f}"
        )
    else:
        print("\n[ANALYSIS] Overall: NO F1 Weighted values found.")
    print("[ANALYSIS] ================================================\n")

    return {
        "trial_index": trial_index,
        "per_method_f1": per_method_f1,
        "all_f1": all_f1,
        "mean_f1": mean_f1,
        "std_f1": std_f1,
        "min_f1": min_f1,
        "max_f1": max_f1,
    }

def find_best_trial_index_by_mean_f1(
    selection_methods: List[str] = SELECTION_METHODS,
) -> Dict[str, Any]:
    """
    Scan all hp_tuning trials under SELFHAR_RUN_ROOT, compute the mean
    F1 Weighted (over all runs and all selection methods) for each trial,
    and return information about the trial with the highest mean F1 Weighted.

    Returns:
        {
            "best_trial_index": int,
            "best_mean_f1": float,
            "trial_summaries": Dict[int, Dict[str, Any]],
        }

    where each `trial_summaries[idx]` is the output of
    `summarize_unlabelled_results_for_trial_index(idx, ...)`.
    """
    trial_indices = list_all_trial_indices(
        base_run_dir=SELFHAR_RUN_ROOT,
        selection_methods=selection_methods,
    )

    print("\n[ANALYSIS] Searching for best trial index by mean F1 Weighted...")
    print(f"[ANALYSIS] Found trial indices: {trial_indices}")

    best_index: Optional[int] = None
    best_mean: Optional[float] = None
    trial_summaries: Dict[int, Dict[str, Any]] = {}

    for idx in trial_indices:
        print(f"\n[ANALYSIS] --- Evaluating trial_index={idx} ---")
        summary_stats = summarize_unlabelled_results_for_trial_index(
            trial_index=idx,
            selection_methods=selection_methods,
        )
        trial_summaries[idx] = summary_stats

        mean_f1 = summary_stats.get("mean_f1")
        if mean_f1 is None:
            continue

        if best_mean is None or mean_f1 > best_mean:
            best_mean = mean_f1
            best_index = idx

    if best_index is None or best_mean is None:
        raise RuntimeError(
            "Could not determine a best trial index: no valid F1 Weighted "
            "values were found in any trial."
        )

    print(
        f"\n[ANALYSIS] Best trial index overall: {best_index} "
        f"with mean F1 Weighted = {best_mean:.6f}"
    )

    return {
        "best_trial_index": best_index,
        "best_mean_f1": best_mean,
        "trial_summaries": trial_summaries,
    }

def save_best_hp_configs_for_all_methods(
    selection_methods: List[str] = SELECTION_METHODS,
    hp_output_dir: Path = HP_OUTPUT_DIR,
    destination_dir: Path = Path("/home/mkfari/har/sample_configs"),
) -> Dict[str, Path]:
    """
    After all hp_tuning runs are finished, pick the trial index that has the
    highest mean F1 Weighted over all runs and all selection methods, and
    save the corresponding HP configs to `destination_dir`.

    For each selection method `method`, this function:
        - reads the config JSON:
              hp_output_dir / f"{method_safe}_{best_trial_index}.json"
        - writes it to:
              destination_dir / f"best_hp_{method_safe}.json"

    where:
        method_safe = method.replace(" ", "_")

    The output is exactly as requested, e.g.:
        /home/mkfari/har/sample_configs/best_hp_probability1.json
        /home/mkfari/har/sample_configs/best_hp_consistency1.json
        /home/mkfari/har/sample_configs/best_hp_testing_consistency1.json

    Returns:
        Dict mapping method name -> written Path.
    """
    ensure_directory(destination_dir)

    best_info = find_best_trial_index_by_mean_f1(
        selection_methods=selection_methods,
    )
    best_trial_index = int(best_info["best_trial_index"])
    best_mean_f1 = float(best_info["best_mean_f1"])

    print(
        f"[BEST-HP] Using trial_index={best_trial_index} "
        f"with mean F1 Weighted={best_mean_f1:.6f} "
        f"to define best HP configs."
    )

    method_to_best_path: Dict[str, Path] = {}

    for method in selection_methods:
        method_safe = method.replace(" ", "_")
        source_cfg = hp_output_dir / f"{method_safe}_{best_trial_index}.json"
        if not source_cfg.is_file():
            raise FileNotFoundError(
                f"Expected HP config not found for method='{method}' "
                f"and trial_index={best_trial_index}: {source_cfg}"
            )

        dest_cfg = destination_dir / f"best_hp_{method_safe}.json"

        with source_cfg.open("r", encoding="utf-8") as f_src:
            cfg_content = json.load(f_src)

        with dest_cfg.open("w", encoding="utf-8") as f_dest:
            json.dump(cfg_content, f_dest, indent=2, sort_keys=True)

        print(f"[BEST-HP]   {method}: {source_cfg} -> {dest_cfg}")
        method_to_best_path[method] = dest_cfg

    return method_to_best_path

# ============================================================================
# Main pipeline: create HP JSONs, then run SelfHAR and report F1
# ============================================================================

def main() -> None:
    """
    Pipeline:

      1) Read base config and create one HP trial (default HP_RANGES first element).
      2) Build & save JSON configs for each selection method under hp tuning.
      3) Find the latest JSONs and run SelfHAR:
           - 3 seeds per method, in parallel per method.
      4) Report mean last F1 Weighted over all 3 methods × 3 seeds.

    This is a self-contained evaluation of a single HP combination,
    ready to be plugged into a future wandb Bayesian optimization loop.
    """
    print("[INFO] Loading base experiment config...")
    base_cfg = read_base_experiment_config()

    print("[INFO] Creating default hyperparameters from HP_RANGES...")
    hp = create_default_hyperparameters()
    print(f"[INFO] Hyperparameters: {hp.as_dict()}")

    print("[INFO] Building and saving configs for each selection method...")
    paths = build_and_save_configs_for_hyperparameters(base_cfg, hp, trial_index=1)

    print("\n[INFO] Written JSON files:")
    for method, path in paths.items():
        print(f"  - {method}: {path}")

    # === Training step on the *latest* JSONs ===
    print("\n[PIPELINE] Running SelfHAR for latest hp_tuning JSONs...")
    run_results = run_selfhar_for_latest_jsons(max_workers_per_seed=3)

    # === Post-processing: analyse unlabelled summaries on disk ===
    summary_stats = summarize_latest_unlabelled_results(
        selection_methods=SELECTION_METHODS,
    )

    # Store stats into variables for later use (e.g., wandb Bayesian optimization)
    f1_mean = summary_stats["mean_f1"]
    f1_std  = summary_stats["std_f1"]
    f1_min  = summary_stats["min_f1"]
    f1_max  = summary_stats["max_f1"]

    if f1_mean is not None:
        print(
            f"[PIPELINE] Latest trial {summary_stats['trial_index']}: "
            f"F1 Weighted mean = {f1_mean:.6f}, std = {f1_std:.6f}, "
            f"min = {f1_min:.6f}, max = {f1_max:.6f}"
        )
    else:
        print("[PIPELINE] No F1 Weighted values found in unlabelled summaries.")


# if __name__ == "__main__":
#     main()

import wandb
import hp_tuning  # your hp_tuning.py

if __name__ == "__main__":
    # Step 0: clean old configs / runs for a fresh sweep
    hp_tuning.cleanup_hp_tuning_directories()

    # Create sweep with Bayesian method using the config from hp_tuning.py
    sweep_id = wandb.sweep(
        hp_tuning.SWEEP_CONFIG,
        project=hp_tuning.WANDB_PROJECT_NAME,
    )

    # Run the agent: this will call wandb_train_one_trial() multiple times
    wandb.agent(
        sweep_id,
        function=hp_tuning.wandb_train_one_trial,
        count=15,  # number of HP trials you want
    )

    save_best_hp_configs_for_all_methods()
