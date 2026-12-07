# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

"""Run one selection method and backbone on an ordered pair of HAR datasets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SEED_INDICES = {"consistency": (4,), "probability": range(5), "mc_dropout": (4,), "supervised": range(5)}
ACTIVITY_MAPPING = {
    "sitting": "sitting", "Sitting and relaxing": "sitting", "sit": "sitting",
    "standing": "standing", "Standing still": "standing", "std": "standing",
    "stand": "standing", "lying": "lying", "Lying down": "lying",
    "running": "running", "jog": "running", "Jogging": "running",
    "Running": "running", "walking": "walking", "Walking": "walking",
    "walk": "walking", "wlk": "walking",
}


def main() -> None:
    """Resolve the experiment and delegate to the existing training runner."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--method", choices=SEED_INDICES, required=True)
    parser.add_argument("--backbone", choices=("backbone1", "backbone2"), required=True)
    parser.add_argument("--source", required=True, help="Processed dataset filename stem")
    parser.add_argument("--target", required=True, help="Processed dataset filename stem")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without training")
    args = parser.parse_args()
    datasets = (args.source, args.target)
    if any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name) for name in datasets):
        parser.error("dataset names must be filename stems without an extension")
    if args.source.casefold() == args.target.casefold():
        parser.error("source and target must be different datasets")

    supervised = args.method == "supervised"
    if supervised and args.backbone != "backbone1":
        parser.error("the bundled historical supervised recipe uses backbone1")
    if supervised:
        config_name = "supervised"
        config_path = Path("sample_configs/supervised.json")
    else:
        config_name = f"{args.method}_{args.backbone}"
        config_path = Path("iterative_self_training_config") / f"{config_name}.json"
    try:
        config = json.loads((ROOT / config_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"cannot load {config_path}: {error}")

    # The original launch scripts take the low 32 bits of the SHA-256 digest.
    seeds = [
        int(hashlib.sha256(f"experiment_seed_{index}".encode()).hexdigest()[-8:], 16)
        for index in SEED_INDICES[args.method]
    ]
    paths = [ROOT / "run" / "processed_datasets" / f"{name}.pkl" for name in datasets]
    settings = {
        "window_size": 150,
        "max_unlabelled_windows": 40_000_000,
        "leave_one_subject_out_cross_validation": supervised,
        "eval_on_unlabeled_dataset": True,
    }
    if args.dry_run:
        print(json.dumps({
            "method": args.method,
            "backbone": args.backbone,
            "config": config_path.as_posix(),
            "source": str(paths[0]),
            "target": str(paths[1]),
            "seeds": seeds,
            **settings,
            **config,
        }, indent=2))
        return

    for path in paths:
        if not path.is_file():
            parser.error(f"processed dataset not found: {path}")

    os.chdir(ROOT)
    import run_self_har
    import self_har_models

    # "mc_dropout" is the public name. The JSON retains the legacy
    # "testing consistency" selector consumed by the original runner.
    builder = {
        "backbone1": self_har_models.create_1d_conv_core_model,
        "backbone2": self_har_models.create_1d_conv_core_model_bb2,
    }[args.backbone]
    legacy_args = [sys.argv[0], "--config", str(ROOT / config_path)]
    mc_settings = {}
    if args.method == "mc_dropout":
        stage = config["experiment_configs"][0]
        mc_settings = {
            "mc_dropout_rate": stage["mc_dropout_rate"],
            "mc_num_passes": stage["mc_num_passes"],
        }
    # The runner and checkpoint loader both use this existing model factory.
    # Limit the override to this invocation so the copied modules stay intact.
    with patch.object(sys, "argv", legacy_args), patch.object(
        self_har_models, "create_1d_conv_core_model", builder
    ):
        for seed in seeds:
            run_args = {
                "config": config_name,
                "labelled_dataset_path": args.source,
                "unlabelled_dataset_path": args.target,
                "working_directory": "run",
                "activity_mapping": ACTIVITY_MAPPING.copy(),
                "seed": seed,
                **settings,
                **mc_settings,
            }
            subjects = run_self_har.main(test_subject_number=0, **run_args)
            if supervised:
                for fold in range(1, len(subjects)):
                    run_self_har.main(test_subject_number=fold, **run_args)


if __name__ == "__main__":
    main()
