# Iterative Self-Training for Human Activity Recognition

PyTorch code for iterative self-training in closed-set, cross-dataset human activity recognition. The teacher pseudo-labels target windows. The selection method filters the windows used to train the student, which learns activity classification and augmentation recognition.

Paper by Moh'd Khier Al Kfari, Fernando Moya Rueda, and Stefan Lüdtke. [Paper DOI](https://doi.org/10.1145/3863959.3873432)

## Setup

Use Python 3.11. Install the dependencies with `python -m pip install -r requirements.txt`. The versions are based on the recorded local PyTorch environment. Choose a PyTorch 2.5.1 build appropriate for your hardware if your platform requires a separate installation command.

From the repository root, use the bundled preprocessing code and the dataset providers' download links:

```bash
python run_datasets.py --mode download_and_process --dataset Pamap2
python run_datasets.py --mode download_and_process --dataset "RealWorld HAR"
python run_datasets.py --mode download_and_process --dataset MHEALTH
```

Place the resulting trusted pickle files in `run/processed_datasets/`. Dataset names used by the launcher are filename stems such as `Pamap2_processed`, `RealWorld_processed`, and `mhealth_processed`.

## Run an experiment

```bash
python run_experiment.py --method mc_dropout --backbone backbone2 --source Pamap2_processed --target RealWorld_processed --dry-run
```

Choose `consistency`, `probability`, or `mc_dropout` and either `backbone1` or `backbone2`. Each combination maps to one JSON in `iterative_self_training_config/`. Remove `--dry-run` to train. Outputs go under `run/<method>_<backbone>/<dataset pair>/`.

| Backbone | Learning rate | Batch size | Epochs | MC Dropout inference passes |
|---|---:|---:|---:|---:|
| Backbone 1 | 0.001 | 32 | 40 | 40 |
| Backbone 2 | 0.0003 | 300 | 30 | 30 |

MC Dropout uses inference dropout 0.1. The configs retain the legacy selector `testing consistency` for compatibility with the copied implementation. Probability uses seed indices 0 through 4. Consistency and MC Dropout use seed index 4, reflecting the current original launch scripts. All three use a 150-sample window.

The launcher and configuration dispatch were checked locally. Full training results and parity with archived paper runs have yet to be verified in this checkout.

## Original launch scripts and supervised baseline

The original launch scripts use preset dataset pairs and seeds. Run them from the repository root. The six-config launcher above is the entry point for explicit backbone selection and the paper's MC Dropout settings.

| Original command | Configuration |
|---|---|
| `python try_prob.py` | `sample_configs/self_har_ssm_loop_probability.json` |
| `python try_cons.py` | `sample_configs/self_har_ssm_loop_consistency.json` |
| `python try_cons_testing.py` | `sample_configs/self_har_ssm_loop_testing_consistency.json` |
| `python try_supervised.py` | `sample_configs/supervised.json` |

The original supervised script runs leave-one-subject-out evaluation. Once its result summaries are available under `run/supervised/`, aggregate them with:

```bash
python analysis/supervised/report_supervised_loso_stats.py --root run/supervised --output-dir run/supervised_report
```

## License

See [LICENSE](LICENSE) for GPL-3.0 terms.
