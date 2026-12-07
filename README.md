# Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition

**Moh'd Khier Al Kfari, Fernando Moya Rueda, and Stefan Lüdtke** · ACM/SIGAPP SAC 2027 · [Paper DOI](https://doi.org/10.1145/3863959.3873432)

This PyTorch project studies closed-set cross-dataset adaptation for wearable human activity recognition. A teacher trained on labeled source data assigns pseudo-labels to the unlabeled target windows. In each round, the method ranks target windows within each predicted activity, combines the selected windows with the source data, and trains a new student. The student becomes the teacher for the next round.

![Workflow from source teacher training through target pseudo-label selection and student training](docs/images/iterative-self-training.png)

## Experimental setup

The paper uses accelerometer, gyroscope, and magnetometer signals. Signals are resampled to **50 Hz**, z-score normalized per channel, and segmented into **3-second windows** with **50% overlap**. The five shared activities are sitting, standing, lying, running, and walking.

| Dataset | Abbreviation | Sensor locations | Recording time for the five activities |
|---|---|---|---:|
| PAMAP2 | P2 | Dominant-side wrist and ankle | ~2.5 h |
| MHEALTH | MH | Right wrist and left ankle | ~1.0 h |
| RealWorld HAR | RW | Left forearm and shin | ~13.6 h |

Each dataset serves as both source and target, yielding six directed transfers. The paper uses all unlabeled target windows during adaptation and reserves target labels for evaluation, except in the supervised leave-one-subject-out (LOSO) reference.

The student has a shared 1D CNN encoder, one activity-classification head, and eight binary augmentation-recognition heads.

![Three convolutional blocks feeding an activity head and eight augmentation heads](docs/images/multitask-architecture.png)

| Setting | Backbone 1 | Backbone 2 |
|---|---|---|
| Encoder channels | 64 → 128 → 96 | 32 → 64 → 96 |
| Conv1D kernel sizes | 5, 5, 5 | 24, 16, 8 |
| Optimizer | Adam | Adam |
| Initial learning rate | 0.001 | 0.0003 |
| Batch size | 32 | 300 |
| Training epochs | 40 | 30 |
| MC Dropout inference passes | 40 | 30 |

The paper uses L1 and L2 regularization weights of 0.001 and 0.01, respectively. The learning rate halves after five epochs without improvement on source validation. MC Dropout applies dropout at **0.1** during inference.

### Target selection

- **Probability** ranks each target window by the posterior probability of its predicted activity.
- **Consistency** measures prediction agreement across training epochs.
- **MC Dropout** applies the same agreement score across stochastic forward passes. The number of passes matches the corresponding Consistency epoch count.

In the paper, the first student receives one pseudo-labeled target window per predicted class. Subsequent rounds admit the top **0.5% to 10%** in 0.5-point steps, then **11% to 20%** in one-point steps, independently within each predicted class.

## Setup and execution

Use Python 3.11 and install the dependencies with `python -m pip install -r requirements.txt`. The pinned versions come from the recorded local PyTorch environment. Choose a PyTorch 2.5.1 build appropriate for your hardware.

From the repository root, prepare the datasets with the bundled preprocessing code:

```bash
python run_datasets.py --mode download_and_process --dataset Pamap2
python run_datasets.py --mode download_and_process --dataset "RealWorld HAR"
python run_datasets.py --mode download_and_process --dataset MHEALTH
```

The launcher expects processed pickles in `run/processed_datasets/`. Use the filename stems `Pamap2_processed`, `RealWorld_processed`, and `mhealth_processed`.

```bash
python run_experiment.py --method mc_dropout --backbone backbone2 --source Pamap2_processed --target RealWorld_processed --dry-run
```

Choose `probability`, `consistency`, or `mc_dropout` and either `backbone1` or `backbone2`. Each combination maps to one JSON in `iterative_self_training_config/`. Remove `--dry-run` to train. Output goes under `run/<method>_<backbone>/<dataset pair>/`. The public name `mc_dropout` maps to the legacy selector `testing consistency`.

The same launcher runs the bundled historical Backbone 1 supervised LOSO recipe:

```bash
python run_experiment.py --method supervised --backbone backbone1 --source Pamap2_processed --target RealWorld_processed --dry-run
```

For this historical recipe, LOSO folds are taken from the labeled dataset supplied as `--source`. After running without `--dry-run`, aggregate the results with:

```bash
python analysis/supervised/report_supervised_loso_stats.py --root run/supervised --output-dir run/supervised_report
```

### Paper protocol and checkout defaults

The manuscript reports mean and standard deviation over **five seeds**. The current launcher inherits five seeds for Probability and the historical supervised recipe, and seed index 4 for Consistency and MC Dropout. The two copied MC Dropout configs also retain a **3%** entry where the published schedule calls for **4%**. The numbers below are reported paper results. End-to-end training and exact reproduction of those results have yet to be verified in this checkout.

## Reported results

Target weighted F1 (%) from Table 2, mean ± standard deviation over five seeds. The paper uses Consistency for P2 ↔ RW and MC Dropout for transfers involving MH. The method had the highest mean in **9 of 12** backbone–transfer settings compared with 12 UDA baselines.

| Transfer | Selector | Backbone 1 | Backbone 2 |
|---|---|---:|---:|
| MH → P2 | MC Dropout | 53.7 ± 28.1 | 21.3 ± 4.7 |
| MH → RW | MC Dropout | 30.2 ± 10.1 | 49.5 ± 13.8 |
| P2 → MH | MC Dropout | 47.3 ± 20.1 | 49.1 ± 9.1 |
| P2 → RW | Consistency | 78.1 ± 2.8 | 79.7 ± 3.2 |
| RW → MH | MC Dropout | 49.1 ± 26.0 | 77.1 ± 7.9 |
| RW → P2 | Consistency | 85.1 ± 1.4 | 83.6 ± 2.3 |

![Pseudo-label accuracy for newly admitted windows across the six transfers, using MC Dropout and Backbone 2](docs/images/pseudo-label-accuracy.png)

*Paper Figure 3. Accuracy is measured on the newly admitted pseudo-labels at each target admission fraction.*

## Supporting research code

The accompanying root-level scripts retain the original consistency and prediction helpers, result aggregation, model prototypes, tuning utilities, and older batch automation. The standard release uses `run_experiment.py` for the six paper configurations.

The experimental MLP and tuning scripts may need additional dependencies, such as TorchVision, TensorFlow, Optuna, or Weights & Biases, depending on the script. Some retain machine-specific defaults. The old `launch_max_gpu.py` is included as a reference to the original batch workflow. Its job list refers to the retired `try*.py` launchers.

## License

See [LICENSE](LICENSE) for GPL-3.0 terms.
