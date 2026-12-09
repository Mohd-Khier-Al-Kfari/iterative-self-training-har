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

The paper reports target weighted F1 (%) as mean ± standard deviation over five random seeds. It covers two backbones and six directed transfers between MHEALTH (MH), PAMAP2 (P2), and RealWorld HAR (RW). In this closed-set transductive unsupervised domain adaptation setting, the target windows are available during adaptation. Target labels are reserved for evaluation, except in the supervised leave-one-subject-out (LOSO) reference.

### Single-step vs. iterative self-training

From manuscript Table 1. **Bold** marks the highest iterative mean and † marks the second highest within each backbone and transfer. Single-step scores are excluded from these rankings.


#### Backbone 1

| Configuration | MH → P2 | MH → RW | P2 → MH | P2 → RW | RW → MH | RW → P2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step — Probability | 28.2 ± 6.1 | 17.3 ± 7.1 | 17.1 ± 5.5 | 62.1 ± 8.0 | 28.4 ± 6.8 | 78.4 ± 5.3 |
| Single-step — Consistency | 33.2 ± 2.2 | 15.9 ± 4.2 | 22.9 ± 6.0 | 67.5 ± 4.0 | 28.4 ± 7.1 | 78.7 ± 2.5 |
| Single-step — MC Dropout | 22.5 ± 7.0 | 13.9 ± 4.2 | 15.8 ± 4.9 | 58.7 ± 4.3 | 29.3 ± 1.4 | 75.7 ± 1.3 |
| Iterative — Probability | 48.0 ± 16.4 † | 32.4 ± 14.4 † | **61.3 ± 15.7** | 62.2 ± 1.7 | 40.2 ± 7.7 | 85.0 ± 2.5 † |
| Iterative — Consistency | 36.3 ± 25.6 | **35.6 ± 5.5** | 34.2 ± 16.4 | **78.1 ± 2.8** | 42.6 ± 1.5 † | **85.1 ± 1.4** |
| Iterative — MC Dropout | **53.7 ± 28.1** | 30.2 ± 10.1 | 47.3 ± 20.1 † | 68.9 ± 5.5 † | **49.1 ± 26.0** | 83.3 ± 1.2 |

#### Backbone 2

| Configuration | MH → P2 | MH → RW | P2 → MH | P2 → RW | RW → MH | RW → P2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-step — Probability | 10.6 ± 5.9 | 13.1 ± 5.2 | 15.0 ± 6.9 | 54.1 ± 5.8 | 33.2 ± 7.0 | 55.9 ± 10.1 |
| Single-step — Consistency | 18.8 ± 6.5 | 23.5 ± 5.5 | 13.7 ± 6.9 | 57.9 ± 4.4 | 32.8 ± 5.4 | 55.7 ± 4.9 |
| Single-step — MC Dropout | 14.8 ± 4.2 | 20.3 ± 1.0 | 21.0 ± 7.9 | 58.4 ± 6.1 | 26.0 ± 14.1 | 51.0 ± 8.3 |
| Iterative — Probability | **32.5 ± 14.0** | 32.9 ± 11.2 † | 42.0 ± 12.0 † | 58.0 ± 10.7 | 50.0 ± 14.0 | 70.6 ± 8.0 |
| Iterative — Consistency | 18.7 ± 9.5 | 29.8 ± 5.8 | 38.9 ± 22.0 | **79.7 ± 3.2** | 77.0 ± 4.7 † | **83.6 ± 2.3** |
| Iterative — MC Dropout | 21.3 ± 4.7 † | **49.5 ± 13.8** | **49.1 ± 9.1** | 75.6 ± 2.9 † | **77.1 ± 7.9** | 83.5 ± 3.4 † |

Iterative self-training improves on the corresponding single-step setup in **35 of 36** comparisons. Gains range from 0.1 to **51.1 weighted F1 points**. The sole decline is Consistency on MH → P2 with Backbone 2, from 18.8 to 18.7. Consistency has the highest iterative mean in all four P2 ↔ RW settings. MC Dropout exceeds Consistency in seven of the eight settings involving MH.

### Comparison with UDA baselines

From manuscript Table 2. **Bold** and † mark the best and second-best adaptation means. Supervised LOSO and No Adaptation are reference rows and are excluded from the rankings. In the final row, **Cons.** means Consistency and **MC** means MC Dropout. The 12 UDA baseline scores are reported manuscript results. The repository provides the iterative self-training implementation and its documented reference workflow.

#### Backbone 1 — Comparison with UDA baselines

| Group | Method | MH → P2 | MH → RW | P2 → MH | P2 → RW | RW → MH | RW → P2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | Supervised LOSO | 78.4 ± 21.9 | 78.2 ± 14.4 | 88.8 ± 13.7 | 78.2 ± 14.4 | 88.8 ± 13.7 | 78.4 ± 21.9 |
| Reference | No Adaptation | 21.3 ± 7.5 | 15.9 ± 2.6 | 19.2 ± 7.3 | 50.9 ± 4.1 | 31.5 ± 3.9 | 48.4 ± 6.2 |
| Global alignment | AdvSKM | 28.0 ± 6.2 | 21.6 ± 2.0 | 21.9 ± 3.3 | 42.6 ± 4.3 | 30.5 ± 3.0 | 52.5 ± 4.9 |
| Global alignment | DDC | 26.3 ± 4.9 | 20.8 ± 1.6 | 18.5 ± 3.9 | 40.9 ± 4.8 | 29.2 ± 4.5 | 51.2 ± 5.1 |
| Global alignment | Deep CORAL | 29.3 ± 6.3 | 22.9 ± 1.9 | 32.9 ± 3.6 | 50.4 ± 4.3 | 29.8 ± 3.4 | 59.4 ± 4.4 |
| Global alignment | HoMM | 26.5 ± 5.2 | 22.3 ± 4.9 | 25.6 ± 8.8 | 49.6 ± 2.6 | 29.2 ± 3.4 | 56.0 ± 4.6 |
| Global alignment | MMDA | 32.8 ± 5.7 | 28.9 ± 5.4 | 30.5 ± 10.0 | 58.3 ± 3.0 | 23.0 ± 6.5 | 69.0 ± 5.3 |
| Local alignment | DSAN | 33.2 ± 17.4 | 32.6 ± 7.8 † | 31.2 ± 7.2 | 80.8 ± 3.9 | 30.7 ± 8.4 | 79.0 ± 2.4 |
| Local alignment | μDAR | 34.0 ± 17.6 | 26.5 ± 4.7 | 38.8 ± 9.8 † | 66.6 ± 2.7 | 25.6 ± 4.5 | 75.6 ± 3.9 |
| Adversarial adaptation | CDAN | 22.5 ± 12.7 | 31.2 ± 7.8 | 35.9 ± 7.1 | 82.9 ± 5.5 † | 35.7 ± 12.2 | 76.5 ± 11.7 |
| Adversarial adaptation | CoDATS | 36.7 ± 13.5 | 22.1 ± 8.4 | 31.5 ± 11.4 | 69.6 ± 3.5 | 24.4 ± 5.4 | 73.3 ± 3.3 |
| Adversarial adaptation | DANN | 36.4 ± 10.4 | 26.6 ± 9.2 | 24.2 ± 8.3 | 78.2 ± 4.1 | 22.5 ± 8.9 | 75.9 ± 6.2 |
| Adversarial adaptation | DIRT | 21.0 ± 10.1 | 27.8 ± 5.3 | 35.1 ± 11.5 | **83.9 ± 5.3** | 31.9 ± 7.3 | 80.2 ± 7.6 † |
| Adversarial adaptation | SWL-Adapt | 40.6 ± 15.9 † | **37.6 ± 11.3** | 34.1 ± 15.1 | 80.4 ± 1.1 | 36.5 ± 15.9 † | 78.5 ± 1.7 |
| Ours | Iterative Self-Training | **53.7 ± 28.1** (MC) | 30.2 ± 10.1 (MC) | **47.3 ± 20.1** (MC) | 78.1 ± 2.8 (Cons.) | **49.1 ± 26.0** (MC) | **85.1 ± 1.4** (Cons.) |

#### Backbone 2 — Comparison with UDA baselines

| Group | Method | MH → P2 | MH → RW | P2 → MH | P2 → RW | RW → MH | RW → P2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | Supervised LOSO | 79.2 ± 21.7 | 71.9 ± 14.9 | 94.6 ± 8.9 | 71.9 ± 14.9 | 94.6 ± 8.9 | 79.2 ± 21.7 |
| Reference | No Adaptation | 12.9 ± 4.8 | 10.7 ± 4.0 | 10.5 ± 4.3 | 50.6 ± 6.0 | 21.7 ± 2.5 | 46.8 ± 2.7 |
| Global alignment | AdvSKM | 9.9 ± 4.7 | 8.5 ± 2.8 | 11.0 ± 3.5 | 35.8 ± 6.9 | 14.7 ± 8.1 | 43.9 ± 4.6 |
| Global alignment | DDC | 8.5 ± 2.8 | 8.0 ± 2.4 | 11.0 ± 3.5 | 36.3 ± 6.7 | 12.6 ± 7.2 | 44.9 ± 3.0 |
| Global alignment | Deep CORAL | 14.0 ± 8.4 | 17.4 ± 3.6 | 11.1 ± 4.0 | 56.7 ± 7.3 | 24.0 ± 2.8 | 60.9 ± 4.5 |
| Global alignment | HoMM | 10.1 ± 2.4 | 8.9 ± 3.0 | 13.2 ± 5.6 | 40.3 ± 8.0 | 18.6 ± 5.5 | 58.6 ± 4.3 |
| Global alignment | MMDA | 4.7 ± 4.0 | 11.9 ± 7.0 | 5.6 ± 2.3 | 33.3 ± 12.8 | 8.6 ± 3.1 | 38.2 ± 12.4 |
| Local alignment | DSAN | 15.8 ± 5.3 | 24.1 ± 5.8 † | 16.3 ± 6.3 | 61.4 ± 12.2 | 32.4 ± 11.5 † | 59.5 ± 8.5 |
| Local alignment | μDAR | **24.3 ± 14.7** | 20.4 ± 8.9 | 16.4 ± 8.3 | 62.6 ± 7.2 † | 23.7 ± 6.0 | 59.4 ± 5.0 |
| Adversarial adaptation | CDAN | 2.8 ± 1.2 | 8.4 ± 1.3 | 9.0 ± 2.5 | 33.1 ± 2.1 | 6.9 ± 2.4 | 30.5 ± 11.2 |
| Adversarial adaptation | CoDATS | 23.4 ± 11.0 † | 16.3 ± 7.4 | 22.8 ± 14.5 † | 54.5 ± 7.8 | 21.8 ± 11.6 | 52.0 ± 10.1 |
| Adversarial adaptation | DANN | 19.8 ± 14.0 | 12.6 ± 5.6 | 10.8 ± 5.7 | 47.9 ± 13.1 | 16.7 ± 11.2 | 46.0 ± 6.3 |
| Adversarial adaptation | DIRT | 6.5 ± 5.8 | 9.0 ± 1.3 | 10.3 ± 5.2 | 54.8 ± 3.9 | 9.3 ± 2.7 | 54.2 ± 6.6 |
| Adversarial adaptation | SWL-Adapt | 4.7 ± 5.3 | 9.2 ± 3.1 | 13.2 ± 5.1 | 61.0 ± 4.7 | 19.0 ± 7.6 | 66.8 ± 10.8 † |
| Ours | Iterative Self-Training | 21.3 ± 4.7 (MC) | **49.5 ± 13.8** (MC) | **49.1 ± 9.1** (MC) | **79.7 ± 3.2** (Cons.) | **77.1 ± 7.9** (MC) | **83.6 ± 2.3** (Cons.) |

Iterative self-training improves on No Adaptation in **all 12** settings and has the highest mean among adaptation methods in **9 of 12**. Its largest gain over the best competing baseline is **44.7 points** on RW → MH with Backbone 2. In the other three settings, the best competing baseline leads by **3.0–7.4 points**. Supervised LOSO holds out one subject at a time in the target dataset and uses target labels for training. Its evaluation protocol differs from transductive UDA, so it serves as a reference rather than a strict upper bound.

### Transfer characteristics and selector choice

| Dataset pair | MMD | U_ST | Selected reliability criterion |
| --- | ---: | ---: | --- |
| P2 ↔ RW | 0.0666 | 0.0140 | Consistency |
| MH ↔ P2 | 0.0933 | 0.0240 | MC Dropout |
| MH ↔ RW | 0.0970 | 0.0210 | MC Dropout |

Maximum mean discrepancy (MMD) measures the difference between source and target distributions. Lower U_ST indicates greater combined source–target sample availability. The paper uses these label-free measures to characterize the transfer setting and motivate the predefined selector choice. The adaptation algorithm does not use either measure. The assignment reflects the transfers studied here.

### Pseudo-label quality

![Pseudo-label accuracy for newly admitted windows across the six transfers, using MC Dropout and Backbone 2](docs/images/pseudo-label-accuracy.png)

*Manuscript Figure 3 shows accuracy for the windows newly admitted at each round. The full selected target subset may have a different accuracy.*

With MC Dropout and Backbone 2, newly admitted pseudo-label accuracy rises from about 50% to about 90% for RW → P2 and from below 20% to about 75% for RW → MH. For MH → P2, it stays near 20–30% after the early rounds.

### Computational cost and limitations

A complete iterative adaptation run takes approximately **2.8–8.6 hours** for Backbone 1 and **0.3–2.8 hours** for Backbone 2 on one NVIDIA RTX 5000 Ada GPU. Most of the time goes to training successive student models. The framework uses fixed hyperparameters across transfer directions, and all MH-related transfers remain below the supervised LOSO reference.

## Citation and license

Please cite the [SAC 2027 paper](https://doi.org/10.1145/3863959.3873432). Citation metadata is available in [CITATION.cff](CITATION.cff). See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md) for the existing license terms, upstream credits, and figure attribution.
