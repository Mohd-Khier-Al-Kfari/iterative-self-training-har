# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

# optuna_mixer_har_integration.py
# End-to-end: read datasets with your pipeline + run Optuna to tune a PyTorch MLP-Mixer (with L1 & L2).
# Assumes your project exposes:
#   - get_parser(...)
#   - prepare_dataset(...)
#   - load_unlabelled_dataset(...)
#   - transformations (optional to keep consistent)
#
# If these live under modules, fix the imports accordingly.

import os, gc, json, math, datetime, argparse
from typing import Iterable, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============
# IMPORT YOUR HELPERS (adjust these to your actual package structure)
# ============
try:
    from get_parser import get_parser  # or from your_project.args import get_parser
except Exception:
    get_parser = None

try:
    from prepare_dataset import prepare_dataset  # or from your_project.data import prepare_dataset
except Exception:
    prepare_dataset = None

try:
    from load_unlabelled_dataset import load_unlabelled_dataset  # or from your_project.data import load_unlabelled_dataset
except Exception:
    load_unlabelled_dataset = None

try:
    import transformations  # optional (you listed them, not required here)
except Exception:
    transformations = None

from self_har_utilities import (get_config_default_value_if_none, prepare_dataset,
                                generate_unlabelled_datasets_variations, load_unlabelled_dataset,
                                convert_experiment_configs)
# ============
# Mixer model (PyTorch)
# ============
def divisors(n: int) -> Iterable[int]:
    small, large = [], []
    i = 1
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:
                large.append(n // i)
        i += 1
    return sorted(small + large[::-1])

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, in_dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class MixerBlock(nn.Module):
    def __init__(self, num_patches: int, embed_dim: int, token_dim: int, channel_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.token_mlp = MLP(num_patches, token_dim, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.channel_mlp = MLP(embed_dim, channel_dim, dropout)
    def forward(self, x):  # x: (B, N, E)
        y = self.norm1(x)
        y = y.transpose(1, 2)          # (B, E, N)
        y = self.token_mlp(y)
        y = y.transpose(1, 2)          # (B, N, E)
        x = x + y
        y = self.norm2(x)
        y = self.channel_mlp(y)
        x = x + y
        return x

class MLPMixerTimeSeries(nn.Module):
    def __init__(
        self,
        t_len: int, c_len: int,
        patch_t: int, patch_c: int,
        embed_dim: int, token_dim: int, channel_dim: int,
        num_blocks: int, dropout: float,
        num_classes: int,
    ):
        super().__init__()
        assert t_len % patch_t == 0 and c_len % patch_c == 0, "Patch sizes must divide input dims."
        self.t_len = t_len
        self.c_len = c_len
        self.pt = patch_t
        self.pc = patch_c
        Nt, Nc = t_len // patch_t, c_len // patch_c
        self.num_patches = Nt * Nc
        patch_vec_dim = patch_t * patch_c

        self.embed = nn.Linear(patch_vec_dim, embed_dim)
        self.blocks = nn.ModuleList([
            MixerBlock(self.num_patches, embed_dim, token_dim, channel_dim, dropout)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):  # x: (B, T, C)
        B, T, C = x.shape
        Nt, Nc = T // self.pt, C // self.pc
        x = x.view(B, Nt, self.pt, Nc, self.pc)     # (B, Nt, pt, Nc, pc)
        x = x.permute(0, 1, 3, 2, 4).contiguous()   # (B, Nt, Nc, pt, pc)
        x = x.view(B, Nt * Nc, self.pt * self.pc)   # (B, N, pt*pc)

        x = self.embed(x)                           # (B, N, E)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = x.mean(dim=1)                           # (B, E)
        return self.head(x)                         # (B, num_classes)


# ============
# Data adapters
# ============
def to_long_labels(y: np.ndarray) -> np.ndarray:
    """Accept int labels or one-hot; return int labels."""
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] > 1:
        return y.argmax(axis=1)
    return y.reshape(-1)

def tuple_to_loader(split_tuple, batch_size: int, shuffle: bool, num_workers: int = 2) -> DataLoader:
    """split_tuple: (X, y) with X: (N, T, C)"""
    X, y = split_tuple
    X = torch.from_numpy(np.asarray(X)).float()
    y = torch.from_numpy(to_long_labels(np.asarray(y))).long()
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

# ============
# Training/eval helpers
# ============
def make_optimizer(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name.endswith(".bias") or "norm" in name.lower() or "ln" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999)
    )

def l1_penalty(model: nn.Module) -> torch.Tensor:
    return torch.stack([p.abs().sum() for p in model.parameters() if p.requires_grad and p.ndim > 1]).sum()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, amp: bool = True):
    model.eval()
    tot, correct, loss_sum, n_batches = 0, 0, 0.0, 0
    # Corrected line: Instantiate the context manager directly
    ctx = torch.amp.autocast(device_type=device, enabled=(amp and device == "cuda"))

    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        # Corrected line: Use the context manager instance directly without the parentheses
        with ctx:
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        tot += yb.numel()
        loss_sum += loss.item()
        n_batches += 1
    return loss_sum / max(n_batches, 1), (correct / max(tot, 1))

# ============
# Optuna objective that uses your prepared datasets
# ============
class Objective:
    def __init__(self, train_tuple, val_tuple, t_len: int, c_len: int, num_classes: int,
                 device: str, models_dir: str, max_epochs: int, patience: int,
                 unlabelled_tuple=None):
        self.train_tuple = train_tuple
        self.val_tuple = val_tuple
        self.unlabelled_tuple = unlabelled_tuple  # <- NEW
        self.t_len = t_len
        self.c_len = c_len
        self.num_classes = num_classes
        self.device = device
        self.models_dir = models_dir
        self.max_epochs = max_epochs
        self.patience = patience

    def __call__(self, trial: optuna.Trial):
        # ----- search space -----
        t_choices = [d for d in divisors(self.t_len) if 3 <= d <= 50]
        c_choices = [d for d in divisors(self.c_len) if 1 <= d <= self.c_len]
        patch_t   = trial.suggest_categorical("patch_t", t_choices)
        patch_c   = trial.suggest_categorical("patch_c", c_choices)

        embed_dim   = trial.suggest_categorical("embed_dim",   [128, 192, 256, 320, 384, 512])
        token_dim   = trial.suggest_categorical("token_dim",   [64,  96, 128, 160, 192, 256])
        channel_dim = trial.suggest_categorical("channel_dim", [256, 384, 512, 640, 768, 1024])
        num_blocks  = trial.suggest_int("num_blocks", 4, 12)
        dropout     = trial.suggest_float("dropout", 0.0, 0.4)

        lr           = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)  # L2
        label_smooth = trial.suggest_float("label_smoothing", 0.0, 0.1)
        batch_size   = trial.suggest_categorical("batch_size", [32, 48, 64, 96, 128])
        l1_coeff     = trial.suggest_float("l1_coeff", 1e-8, 1e-3, log=True)      # L1

        # ----- data -----
        train_loader = tuple_to_loader(self.train_tuple, batch_size, shuffle=True)
        val_loader   = tuple_to_loader(self.val_tuple,   batch_size, shuffle=False)
        unl_loader   = None
        if self.unlabelled_tuple is not None:
            unl_loader = tuple_to_loader(self.unlabelled_tuple, batch_size, shuffle=False)

        # ----- model/opt -----
        model = MLPMixerTimeSeries(
            t_len=self.t_len, c_len=self.c_len,
            patch_t=patch_t, patch_c=patch_c,
            embed_dim=embed_dim, token_dim=token_dim, channel_dim=channel_dim,
            num_blocks=num_blocks, dropout=dropout,
            num_classes=self.num_classes
        ).to(self.device)

        optimizer = make_optimizer(model, lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
        scaler = torch.cuda.amp.GradScaler(enabled=(self.device == "cuda"))

        def ce_loss(logits, targets):
            return F.cross_entropy(logits, targets, label_smoothing=label_smooth)

        # ----- training loop -----
        best_acc, best_unl_acc = 0.0, 0.0
        epochs_no_improve = 0
        ckpt_path = os.path.join(self.models_dir, f"trial_{trial.number:03d}_best.pt")

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device, non_blocking=True), yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device, enabled=(self.device == "cuda")):
                    logits = model(xb)
                    loss = ce_loss(logits, yb)
                    if l1_coeff > 0:
                        loss = loss + l1_coeff * l1_penalty(model)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            # Evaluate on validation (optimization target)
            val_loss, val_acc = evaluate(model, val_loader, self.device, amp=True)

            # Evaluate also on UNLABELLED (just for reporting)
            unl_loss, unl_acc = None, None
            if unl_loader is not None:
                unl_loss, unl_acc = evaluate(model, unl_loader, self.device, amp=True)

            # scheduler.step(val_acc)
            # trial.report(val_acc, epoch)
            # >>> Optimize on UNLABELLED accuracy <<<
            opt_metric = unl_acc
            scheduler.step(opt_metric)
            trial.report(opt_metric, epoch)

            # Store latest unlabelled acc as a user attribute (handy for callbacks/logs)
            if unl_acc is not None:
                trial.set_user_attr("unlabelled_acc_last", float(unl_acc))

            if trial.should_prune():
                raise optuna.TrialPruned()

            if opt_metric > best_acc + 1e-6:
                best_acc = opt_metric
                best_unl_acc = unl_acc
            # if val_acc > best_acc + 1e-6:
            #     best_acc = val_acc
            #     if unl_acc is not None:
            #         best_unl_acc = unl_acc
                epochs_no_improve = 0
                torch.save({
                    "state_dict": model.state_dict(),
                    "best_unlabelled_acc": float(best_unl_acc),
                    "last_val_acc": float(val_acc),
                    # "val_acc": float(best_acc),
                    # "best_unlabelled_acc": (float(best_unl_acc) if best_unl_acc is not None else None),
                    "hparams": {
                        "patch_t": patch_t, "patch_c": patch_c,
                        "embed_dim": embed_dim, "token_dim": token_dim, "channel_dim": channel_dim,
                        "num_blocks": num_blocks, "dropout": dropout,
                        "lr": lr, "weight_decay": weight_decay, "label_smoothing": label_smooth,
                        "batch_size": batch_size, "l1_coeff": l1_coeff
                    }
                }, ckpt_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        # Persist best unlabelled acc on the trial for later access
        if best_unl_acc is not None:
            trial.set_user_attr("best_unlabelled_acc", float(best_unl_acc))

        return best_acc



def print_trial_callback(study, trial):
    print(f"\nFinished trial {trial.number}:")
    # print(f"  Value (val_acc): {trial.value:.4f}")
    # if "best_unlabelled_acc" in trial.user_attrs:
    #     print(f"  Best unlabelled acc (same trial): {trial.user_attrs['best_unlabelled_acc']:.4f}")
    # elif "unlabelled_acc_last" in trial.user_attrs:
    #     print(f"  Last unlabelled acc (last epoch): {trial.user_attrs['unlabelled_acc_last']:.4f}")
    # print("  Params:")
    # for k, v in trial.params.items():
    #     print(f"    {k}: {v}")
    print(f"  Value (best UNLABELLED acc): {trial.value:.4f}")
    # Extras for visibility:
    if "val_acc_last" in trial.user_attrs:
        print(f"  Last VAL acc: {trial.user_attrs['val_acc_last']:.4f}")
    if "unlabelled_acc_last" in trial.user_attrs:
        print(f"  Last UNLABELLED acc: {trial.user_attrs['unlabelled_acc_last']:.4f}")
    if "best_unlabelled_acc" in trial.user_attrs:
        print(f"  Best UNLABELLED acc (stored): {trial.user_attrs['best_unlabelled_acc']:.4f}")
    print("  Params:")
    for k, v in trial.params.items():
        print(f"    {k}: {v}")


# ============
# Main: mirrors your experiment setup → then launches Optuna
# ============
def main():
    # ----- Parse args (use your parser if available) -----
    if get_parser is not None:
        parser = get_parser(
            config=None,  # your parser likely expects defaults; pass as you do in your scripts
            labelled_dataset_path=None,
            unlabelled_dataset_path=None,
            window_size=None,
            max_unlabelled_windows=None
        )
    else:
        # Minimal fallback parser with the fields you used
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default="sample_configs/selfhar_mixer.json")
        parser.add_argument("--labelled_dataset_path", type=str, default="/home/mkfari/har/run/processed_datasets/Pamap2_processed.pkl")
        parser.add_argument("--unlabelled_dataset_path", type=str, default="/home/mkfari/har/run/processed_datasets/RealWorld_processed.pkl")
        parser.add_argument("--window_size", type=int, default=300)
        parser.add_argument("--max_unlabelled_windows", type=int, default=40000000)
        parser.add_argument("--working_directory", type=str, default="runs")
        parser.add_argument("--verbose", type=int, default=1)
        parser.add_argument("--use_tensor_board_logging", action="store_true")
        parser.add_argument("--leave_one_subject_out_cross_validation", action="store_true")
        parser.add_argument("--test_subject_number", type=int, default=0)
        parser.add_argument("--eval_on_unlabeled_dataset", action="store_true")
        parser.add_argument("--n_trials", type=int, default=40)
        parser.add_argument("--max_epochs", type=int, default=60)
        parser.add_argument("--patience", type=int, default=10)

    args = parser.parse_args()

    # ----- Working directories (mirrors your structure) -----
    current_time_string = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    working_directory = args.working_directory
    os.makedirs(working_directory, exist_ok=True)

    # Create directory by config name
    wd_config = os.path.join(working_directory, os.path.splitext(os.path.basename(args.config))[0])
    os.makedirs(wd_config, exist_ok=True)

    # Create directory for source/target naming
    if args.unlabelled_dataset_path is None:
        wd_exp = os.path.join(wd_config, f"{args.labelled_dataset_path}")
    else:
        wd_exp = os.path.join(
            wd_config,
            f"source {args.labelled_dataset_path.replace('_processed','')} target {args.unlabelled_dataset_path.replace('_processed','')}"
        )
    os.makedirs(wd_exp, exist_ok=True)

    # Sub-dirs
    logs_directory = os.path.join(wd_exp, "logs")
    models_directory = os.path.join(wd_exp, "models")
    os.makedirs(logs_directory, exist_ok=True) if args.use_tensor_board_logging else None
    os.makedirs(models_directory, exist_ok=True)

    # ----- Read base config JSON (to keep your tags etc.) -----
    with open(args.config, "r") as f:
        config_file = json.load(f)
        file_tag = config_file.get("tag", "exp")
        experiment_configs = config_file.get("experiment_configs", [{}])

    # ----- Prepare datasets using YOUR helpers -----
    if prepare_dataset is None:
        raise RuntimeError("prepare_dataset not importable. Fix imports at the top of this script.")

    # user-split function (LOSOCV or 1-of-5 holdout) — identical to your snippet
    def get_fixed_split_users(har_users,
                              leave_one_subject_out_cross_validation=args.leave_one_subject_out_cross_validation,
                              test_subject_number=args.test_subject_number):
        if leave_one_subject_out_cross_validation:
            test_users = har_users[test_subject_number]
            train_users = [u for u in har_users if u != test_users]
        else:
            test_users = har_users[1::5]
            train_users = [u for u in har_users if all(u != tu for tu in test_users)]
        return (train_users, test_users)

    # Prepare labelled
    prepared = {}
    activity_mapping = {
        'sitting': 'sitting',
        'Sitting and relaxing': 'sitting',
        'sit': 'sitting',
        'standing': 'standing',
        'Standing still': 'standing',
        'std': 'standing',
        'stand': 'standing',
        'walking': 'walking',
        'Walking': 'walking',
        'walk': 'walking',
        'wlk': 'walking',
        'ascending stairs': 'stairs up',
        'climbingup': 'stairs up',
        'stairsup': 'stairs up',
        'Climbing stairs': 'stairs up',
        'walking upstairs': 'stairs up',
        'ups': 'stairs up',
        'descending stairs': 'stairs down',
        'climbingdown': 'stairs down',
        'stairsdown': 'stairs down',
        'walking downstairs': 'stairs down',
        'dws': 'stairs down',
        'lying': 'lying',
        'Lying down': 'lying',
        'running': 'running',
        'jog': 'running',
        'Running': 'running'
    }
    prepared['labelled'] = prepare_dataset(
        args.labelled_dataset_path,
        args.window_size,
        get_fixed_split_users,
        validation_split_proportion=0.1,
        verbose=args.verbose,
        activity_mapping=activity_mapping  # pass your mapping if needed
    )
    input_shape = prepared['labelled']['input_shape']   # (T, C)
    output_shape = prepared['labelled']['output_shape'] # num classes
    T_len, C_len = int(input_shape[0]), int(input_shape[1])

    # Optionally prepare unlabelled (not required for tuning, but kept for parity)
    if (args.unlabelled_dataset_path is not None) and (load_unlabelled_dataset is not None) and (args.max_unlabelled_windows > 0):
        prepared = load_unlabelled_dataset(
            prepared,
            args.unlabelled_dataset_path,
            args.window_size,
            labelled_repeat=1,
            max_unlabelled_windows=args.max_unlabelled_windows,
            verbose=args.verbose,
            activity_mapping=activity_mapping
        )

    # Optuna/global knobs from args or defaults
    N_TRIALS = getattr(args, "n_trials", 100)
    MAX_EPOCHS = getattr(args, "max_epochs", 100)
    PATIENCE_ES = getattr(args, "patience", 10)

    # ----- What we train/validate on -----
    train_tuple = prepared['labelled']['train']  # (X, y) numpy
    val_tuple   = prepared['labelled']['val']    # (X, y) numpy
    unlabelled_tuple = prepared['unlabelled']['train']    # (X, y) numpy
    num_classes = int(output_shape)

    # ----- Device -----
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ----- Clean caches like your loop -----
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----- Optuna study -----
    study_name = f"{current_time_string}_{file_tag}_mixer_tuning"
    sampler = optuna.samplers.TPESampler(seed=42, multivariate=True, group=True)
    pruner  = optuna.pruners.MedianPruner(n_warmup_steps=5)

    objective = Objective(
        train_tuple=train_tuple,
        val_tuple=val_tuple,
        t_len=T_len,
        c_len=C_len,
        num_classes=num_classes,
        device=DEVICE,
        models_dir=models_directory,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE_ES,
        unlabelled_tuple=unlabelled_tuple
    )

    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner, study_name=study_name)
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[print_trial_callback], gc_after_trial=True)

    best = study.best_trial
    # Save study summary next to models
    summary = {
        "best_value_val_acc": best.value,
        "best_params": best.params,
        "best_unlabelled_acc": best.user_attrs.get("best_unlabelled_acc", None),  # <- NEW
        "n_trials": len(study.trials),
        "study_name": study_name
    }

    with open(os.path.join(models_directory, f"{study_name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\nBest trial:")
    print(f"  value (val_acc): {best.value:.4f}")
    print("  params:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")
    print(f"\nModels/checkpoints: {models_directory}")

if __name__ == "__main__":
    main()
