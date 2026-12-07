import os
import random
import time
import torch
from samples_selection import  compute_consistency
import torch.optim as optim
from self_har_utilities import data_loader, optimizer_selection, PredictionCallback
from torch.utils.data import DataLoader
import numpy as np
from scipy.special import softmax
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import torch.nn as nn

__author__ = "Moh'd Khier Al Kfari"
__copyright__ = "Copyright (C) 2024 Moh'd Khier Al Kfari"

"""
Complementing the work of Al Kfari, Moh'D. Khier, and Lüdtke, Stefan: Domain Adaptation in Human Activity Recognition through Self-Training

This implementation is built upon and inspired by the work of Tang et al. in SelfHAR: Improving Human Activity Recognition through Self-training with Unlabeled Data.

@article{10.1145/3675094.3678465,
  author = {Al Kfari, Moh'D. Khier and Lüdtke, Stefan},
  title = {Domain Adaptation in Human Activity Recognition through Self-Training},
  year = {2024},
  issue_date = {2024},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  journal = {Companion of the 2024 on ACM International Joint Conference on Pervasive and Ubiquitous Computing},
  doi = {10.1145/3675094.3678465},
  abstract = {We investigate domain adaptation for Human Activity Recognition (HAR), where a model trained on one dataset (source) is applied to another dataset (target) with different characteristics. Specifically, we focus on evaluating the performance of SelfHAR, a recently introduced semi-supervised learning framework rooted in self-training. Unlike typical semi-supervised approaches that leverage unlabeled data to enhance model performance on a labeled dataset, our investigation centers on evaluating the performance gain on the unlabeled target data.

Our findings indicate that the SelfHAR algorithm can achieve performance levels nearly equivalent to supervised learning, achieving an F1 score of approximately 0.8 across datasets from different environments, even without labels for the target dataset. Furthermore, our approach consistently enhances performance compared to models trained solely on the source dataset, demonstrating its efficacy in adapting HAR models to diverse environmental conditions.},
  keywords = {domain adaptation, human activity recognition, self-training, semi-supervised learning, transfer learning}
}

Access to Article:
    https://doi.org/10.1145/3675094.3678465

Contact: mohd.kfari@uni-rostock.de

Copyright (C) 2024 M. K. Al Kfari

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""

from torch.nn.utils import parameters_to_vector
import torch.nn.functional as F

DEFAULT_TRAINING_SPEEDUPS = frozenset((
    "regularization",
    "zero_tensor",
    "indexing",
    "set_to_none",
    "cached_regularization_params",
))
ORIGINAL_SPEEDUP_VALUES = {"baseline", "original", "none", "off", "false", ""}
DISABLE_SPEEDUPS_ENV = "HAR_DISABLE_TRAINING_SPEEDUPS"
# Explicit benchmark/research variants only; not part of the production default.
NEXT_SPEEDUP_CANDIDATES = frozenset((
    "cached_regularization_params",
    "empty_side_skip",
    "selection_reuse",
    "stacked_bce",
    "selection_reuse_stacked_bce",
    "per_parameter_regularization_reduce",
    "set_to_none",
    "stacked_heads",
    "stacked_heads_from_moduledict_copy",
))


def _env_flag_enabled(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_training_speedups(speedup_variant=None):
    if _env_flag_enabled(DISABLE_SPEEDUPS_ENV):
        return set()
    if speedup_variant is None or str(speedup_variant).strip().lower() in {"default", "optimized"}:
        return set(DEFAULT_TRAINING_SPEEDUPS)
    requested = str(speedup_variant).strip()
    if requested.lower() in ORIGINAL_SPEEDUP_VALUES:
        return set()
    requested_parts = {part.strip() for part in requested.split("+") if part.strip()}
    lowered = {part.lower() for part in requested_parts}
    if lowered & {"default", "optimized"}:
        requested_parts = {
            part for part in requested_parts
            if part.lower() not in {"default", "optimized"}
        }
        requested_parts.update(DEFAULT_TRAINING_SPEEDUPS)
    return requested_parts

def l1_regularization(model, lambda_l1):
    if lambda_l1 == 0.0:
        # keep device/dtype consistent without extra work
        return next(model.parameters()).new_tensor(0.0)
    vec = parameters_to_vector([p for p in model.parameters() if p.requires_grad])
    return vec.abs().sum().mul_(lambda_l1)

def l2_regularization(model, lambda_l2):
    if lambda_l2 == 0.0:
        return next(model.parameters()).new_tensor(0.0)
    vec = parameters_to_vector([p for p in model.parameters() if p.requires_grad])
    return vec.pow(2).sum().mul_(lambda_l2)


def _profile_sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _profile_add(timings, key, seconds):
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + float(seconds)


def _profile_elapsed(timings, key, start):
    _profile_sync_cuda()
    _profile_add(timings, key, time.perf_counter() - start)


def combined_l1_l2_regularization(model, lambda_l1, lambda_l2, detail_timings=None):
    _profile_sync_cuda()
    start = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    _profile_elapsed(detail_timings, "reg_parameter_list", start)
    return combined_l1_l2_regularization_for_params(params, model, lambda_l1, lambda_l2, detail_timings)


def combined_l1_l2_regularization_for_params(params, model, lambda_l1, lambda_l2, detail_timings=None):
    if not params:
        return next(model.parameters()).new_tensor(0.0), next(model.parameters()).new_tensor(0.0)
    _profile_sync_cuda()
    start = time.perf_counter()
    vec = parameters_to_vector(params)
    _profile_elapsed(detail_timings, "reg_parameter_vector", start)
    _profile_sync_cuda()
    start = time.perf_counter()
    l1 = vec.abs().sum().mul(lambda_l1) if lambda_l1 != 0.0 else vec.new_tensor(0.0)
    _profile_elapsed(detail_timings, "reg_l1", start)
    _profile_sync_cuda()
    start = time.perf_counter()
    l2 = vec.pow(2).sum().mul(lambda_l2) if lambda_l2 != 0.0 else vec.new_tensor(0.0)
    _profile_elapsed(detail_timings, "reg_l2", start)
    return l1, l2


def per_parameter_l1_l2_regularization_for_params(params, model, lambda_l1, lambda_l2, detail_timings=None):
    if not params:
        return next(model.parameters()).new_tensor(0.0), next(model.parameters()).new_tensor(0.0)
    start = time.perf_counter() if detail_timings is not None else None
    l1_terms = [
        p.abs().sum()
        for p in params
    ] if lambda_l1 != 0.0 else []
    l1 = sum(l1_terms, params[0].new_tensor(0.0)).mul(lambda_l1) if l1_terms else params[0].new_tensor(0.0)
    if detail_timings is not None:
        _profile_elapsed(detail_timings, "reg_l1", start)
    start = time.perf_counter() if detail_timings is not None else None
    l2_terms = [
        p.pow(2).sum()
        for p in params
    ] if lambda_l2 != 0.0 else []
    l2 = sum(l2_terms, params[0].new_tensor(0.0)).mul(lambda_l2) if l2_terms else params[0].new_tensor(0.0)
    if detail_timings is not None:
        _profile_elapsed(detail_timings, "reg_l2", start)
    return l1, l2


def _select_by_side(tensor, mask, index, use_indexing):
    return tensor.index_select(0, index) if use_indexing else tensor[mask]


def _select_transform_tensors(outputs, labels, tasks, side_mask, side_index, use_indexing):
    output_stack = torch.stack([outputs[task] for task in tasks], dim=1)
    label_stack = torch.stack([labels[task] for task in tasks], dim=1)
    if use_indexing:
        return output_stack.index_select(0, side_index), label_stack.index_select(0, side_index)
    return output_stack[side_mask], label_stack[side_mask]


def _transform_bce_losses_from_stacks(output_stack, label_stack):
    if output_stack.size(0) == 0:
        return None
    per_element = F.binary_cross_entropy(
        output_stack.reshape(label_stack.shape),
        label_stack,
        reduction="none",
    )
    return per_element.reshape(per_element.shape[0], per_element.shape[1], -1).mean(dim=(0, 2))


def _zero_like_loss(tensor, active_speedups):
    if "zero_tensor" in active_speedups:
        return tensor.new_zeros(())
    return torch.tensor(0.0, device=tensor.device)


def _stacked_transform_bce_loss(outputs, labels, tasks, side_selector):
    selected_outputs = []
    selected_labels = []
    for task in tasks:
        output_task = side_selector(outputs[task])
        label_task = side_selector(labels[task])
        selected_outputs.append(output_task.reshape(label_task.shape))
        selected_labels.append(label_task)
    if not selected_outputs or selected_outputs[0].size(0) == 0:
        return None
    output_stack = torch.stack(selected_outputs, dim=1)
    label_stack = torch.stack(selected_labels, dim=1)
    return _transform_bce_losses_from_stacks(output_stack, label_stack)


def _loss_to_plain(value):
    if isinstance(value, dict):
        return {key: _loss_to_plain(val) for key, val in value.items()}
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    try:
        return float(value)
    except Exception:
        return value


def _safe_detail_name(name):
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name))


def _parse_int_set(value):
    if value in (None, ""):
        return set()
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = str(value).split(",")
    parsed = set()
    for item in values:
        text = str(item).strip()
        if not text:
            continue
        try:
            parsed.add(int(text))
        except ValueError:
            pass
    return parsed


def _parse_position_set(value):
    if value in (None, ""):
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip().lower() for item in value if str(item).strip()}
    return {item.strip().lower() for item in str(value).split(",") if item.strip()}


def _selected_profile_batch(round_index, epoch, step, num_batches, diagnostics_context):
    if not isinstance(diagnostics_context, dict) or not diagnostics_context.get("deep_profile"):
        return False
    try:
        round_value = int(round_index)
    except Exception:
        return False
    if round_value not in _parse_int_set(diagnostics_context.get("deep_profile_rounds", "0,1")):
        return False
    positions = _parse_position_set(diagnostics_context.get("profile_detail_batches", "first,middle,last"))
    selected = set()
    if "first" in positions:
        selected.add(1)
    if "middle" in positions and num_batches:
        selected.add(max(1, (int(num_batches) + 1) // 2))
    if "last" in positions and num_batches:
        selected.add(int(num_batches))
    return int(epoch) == 1 and int(step) in selected


def _forward_hook(name, detail_timings):
    def pre_hook(_module, _inputs):
        _profile_sync_cuda()
        _module.__profile_start = time.perf_counter()

    def post_hook(module, _inputs, _outputs):
        start = getattr(module, "__profile_start", None)
        if start is not None:
            _profile_elapsed(detail_timings, name, start)
    return pre_hook, post_hook


def _register_forward_detail_hooks(model, detail_timings):
    handles = []

    def add(module, name):
        if module is None:
            return
        pre, post = _forward_hook(name, detail_timings)
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))

    core = getattr(model, "core_model", None)
    add(core, "forward_core")
    cnn = getattr(core, "cnn_backbone", None)
    add(getattr(cnn, "conv_block1", None), "forward_cnn_block1")
    add(getattr(cnn, "conv_block2", None), "forward_cnn_block2")
    add(getattr(cnn, "conv_block3", None), "forward_cnn_block3")
    add(getattr(cnn, "adaptive_pool", None), "forward_pooling")
    task_heads = getattr(model, "task_heads", None)
    if isinstance(task_heads, nn.ModuleDict):
        for task, head in task_heads.items():
            add(head, "forward_transform_head_" + _safe_detail_name(task))
    else:
        add(task_heads, "forward_transform_heads_total")
    add(getattr(model, "har_head", None), "forward_har_head")
    return handles


def _remove_hooks(handles):
    for handle in handles:
        handle.remove()


def _backward_hook(name, detail_timings):
    def pre_hook(module, _grad_output):
        _profile_sync_cuda()
        module.__profile_backward_start = time.perf_counter()

    def post_hook(module, _grad_input, _grad_output):
        start = getattr(module, "__profile_backward_start", None)
        if start is not None:
            _profile_elapsed(detail_timings, name, start)
    return pre_hook, post_hook


def _register_backward_detail_hooks(model, detail_timings):
    handles = []

    def add(module, name):
        if module is None:
            return
        pre, post = _backward_hook(name, detail_timings)
        if hasattr(module, "register_full_backward_pre_hook"):
            handles.append(module.register_full_backward_pre_hook(pre))
        handles.append(module.register_full_backward_hook(post))

    add(getattr(model, "core_model", None), "backward_module_core")
    core = getattr(model, "core_model", None)
    cnn = getattr(core, "cnn_backbone", None)
    add(getattr(cnn, "conv_block1", None), "backward_module_cnn_block1")
    add(getattr(cnn, "conv_block2", None), "backward_module_cnn_block2")
    add(getattr(cnn, "conv_block3", None), "backward_module_cnn_block3")
    add(getattr(cnn, "adaptive_pool", None), "backward_module_pooling")
    task_heads = getattr(model, "task_heads", None)
    if isinstance(task_heads, nn.ModuleDict):
        for task, head in task_heads.items():
            add(head, "backward_module_transform_head_" + _safe_detail_name(task))
    else:
        add(task_heads, "backward_module_transform_heads_total")
    add(getattr(model, "har_head", None), "backward_module_har_head")
    return handles


def _deep_operator_category(name):
    lower = str(name).lower()
    if "adam" in lower or "optimizer" in lower:
        return "optimizer"
    if "convolution_backward" in lower or "batch_norm_backward" in lower or "pool" in lower:
        return "cnn_core_backward"
    if "linear" in lower or "addmm" in lower or "mm" in lower:
        return "transform_or_har_head"
    if "binary_cross_entropy" in lower or "bce" in lower or "sigmoid_backward" in lower:
        return "bce_related_backward"
    if "cross_entropy" in lower or "nll_loss" in lower or "log_softmax" in lower:
        return "ce_related_backward"
    if "abs" in lower or "pow" in lower or "sumbackward" in lower or "mulbackward" in lower or "cat" in lower:
        return "regularization_backward"
    if "accumulategrad" in lower or "accumulate_grad" in lower or "copybackward" in lower:
        return "gradient_accumulation"
    if "sum" in lower or "mean" in lower or "add" in lower or "div" in lower or "stack" in lower:
        return "gradient_reduction"
    return "other"


def _profiler_activities():
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return activities


def _optimizer_state_summary(optimizer):
    tensor_values = 0
    scalar_values = 0
    for state in optimizer.state.values():
        if isinstance(state, dict):
            values = state.values()
        else:
            values = [state]
        for value in values:
            if torch.is_tensor(value):
                tensor_values += 1
            else:
                scalar_values += 1
    return {
        "optimizer_state_entries": len(optimizer.state),
        "optimizer_state_tensor_values": tensor_values,
        "optimizer_state_scalar_values": scalar_values,
    }


def _record_deep_operator_summary(
        profiler, torch_profile, metadata, optimizer, phase,
        backward_seconds=None, optimizer_step_seconds=None, zero_grad_seconds=None,
        optimizer_state_before=None, optimizer_state_after=None,
):
    rows = []
    try:
        events = torch_profile.key_averages(group_by_input_shape=False)
    except Exception:
        events = []
    optimizer_defaults = getattr(optimizer, "defaults", {})
    for event in events:
        cpu_self = float(getattr(event, "self_cpu_time_total", 0.0) or 0.0) / 1_000_000.0
        cuda_self = float(getattr(event, "self_cuda_time_total", 0.0) or 0.0) / 1_000_000.0
        category = _deep_operator_category(getattr(event, "key", ""))
        if phase.startswith("optimizer"):
            category = "optimizer"
        rows.append({
            **metadata,
            "phase": phase,
            "component": category,
            "operator": getattr(event, "key", ""),
            "category": category,
            "calls": int(getattr(event, "count", 0) or 0),
            "cpu_self_seconds": cpu_self,
            "cuda_self_seconds": cuda_self,
            "cpu_total_seconds": float(getattr(event, "cpu_time_total", 0.0) or 0.0) / 1_000_000.0,
            "cuda_total_seconds": float(getattr(event, "cuda_time_total", 0.0) or 0.0) / 1_000_000.0,
            "percent_of_backward": (cpu_self / backward_seconds * 100.0) if backward_seconds else "",
            "percent_of_optimizer_step": (cpu_self / optimizer_step_seconds * 100.0) if optimizer_step_seconds else "",
            "percent_of_zero_grad": (cpu_self / zero_grad_seconds * 100.0) if zero_grad_seconds else "",
            "non_additive": False,
            "diagnostic_non_additive": False,
        })
    profiler.add_deep_operator_rows(rows)
    by_category = {}
    for row in rows:
        category = row["category"]
        by_category.setdefault(category, {"cpu_self_seconds": 0.0, "cuda_self_seconds": 0.0, "calls": 0})
        by_category[category]["cpu_self_seconds"] += row["cpu_self_seconds"]
        by_category[category]["cuda_self_seconds"] += row["cuda_self_seconds"]
        by_category[category]["calls"] += row["calls"]
    if phase.startswith("optimizer") and "optimizer" not in by_category:
        by_category["optimizer"] = {"cpu_self_seconds": 0.0, "cuda_self_seconds": 0.0, "calls": 0}
    for category, values in by_category.items():
        if phase.startswith("optimizer"):
            observed_foreach = any("_foreach" in str(row.get("operator", "")).lower() for row in rows)
            observed_fused = any("fused" in str(row.get("operator", "")).lower() for row in rows)
            profiler.add_deep_optimizer_summary({
                **metadata,
                "phase": phase,
                "component": phase,
                "optimizer_class": optimizer.__class__.__name__,
                "foreach": optimizer_defaults.get("foreach", None),
                "fused": optimizer_defaults.get("fused", None),
                "effective_foreach": optimizer_defaults.get("foreach", None) if optimizer_defaults.get("foreach", None) is not None else observed_foreach,
                "effective_fused": optimizer_defaults.get("fused", None) if optimizer_defaults.get("fused", None) is not None else observed_fused,
                "observed_foreach_ops": observed_foreach,
                "observed_fused_ops": observed_fused,
                "cpu_time_seconds": zero_grad_seconds if phase == "optimizer_zero_grad" else optimizer_step_seconds,
                "cuda_time_seconds": "",
                "percent_of_optimizer_step": 100.0 if phase == "optimizer_step" and optimizer_step_seconds else "",
                "percent_of_zero_grad": 100.0 if phase == "optimizer_zero_grad" and zero_grad_seconds else "",
                "category": category,
                "non_additive": False,
                "diagnostic_non_additive": False,
                **(optimizer_state_before or {}),
                **{key + "_after": value for key, value in (optimizer_state_after or {}).items()},
                **values,
            })
        else:
            profiler.add_deep_backward_diagnostic({
                **metadata,
                "phase": phase,
                "component": category,
                "diagnostic_type": "torch_profiler_real_step",
                "category": category,
                "non_additive": False,
                "diagnostic_non_additive": False,
                "percent_of_backward": (values["cpu_self_seconds"] / backward_seconds * 100.0) if backward_seconds else "",
                **values,
            })


def _record_isolated_diagnostic_placeholder(profiler, metadata):
    for diagnostic_type in ("full", "har_only", "transforms_only", "regularization_only"):
        profiler.add_deep_backward_diagnostic({
            **metadata,
            "diagnostic_type": "isolated_" + diagnostic_type,
            "category": "not_run",
            "cpu_self_seconds": "",
            "cuda_self_seconds": "",
            "calls": "",
            "non_additive": True,
            "diagnostic_non_additive": True,
            "note": "Optional cloned isolated backward diagnostics are reserved but not executed by default.",
        })


def _profile_optimizer_zero_grad(profiler, optimizer, set_to_none, metadata):
    try:
        state_before = _optimizer_state_summary(optimizer)
        profiler.sync_cuda()
        start = time.perf_counter()
        with torch.profiler.profile(
            activities=_profiler_activities(),
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
        ) as torch_profile:
            optimizer.zero_grad(set_to_none=set_to_none)
            profiler.sync_cuda()
        elapsed = time.perf_counter() - start
        _record_deep_operator_summary(
            profiler, torch_profile, metadata, optimizer, "optimizer_zero_grad",
            zero_grad_seconds=elapsed,
            optimizer_state_before=state_before,
            optimizer_state_after=_optimizer_state_summary(optimizer),
        )
        return elapsed
    except Exception as exc:
        optimizer.zero_grad(set_to_none=set_to_none)
        profiler.add_deep_optimizer_summary({
            **metadata,
            "phase": "optimizer_zero_grad",
            "component": "optimizer_zero_grad",
            "category": "error",
            "non_additive": False,
            "diagnostic_non_additive": False,
            "note": str(exc),
        })
        return None


def enable_dropout(model, dropout: float = None):
    """
    Enable dropout layers during test-time (Monte Carlo Dropout).
    Optionally set a new dropout probability `dropout`.
    """
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()  # enable dropout
            if dropout is not None:
                m.p = dropout  # change dropout probability
    return model

def _cosine_weight_decay(epoch: int, total_epochs: int, wd0: float) -> float:
    """
    Cosine annealing schedule for weight decay:
        wd(epoch) = 0.5 * (1 + cos(pi * epoch / total_epochs)) * wd0

    Args:
        epoch (int): current epoch index [0 .. total_epochs-1]
        total_epochs (int): total number of epochs
        wd0 (float): initial/base weight decay

    Returns:
        float: scheduled weight decay value for this epoch
    """
    if total_epochs <= 0:
        return wd0
    return float(0.5 * (1.0 + np.cos(np.pi * (epoch / total_epochs))) * wd0)


def _torch_load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _capture_rng_state():
    state = {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_random_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(checkpoint):
    try:
        if "python_random_state" in checkpoint:
            random.setstate(checkpoint["python_random_state"])
        if "numpy_random_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_random_state"])
        if "torch_random_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_random_state"])
        if torch.cuda.is_available() and "torch_cuda_random_state_all" in checkpoint:
            torch.cuda.set_rng_state_all(checkpoint["torch_cuda_random_state_all"])
    except Exception as exc:
        print(f"WARNING: failed to restore RNG state from training checkpoint: {exc}")


def _atomic_torch_save(payload, path):
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def composite_train_model(full_model, training_set, working_directory, callbacks, epochs, validation_set=None,
                          batch_size=200, tag="har", use_tensor_board_logging=False, steps_per_epoch=None, verbose=1,
                          labelled_dataset="", unlabelled_dataset="", unlabelled_set=None, test_set=None,
                          experiment_type="", consistency_evaluation=False, initial_learning_rate=0.0003,
                          coefficient_for_augmentation_loss=1, weight_decay=0.001, diagnostics_context=None):
    """
    Train a composite model and save checkpoints.

    Parameters:
    - full_model: dict with keys {'model', 'loss_fn', 'optimizer'}
    - training_set: iterable or dataset triplet (X, y, domain_flags)
    - working_directory: path to save checkpoints and predictions
    - callbacks: list of callback objects with on_* hooks
    - epochs: number of epochs
    - validation_set: optional validation data
    - batch_size: batch size
    - tag: experiment tag (used in filenames)
    - steps_per_epoch: optional
    - verbose: logging verbosity
    - labelled_dataset, unlabelled_dataset, unlabelled_set, test_set, experiment_type: extra SelfHAR plumbing
    - consistency_evaluation: if True, run prediction callback each epoch
    - initial_learning_rate: initial LR
    - coefficient_for_augmentation_loss: scales aux heads
    - weight_decay: initial/base weight decay (used by AdamW and scheduled by cosine)

    Returns:
    - best_model_file_name, last_model_file_name
    """
    try:
        from mc_sensitivity_test.runtime_profiler import get_profiler
        profiler = get_profiler(diagnostics_context)
    except Exception:
        profiler = None
    profile_round = diagnostics_context.get("round") if isinstance(diagnostics_context, dict) else ""
    speedup_variant = diagnostics_context.get("speedup_variant", None) if isinstance(diagnostics_context, dict) else None
    active_speedups = resolve_training_speedups(speedup_variant)
    detail_profile = bool(profiler is not None and isinstance(diagnostics_context, dict)
                          and diagnostics_context.get("detail_profile"))
    isolated_backward_diagnostics = bool(isinstance(diagnostics_context, dict)
                                         and diagnostics_context.get("isolated_backward_diagnostics"))

    lambda_l1 = 1e-3
    lambda_l2 = 1e-2

    # lambda_l1 = 1e-2
    # lambda_l2 = 1e-2

    if len(training_set) == 3:
        source_factor = np.sum(training_set[2]) / len(training_set[2])
        target_factor = (len(training_set[2]) - np.sum(training_set[2])) / len(training_set[2])
        temp = 0.7  # temperature to control smoothness
        # source_factor = np.exp(source_factor / temp)
        # target_factor = np.exp(target_factor / temp)
        source_factor = 1
        target_factor = 1

    else:
        source_factor = 1
        target_factor = 0

    # Define file paths for best and last model checkpoints
    best_model_file_name = os.path.join(working_directory, "models", f"{tag}_best.pt")
    last_model_file_name = os.path.join(working_directory, "models", f"{tag}_last.pt")

    os.makedirs(os.path.dirname(best_model_file_name), exist_ok=True)

    best_loss = float('inf')
    model = full_model['model']
    loss_fn = full_model['loss_fn']

    if isinstance(full_model['optimizer'], torch.optim.Optimizer):
        optimizer_type = full_model['optimizer'].__class__.__name__
    else:
        optimizer_type = full_model['optimizer'].__name__

    optimizer = optimizer_selection(optimizer_type, model=model, initial_learning_rate=initial_learning_rate,
                                    weight_decay=weight_decay)
    initial_weight_decay = next((pg.get("weight_decay", 0.0) for pg in optimizer.param_groups), 0.0)
    use_adamw = (optimizer.__class__.__name__.lower() == "adamw")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")  # Check if CUDA is available

    # Dummy input: [batch_size, time_steps, channels]
    # batch_size = 300
    # time_steps = 300
    # num_channels = 9
    # num_classes = 5

    # Model hyperparameters
    # embedding_dim = 9
    # token_dim = 300
    # channel_dim = 9
    # depth = 1
    # dropout = 0.1
    #
    # from self_mlp_model import MLPMixerTimeSeries
    # model = MLPMixerTimeSeries(
    #     num_tokens=time_steps,
    #     in_channels=num_channels,
    #     embedding_dim=embedding_dim,
    #     num_classes=num_classes,
    #     depth=depth,
    #     token_intermediate_dim=token_dim,
    #     channel_intermediate_dim=channel_dim,
    #     dropout=dropout
    # )
    model.to(device, non_blocking=True)
    regularization_params = None
    if "cached_regularization_params" in active_speedups or "per_parameter_regularization_reduce" in active_speedups:
        regularization_params = [p for p in model.parameters() if p.requires_grad]

    def sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Wrap it into a DataLoader
    if profiler is not None:
        _profile_start = time.perf_counter()
    loaded_training_set = data_loader(training_set, batch_size=batch_size, shuffle=True)
    loaded_validation_set = None
    if profiler is not None:
        profiler.add_event(
            "dataloader_construction",
            time.perf_counter() - _profile_start,
            round_index=profile_round,
            split="train",
            batch_size=loaded_training_set.batch_size,
            num_workers=loaded_training_set.num_workers,
            pin_memory=loaded_training_set.pin_memory,
            persistent_workers=loaded_training_set.persistent_workers,
            prefetch_factor=loaded_training_set.prefetch_factor,
            num_samples=len(loaded_training_set.dataset),
            num_batches=len(loaded_training_set),
        )
    # Separate valid callbacks and learning rate scheduler
    # training_schedule_callback = None
    valid_callbacks = []
    if use_adamw:
        # AdaTime-style cosine LR (epoch-based)
        training_schedule_callback = CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=max(1e-8, float(initial_learning_rate) * 0.1),
        )
        if validation_set is not None:
            if profiler is not None:
                _profile_start = time.perf_counter()
            loaded_validation_set = data_loader(validation_set, batch_size=10000, shuffle=(not use_adamw), num_workers=0)
            if profiler is not None:
                profiler.add_event(
                    "dataloader_construction",
                    time.perf_counter() - _profile_start,
                    round_index=profile_round,
                    split="validation",
                    batch_size=loaded_validation_set.batch_size,
                    num_workers=loaded_validation_set.num_workers,
                    pin_memory=loaded_validation_set.pin_memory,
                    persistent_workers=loaded_validation_set.persistent_workers,
                    prefetch_factor=loaded_validation_set.prefetch_factor,
                    num_samples=len(loaded_validation_set.dataset),
                    num_batches=len(loaded_validation_set),
                )


    else:
        # Original behavior for Adam/SGD
        training_schedule_callback = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
        if validation_set is not None:
            if profiler is not None:
                _profile_start = time.perf_counter()
            loaded_validation_set = data_loader(validation_set, batch_size=10000, shuffle=True, num_workers=0)
            if profiler is not None:
                profiler.add_event(
                    "dataloader_construction",
                    time.perf_counter() - _profile_start,
                    round_index=profile_round,
                    split="validation",
                    batch_size=loaded_validation_set.batch_size,
                    num_workers=loaded_validation_set.num_workers,
                    pin_memory=loaded_validation_set.pin_memory,
                    persistent_workers=loaded_validation_set.persistent_workers,
                    prefetch_factor=loaded_validation_set.prefetch_factor,
                    num_samples=len(loaded_validation_set.dataset),
                    num_batches=len(loaded_validation_set),
                )
        # training_schedule_callback = CosineAnnealingLR(optimizer, T_max=epochs,  eta_min=1)


    # for callback in callbacks:
    #     if isinstance(callback, optim.lr_scheduler.LambdaLR):
    #         training_schedule_callback = callback  # Store LambdaLR separately
    #
    #     else:
    #         valid_callbacks.append(callback)  # Keep only valid callbacks

    adam_step_index = 0
    for epoch in range(epochs):
        sync_cuda()
        epoch_start = time.perf_counter()
        avg_val_loss = 0
        avg_loss = 0
        profile_epoch = {
            "dataloader_wait_seconds": 0.0,
            "gpu_transfer_seconds": 0.0,
            "forward_seconds": 0.0,
            "loss_seconds": 0.0,
            "regularization_seconds": 0.0,
            "backward_seconds": 0.0,
            "zero_grad_seconds": 0.0,
            "optimizer_step_seconds": 0.0,
            "checkpoint_save_seconds": 0.0,
        }
        model.train()
        epoch_loss = 0
        # NEW: AdaTime cosine WD update at start of epoch (only meaningful for AdamW)
        if use_adamw and initial_weight_decay > 0:
            new_wd = _cosine_weight_decay(epoch, epochs, initial_weight_decay)
            for pg in optimizer.param_groups:
                pg["weight_decay"] = new_wd

        sync_cuda()
        training_start = time.perf_counter()
        _profile_batch_wait_start = time.perf_counter()
        for step, (x_train, y_train, datasets_flag_train) in enumerate(loaded_training_set, start=1):
            batch_detail = {
                "round": profile_round,
                "epoch": epoch + 1,
                "batch": step,
                "tag": tag,
                "experiment_type": experiment_type,
                "__batch_wall_start": time.perf_counter(),
            } if detail_profile else None
            deep_profile_this_batch = _selected_profile_batch(
                profile_round, epoch + 1, step, len(loaded_training_set), diagnostics_context
            )
            deep_metadata = {
                "round": profile_round,
                "epoch": epoch + 1,
                "batch": step,
                "tag": tag,
                "experiment_type": experiment_type,
                "optimizer_step_index": adam_step_index + 1,
                "optimizer_is_first_step": 1 if adam_step_index == 0 else 0,
                "optimizer_is_steady_state": 0 if adam_step_index == 0 else 1,
                "diagnostic_non_additive": False,
            }
            if profiler is not None:
                profile_epoch["dataloader_wait_seconds"] += time.perf_counter() - _profile_batch_wait_start
                profiler.sync_cuda()
                _profile_start = time.perf_counter()
            if isinstance(y_train, dict): # Ensures correct format for multi-task models
                y_train = {key: value.to(device, non_blocking=True) for key, value in y_train.items()}
            else:
                y_train = y_train.to(device, non_blocking=True)

            x_train= x_train.to(device, non_blocking=True)
            datasets_flag_train= datasets_flag_train.to(device, non_blocking=True)
            if profiler is not None:
                profiler.sync_cuda()
                profile_epoch["gpu_transfer_seconds"] += time.perf_counter() - _profile_start

            for callback in valid_callbacks:
                callback.on_train_batch_start(epoch, step)

            # Forward pass
            forward_detail = {} if detail_profile else None
            forward_hooks = _register_forward_detail_hooks(model, forward_detail) if detail_profile else []
            if profiler is not None:
                profiler.sync_cuda()
                _profile_start = time.perf_counter()
            outputs = model(x_train)
            if profiler is not None:
                profiler.sync_cuda()
                forward_total = time.perf_counter() - _profile_start
                profile_epoch["forward_seconds"] += forward_total
            else:
                forward_total = 0.0
            if detail_profile:
                _remove_hooks(forward_hooks)
                transform_head_keys = [key for key in forward_detail if key.startswith("forward_transform_head_")]
                if "forward_transform_heads_total" not in forward_detail:
                    forward_detail["forward_transform_heads_total"] = sum(forward_detail.get(key, 0.0) for key in transform_head_keys)
                known_forward = (
                    forward_detail.get("forward_core", 0.0)
                    + forward_detail.get("forward_transform_heads_total", 0.0)
                    + forward_detail.get("forward_har_head", 0.0)
                )
                forward_detail["forward_total"] = forward_total
                forward_detail["forward_orchestration_residual"] = max(0.0, forward_total - known_forward)
                if batch_detail is not None:
                    batch_detail.update(forward_detail)

            if profiler is not None:
                profiler.sync_cuda()
                _profile_start = time.perf_counter()
            loss_detail = {} if detail_profile else None
            loss_total_start = time.perf_counter() if detail_profile else None
            loss_part_start = time.perf_counter() if detail_profile else None
            source_mask_train = (datasets_flag_train == 0)
            target_mask_train = (datasets_flag_train == 1)
            if detail_profile:
                _profile_elapsed(loss_detail, "loss_mask", loss_part_start)
                loss_part_start = time.perf_counter()
            if "indexing" in active_speedups:
                source_index_train = source_mask_train.nonzero(as_tuple=False).squeeze(1)
                target_index_train = target_mask_train.nonzero(as_tuple=False).squeeze(1)
                source_count_train = int(source_index_train.numel())
                target_count_train = int(target_index_train.numel())
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_indexing", loss_part_start)
            elif "empty_side_skip" in active_speedups:
                source_count_train = int(source_mask_train.sum().item())
                target_count_train = int(target_mask_train.sum().item())
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_indexing", loss_part_start)
            else:
                source_count_train = None
                target_count_train = None
                if detail_profile:
                    _profile_add(loss_detail, "loss_indexing", 0.0)
            source_has_samples_train = True if source_count_train is None else source_count_train > 0
            target_has_samples_train = True if target_count_train is None else target_count_train > 0
            if batch_detail is not None:
                batch_detail["num_batch_samples"] = int(x_train.size(0))
                batch_detail["num_source_samples"] = int(source_mask_train.sum().item())
                batch_detail["num_target_samples"] = int(target_mask_train.sum().item())

            if isinstance(y_train, dict): # Ensures correct format for multi-task models
                source_loss = {}
                target_loss = {}
                transform_tasks = [task for task in y_train if task != "har"]
                use_selection_reuse = (
                    "selection_reuse" in active_speedups
                    or "selection_reuse_stacked_bce" in active_speedups
                )
                use_stacked_bce = (
                    "stacked_bce" in active_speedups
                    or "selection_reuse_stacked_bce" in active_speedups
                )
                source_transform_selected = None
                target_transform_selected = None
                if use_selection_reuse and transform_tasks:
                    if source_has_samples_train or "empty_side_skip" not in active_speedups:
                        source_transform_selected = _select_transform_tensors(
                            outputs,
                            y_train,
                            transform_tasks,
                            source_mask_train,
                            source_index_train if "indexing" in active_speedups else None,
                            "indexing" in active_speedups,
                        )
                    if target_has_samples_train or "empty_side_skip" not in active_speedups:
                        target_transform_selected = _select_transform_tensors(
                            outputs,
                            y_train,
                            transform_tasks,
                            target_mask_train,
                            target_index_train if "indexing" in active_speedups else None,
                            "indexing" in active_speedups,
                        )

                if use_stacked_bce:
                    zero_loss = next(iter(outputs.values())).new_zeros(()) if "zero_tensor" in active_speedups else torch.tensor(0.0, device=x_train.device)
                    if source_transform_selected is not None:
                        source_transform_loss = _transform_bce_losses_from_stacks(*source_transform_selected)
                    elif (source_has_samples_train or "empty_side_skip" not in active_speedups) and transform_tasks:
                        source_transform_loss = _stacked_transform_bce_loss(
                            outputs,
                            y_train,
                            transform_tasks,
                            lambda tensor: _select_by_side(
                                tensor, source_mask_train,
                                source_index_train if "indexing" in active_speedups else None,
                                "indexing" in active_speedups,
                            ),
                        )
                    else:
                        source_transform_loss = None
                    if target_transform_selected is not None:
                        target_transform_loss = _transform_bce_losses_from_stacks(*target_transform_selected)
                    elif (target_has_samples_train or "empty_side_skip" not in active_speedups) and transform_tasks:
                        target_transform_loss = _stacked_transform_bce_loss(
                            outputs,
                            y_train,
                            transform_tasks,
                            lambda tensor: _select_by_side(
                                tensor, target_mask_train,
                                target_index_train if "indexing" in active_speedups else None,
                                "indexing" in active_speedups,
                            ),
                        )
                    else:
                        target_transform_loss = None
                    for task_index, task in enumerate(transform_tasks):
                        source_loss[task] = (
                            source_transform_loss[task_index] * source_factor
                            if source_transform_loss is not None else zero_loss
                        )
                        target_loss[task] = (
                            target_transform_loss[task_index] * target_factor
                            if target_transform_loss is not None else zero_loss
                        )

                for task in y_train:
                    if use_stacked_bce and task != "har":
                        continue
                    output_task = outputs[task]
                    label_task = y_train[task]

                    if detail_profile:
                        selection_start = time.perf_counter()
                    if use_selection_reuse and task != "har" and source_transform_selected is not None:
                        task_index = transform_tasks.index(task)
                        output_source = source_transform_selected[0][:, task_index]
                        label_source = source_transform_selected[1][:, task_index]
                    elif "empty_side_skip" in active_speedups and not source_has_samples_train:
                        output_source = output_task[:0]
                        label_source = label_task[:0]
                    elif "indexing" in active_speedups:
                        output_source = output_task.index_select(0, source_index_train)
                        label_source = label_task.index_select(0, source_index_train)
                    else:
                        output_source = output_task[source_mask_train]
                        label_source = label_task[source_mask_train]
                    if detail_profile:
                        _profile_elapsed(loss_detail, "loss_source_selection", selection_start)
                        _profile_add(loss_detail, "loss_selection_total", loss_detail.get("loss_source_selection", 0.0) - (loss_detail.get("__source_selection_seen", 0.0)))
                        loss_detail["__source_selection_seen"] = loss_detail.get("loss_source_selection", 0.0)
                        selection_start = time.perf_counter()
                    if use_selection_reuse and task != "har" and target_transform_selected is not None:
                        task_index = transform_tasks.index(task)
                        output_target = target_transform_selected[0][:, task_index]
                        label_target = target_transform_selected[1][:, task_index]
                    elif "empty_side_skip" in active_speedups and not target_has_samples_train:
                        output_target = output_task[:0]
                        label_target = label_task[:0]
                    elif "indexing" in active_speedups:
                        output_target = output_task.index_select(0, target_index_train)
                        label_target = label_task.index_select(0, target_index_train)
                    else:
                        output_target = output_task[target_mask_train]
                        label_target = label_task[target_mask_train]
                    if detail_profile:
                        _profile_elapsed(loss_detail, "loss_target_selection", selection_start)
                        _profile_add(loss_detail, "loss_selection_total", loss_detail.get("loss_target_selection", 0.0) - (loss_detail.get("__target_selection_seen", 0.0)))
                        loss_detail["__target_selection_seen"] = loss_detail.get("loss_target_selection", 0.0)

                    if detail_profile:
                        zero_start = time.perf_counter()
                    zero_loss = _zero_like_loss(output_task, active_speedups)
                    loss_source_task = zero_loss
                    loss_target_task = zero_loss
                    if detail_profile:
                        _profile_elapsed(loss_detail, "loss_zero_empty", zero_start)

                    if ("empty_side_skip" not in active_speedups or source_has_samples_train) and output_source.size(0) > 0:
                        task_loss_start = time.perf_counter() if detail_profile else None
                        loss_source_task = loss_fn[task](
                            output_source if task == "har" else output_source.reshape(label_source.shape),
                            label_source.argmax(dim=-1).long() if task == "har" else label_source
                        )
                        if detail_profile:
                            if task == "har":
                                _profile_elapsed(loss_detail, "loss_har_ce", task_loss_start)
                            else:
                                key = "loss_transform_bce_" + _safe_detail_name(task)
                                _profile_elapsed(loss_detail, key, task_loss_start)
                                _profile_add(loss_detail, "loss_transform_bce_total", loss_detail.get(key, 0.0) - loss_detail.get("__" + key, 0.0))
                                loss_detail["__" + key] = loss_detail.get(key, 0.0)

                    if ("empty_side_skip" not in active_speedups or target_has_samples_train) and output_target.size(0) > 0:
                        task_loss_start = time.perf_counter() if detail_profile else None
                        loss_target_task = loss_fn[task](
                            output_target if task == "har" else output_target.reshape(label_target.shape),
                            label_target.argmax(dim=-1).long() if task == "har" else label_target
                        )
                        if detail_profile:
                            if task == "har":
                                _profile_elapsed(loss_detail, "loss_har_ce", task_loss_start)
                            else:
                                key = "loss_transform_bce_" + _safe_detail_name(task)
                                before = loss_detail.get(key, 0.0)
                                _profile_elapsed(loss_detail, key, task_loss_start)
                                _profile_add(loss_detail, "loss_transform_bce_total", loss_detail.get(key, 0.0) - before)

                    source_loss[task] = loss_source_task * source_factor
                    target_loss[task] = loss_target_task * target_factor

                # Backward pass
                zero_grad_start = time.perf_counter() if detail_profile else None
                zero_grad_profile_start = time.perf_counter() if profiler is not None else None
                if deep_profile_this_batch and profiler is not None:
                    zero_grad_elapsed = _profile_optimizer_zero_grad(
                        profiler, optimizer, "set_to_none" in active_speedups, deep_metadata
                    )
                else:
                    optimizer.zero_grad(set_to_none=("set_to_none" in active_speedups))
                    zero_grad_elapsed = None
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["zero_grad_seconds"] += (
                        zero_grad_elapsed
                        if zero_grad_elapsed is not None
                        else time.perf_counter() - zero_grad_profile_start
                    )
                if detail_profile:
                    if zero_grad_elapsed is None:
                        _profile_elapsed(loss_detail, "zero_grad", zero_grad_start)
                    else:
                        _profile_add(loss_detail, "zero_grad", zero_grad_elapsed)
                    source_agg_start = time.perf_counter()
                total_target_loss = (coefficient_for_augmentation_loss * sum(v for k, v in target_loss.items() if k != "har")
                               + target_loss.get("har", 0))
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_target_aggregation", source_agg_start)
                    source_agg_start = time.perf_counter()
                total_source_loss = (coefficient_for_augmentation_loss * sum(v for k, v in source_loss.items() if k != "har")
                               + source_loss.get("har", 0))
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_source_aggregation", source_agg_start)
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["loss_seconds"] += time.perf_counter() - _profile_start
                    _profile_start = time.perf_counter()
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_total", loss_total_start)
                # Add L1 and L2 regularization
                reg_total_start = time.perf_counter() if detail_profile else None
                if "per_parameter_regularization_reduce" in active_speedups:
                    reg_l1, reg_l2 = per_parameter_l1_l2_regularization_for_params(
                        regularization_params, model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    total_source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        total_source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                elif "cached_regularization_params" in active_speedups:
                    reg_l1, reg_l2 = combined_l1_l2_regularization_for_params(
                        regularization_params, model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    total_source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        total_source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                elif "regularization" in active_speedups:
                    reg_l1, reg_l2 = combined_l1_l2_regularization(
                        model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    total_source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        total_source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                else:
                    add_reg_start = time.perf_counter() if detail_profile else None
                    total_source_loss += l1_regularization(model, lambda_l1)
                    if not use_adamw or initial_weight_decay == 0.0:
                        total_source_loss += l2_regularization(model, lambda_l2)
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                if detail_profile:
                    _profile_elapsed(loss_detail, "reg_total", reg_total_start)
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["regularization_seconds"] += time.perf_counter() - _profile_start

                total_construct_start = time.perf_counter() if detail_profile else None
                total_loss = (total_source_loss + total_target_loss) / (source_factor + target_factor)
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_total_construct", total_construct_start)
            else:
                if detail_profile:
                    selection_start = time.perf_counter()
                if "empty_side_skip" in active_speedups and not source_has_samples_train:
                    output_source = outputs[:0]
                    label_source = y_train[:0]
                elif "indexing" in active_speedups:
                    output_source = outputs.index_select(0, source_index_train)
                    label_source = y_train.index_select(0, source_index_train)
                else:
                    output_source = outputs[source_mask_train]
                    label_source = y_train[source_mask_train]
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_source_selection", selection_start)
                    selection_start = time.perf_counter()
                if "empty_side_skip" in active_speedups and not target_has_samples_train:
                    output_target = outputs[:0]
                    label_target = y_train[:0]
                elif "indexing" in active_speedups:
                    output_target = outputs.index_select(0, target_index_train)
                    label_target = y_train.index_select(0, target_index_train)
                else:
                    output_target = outputs[target_mask_train]
                    label_target = y_train[target_mask_train]
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_target_selection", selection_start)
                    loss_detail["loss_selection_total"] = (
                        loss_detail.get("loss_source_selection", 0.0)
                        + loss_detail.get("loss_target_selection", 0.0)
                    )

                source_loss_start = time.perf_counter() if detail_profile else None
                if "zero_tensor" in active_speedups:
                    zero_loss = outputs.new_zeros(())
                    source_loss = source_factor * loss_fn(output_source, label_source) if output_source.size(0) > 0 else zero_loss
                    target_loss = target_factor * loss_fn(output_target, label_target) if output_target.size(0) > 0 else zero_loss
                else:
                    source_loss = source_factor * loss_fn(output_source, label_source) if output_source.size(0) > 0 else (
                                                            torch.tensor(0.0, device=output_target.device))
                    target_loss = target_factor * loss_fn(output_target, label_target) if output_target.size(0) > 0 else (
                                                            torch.tensor(0.0, device=output_target.device))
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_har_ce", source_loss_start)
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["loss_seconds"] += time.perf_counter() - _profile_start
                    _profile_start = time.perf_counter()
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_total", loss_total_start)
                # Add L1 and L2 regularization
                reg_total_start = time.perf_counter() if detail_profile else None
                if "per_parameter_regularization_reduce" in active_speedups:
                    reg_l1, reg_l2 = per_parameter_l1_l2_regularization_for_params(
                        regularization_params, model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                elif "cached_regularization_params" in active_speedups:
                    reg_l1, reg_l2 = combined_l1_l2_regularization_for_params(
                        regularization_params, model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                elif "regularization" in active_speedups:
                    reg_l1, reg_l2 = combined_l1_l2_regularization(
                        model, lambda_l1,
                        lambda_l2 if (not use_adamw or initial_weight_decay == 0.0) else 0.0,
                        loss_detail
                    )
                    add_reg_start = time.perf_counter() if detail_profile else None
                    source_loss += reg_l1
                    if not use_adamw or initial_weight_decay == 0.0:
                        source_loss += reg_l2
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                else:
                    add_reg_start = time.perf_counter() if detail_profile else None
                    source_loss += l1_regularization(model, lambda_l1)
                    if not use_adamw or initial_weight_decay == 0.0:
                        source_loss += l2_regularization(model, lambda_l2)
                    if detail_profile:
                        _profile_elapsed(loss_detail, "reg_add_to_loss", add_reg_start)
                if detail_profile:
                    _profile_elapsed(loss_detail, "reg_total", reg_total_start)
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["regularization_seconds"] += time.perf_counter() - _profile_start

                total_construct_start = time.perf_counter() if detail_profile else None
                total_loss = (source_loss + target_loss) / (source_factor + target_factor)
                if detail_profile:
                    _profile_elapsed(loss_detail, "loss_total_construct", total_construct_start)

                # Backward pass
                zero_grad_start = time.perf_counter() if detail_profile else None
                zero_grad_profile_start = time.perf_counter() if profiler is not None else None
                if deep_profile_this_batch and profiler is not None:
                    zero_grad_elapsed = _profile_optimizer_zero_grad(
                        profiler, optimizer, "set_to_none" in active_speedups, deep_metadata
                    )
                else:
                    optimizer.zero_grad(set_to_none=("set_to_none" in active_speedups))
                    zero_grad_elapsed = None
                if profiler is not None:
                    profiler.sync_cuda()
                    profile_epoch["zero_grad_seconds"] += (
                        zero_grad_elapsed
                        if zero_grad_elapsed is not None
                        else time.perf_counter() - zero_grad_profile_start
                    )
                if detail_profile:
                    if zero_grad_elapsed is None:
                        _profile_elapsed(loss_detail, "zero_grad", zero_grad_start)
                    else:
                        _profile_add(loss_detail, "zero_grad", zero_grad_elapsed)

            if profiler is not None:
                profiler.sync_cuda()
                _profile_start = time.perf_counter()
            if deep_profile_this_batch and profiler is not None:
                did_real_backward = False
                did_real_step = False
                backward_module_detail = {}
                backward_hooks = _register_backward_detail_hooks(model, backward_module_detail)
                try:
                    with torch.profiler.profile(
                        activities=_profiler_activities(),
                        record_shapes=True,
                        profile_memory=False,
                        with_stack=False,
                    ) as backward_profile:
                        total_loss.backward()
                        profiler.sync_cuda()
                    did_real_backward = True
                    backward_elapsed = time.perf_counter() - _profile_start
                    profile_epoch["backward_seconds"] += backward_elapsed
                    if batch_detail is not None:
                        batch_detail["backward_total"] = backward_elapsed
                    profiler.add_deep_backward_diagnostic({
                        **deep_metadata,
                        "phase": "backward",
                        "component": "backward_full",
                        "diagnostic_type": "full_backward_real_step",
                        "category": "backward_full",
                        "cpu_self_seconds": backward_elapsed,
                        "cuda_self_seconds": "",
                        "calls": 1,
                        "percent_of_backward": 100.0,
                        "non_additive": False,
                        "diagnostic_non_additive": False,
                    })
                    _record_deep_operator_summary(
                        profiler, backward_profile, deep_metadata, optimizer, "backward",
                        backward_seconds=backward_elapsed,
                    )

                    _profile_start = time.perf_counter()
                    optimizer_state_before = _optimizer_state_summary(optimizer)
                    with torch.profiler.profile(
                        activities=_profiler_activities(),
                        record_shapes=True,
                        profile_memory=False,
                        with_stack=False,
                    ) as optimizer_profile:
                        optimizer.step()
                        profiler.sync_cuda()
                    optimizer_elapsed = time.perf_counter() - _profile_start
                    profile_epoch["optimizer_step_seconds"] += optimizer_elapsed
                    if batch_detail is not None:
                        batch_detail["optimizer_step"] = optimizer_elapsed
                    did_real_step = True
                    _record_deep_operator_summary(
                        profiler, optimizer_profile, deep_metadata, optimizer, "optimizer_step",
                        optimizer_step_seconds=optimizer_elapsed,
                        optimizer_state_before=optimizer_state_before,
                        optimizer_state_after=_optimizer_state_summary(optimizer),
                    )
                    _remove_hooks(backward_hooks)
                    for key, seconds in backward_module_detail.items():
                        profiler.add_deep_backward_diagnostic({
                            **deep_metadata,
                            "phase": "backward",
                            "component": key,
                            "diagnostic_type": "module_backward_hook_real_step",
                            "category": key,
                            "cpu_self_seconds": float(seconds),
                            "cuda_self_seconds": "",
                            "calls": "",
                            "percent_of_backward": (float(seconds) / backward_elapsed * 100.0) if backward_elapsed else "",
                            "non_additive": True,
                            "diagnostic_non_additive": True,
                            "note": "Module hook timing is diagnostic and not additive with other backward categories.",
                        })
                    if isolated_backward_diagnostics:
                        _record_isolated_diagnostic_placeholder(profiler, deep_metadata)
                except Exception as exc:
                    _remove_hooks(backward_hooks)
                    profiler.add_deep_backward_diagnostic({
                        **deep_metadata,
                        "diagnostic_type": "torch_profiler_real_step",
                        "category": "error",
                        "non_additive": False,
                        "diagnostic_non_additive": False,
                        "note": str(exc),
                    })
                    if not did_real_backward:
                        total_loss.backward()
                        profiler.sync_cuda()
                        backward_elapsed = time.perf_counter() - _profile_start
                        profile_epoch["backward_seconds"] += backward_elapsed
                        if batch_detail is not None:
                            batch_detail["backward_total"] = backward_elapsed
                        _profile_start = time.perf_counter()
                    if not did_real_step:
                        optimizer.step()
                        profiler.sync_cuda()
                        optimizer_elapsed = time.perf_counter() - _profile_start
                        profile_epoch["optimizer_step_seconds"] += optimizer_elapsed
                        if batch_detail is not None:
                            batch_detail["optimizer_step"] = optimizer_elapsed
            else:
                total_loss.backward()
                if profiler is not None:
                    profiler.sync_cuda()
                    backward_elapsed = time.perf_counter() - _profile_start
                    profile_epoch["backward_seconds"] += backward_elapsed
                    if batch_detail is not None:
                        batch_detail["backward_total"] = backward_elapsed
                    _profile_start = time.perf_counter()
                optimizer.step()
                if profiler is not None:
                    profiler.sync_cuda()
                    optimizer_elapsed = time.perf_counter() - _profile_start
                    profile_epoch["optimizer_step_seconds"] += optimizer_elapsed
                    if batch_detail is not None:
                        batch_detail["optimizer_step"] = optimizer_elapsed
            adam_step_index += 1
            if batch_detail is not None:
                optimizer_defaults = getattr(optimizer, "defaults", {})
                batch_detail["optimizer_is_first_step"] = 1 if adam_step_index == 1 else 0
                batch_detail["optimizer_is_steady_state"] = 0 if adam_step_index == 1 else 1
                batch_detail["optimizer_foreach"] = optimizer_defaults.get("foreach", "")
                batch_detail["optimizer_fused"] = optimizer_defaults.get("fused", "")
                if loss_detail is not None:
                    clean_loss_detail = {
                        key: value for key, value in loss_detail.items()
                        if not key.startswith("__")
                    }
                    known_loss = sum(
                        float(value) for key, value in clean_loss_detail.items()
                        if key.startswith("loss_")
                        and key not in {"loss_total", "loss_python_residual"}
                        and not key.startswith("loss_transform_bce_")
                    )
                    known_loss += float(clean_loss_detail.get("loss_transform_bce_total", 0.0) or 0.0)
                    loss_total_value = float(clean_loss_detail.get("loss_total", 0.0) or 0.0)
                    clean_loss_detail["loss_python_residual"] = max(0.0, loss_total_value - known_loss)
                    batch_detail.update(clean_loss_detail)
                batch_detail["batch_training_seconds"] = time.perf_counter() - batch_detail.pop("__batch_wall_start")
                profiler.add_training_batch_detail(batch_detail)

            if isinstance(y_train, dict): # Ensures correct format for multi-task models
                if not isinstance(epoch_loss, dict):
                    epoch_loss =  {task: 0.0 for task in source_loss}
                for task in source_loss:
                    if "item_sync" in active_speedups:
                        epoch_loss[task] = (
                            epoch_loss[task]
                            + source_loss[task].detach()
                            + target_loss[task].detach()
                        )
                    else:
                        epoch_loss[task] += ((source_loss[task].item() if isinstance(source_loss, dict) else source_loss) +
                                             (target_loss[task].item() if isinstance(target_loss, dict) else target_loss))

            else:
                if "item_sync" in active_speedups:
                    epoch_loss = epoch_loss + total_loss.detach()
                else:
                    epoch_loss += total_loss.item()

            for callback in valid_callbacks:
                callback.on_train_batch_end(epoch, step, source_loss.item())
            _profile_batch_wait_start = time.perf_counter()
        sync_cuda()
        training_time_seconds = time.perf_counter() - training_start

        if isinstance(y_train, dict):  # Ensures correct format for multi-task models
            if not isinstance(avg_loss, dict):
                avg_loss = {task: 0.0 for task in source_loss}
            for task in source_loss:
                value = epoch_loss[task] / step
                avg_loss[task] += value.item() if "item_sync" in active_speedups else value
        else:
            avg_loss = (epoch_loss / step).item() if "item_sync" in active_speedups else epoch_loss / step

        validation_time_seconds = 0.0
        if loaded_validation_set is not None:
            model.eval()
            val_loss = 0
            epoch_loss = 0
            sync_cuda()
            validation_start = time.perf_counter()
            with torch.no_grad():
                for step, (x_val, y_val, datasets_flag_val) in enumerate(loaded_validation_set, start=1):
                    if isinstance(y_val, dict):  # Ensures correct format for multi-task models
                        y_val = {key: value.to(device, non_blocking=True) for key, value in y_val.items()}
                    else:
                        y_val = y_val.to(device, non_blocking=True)
                    x_val = x_val.to(device, non_blocking=True)
                    datasets_flag_val = datasets_flag_val.to(device, non_blocking=True)
                    outputs = model(x_val)

                    source_mask_val = (datasets_flag_val == 0)
                    target_mask_val = (datasets_flag_val == 1)
                    if "indexing" in active_speedups:
                        source_index_val = source_mask_val.nonzero(as_tuple=False).squeeze(1)
                        target_index_val = target_mask_val.nonzero(as_tuple=False).squeeze(1)

                    if isinstance(y_val, dict):  # Ensures correct format for multi-task models
                        source_loss_val = {}
                        target_loss_val = {}
                        if not isinstance(val_loss, dict):
                            val_loss = {task: 0.0 for task in source_loss}
                        for task in y_val:
                            output_task = outputs[task]
                            label_task = y_val[task]

                            if "indexing" in active_speedups:
                                output_source = output_task.index_select(0, source_index_val)
                                label_source = label_task.index_select(0, source_index_val)

                                output_target = output_task.index_select(0, target_index_val)
                                label_target = label_task.index_select(0, target_index_val)
                            else:
                                output_source = output_task[source_mask_val]
                                label_source = label_task[source_mask_val]

                                output_target = output_task[target_mask_val]
                                label_target = label_task[target_mask_val]

                            if "zero_tensor" in active_speedups:
                                zero_loss = output_task.new_zeros(())
                                loss_source_task = zero_loss
                                loss_target_task = zero_loss
                            else:
                                loss_source_task = torch.tensor(0.0, device=output_target.device)
                                loss_target_task = torch.tensor(0.0, device=output_target.device)

                            if output_source.size(0) > 0:
                                loss_source_task = loss_fn[task](
                                    output_source if task == "har" else output_source.reshape(label_source.shape),
                                    label_source.argmax(dim=-1).long() if task == "har" else label_source
                                )

                            if output_target.size(0) > 0:
                                loss_target_task = loss_fn[task](
                                    output_target if task == "har" else output_target.reshape(label_target.shape),
                                    label_target.argmax(dim=-1).long() if task == "har" else label_target
                                )

                            source_loss[task] = loss_source_task * source_factor
                            target_loss[task] = loss_target_task * target_factor

                        total_target_loss = (
                                    coefficient_for_augmentation_loss * sum(v for k, v in target_loss.items() if k != "har")
                                    + target_loss.get("har", 0))
                        total_source_loss = (
                                    coefficient_for_augmentation_loss * sum(v for k, v in source_loss.items() if k != "har")
                                    + source_loss.get("har", 0))

                        total_loss = (total_source_loss + total_target_loss) / (source_factor + target_factor)

                    else:
                        if "indexing" in active_speedups:
                            output_source = outputs.index_select(0, source_index_val)
                            label_source = y_val.index_select(0, source_index_val)
                            output_target = outputs.index_select(0, target_index_val)
                            label_target = y_val.index_select(0, target_index_val)
                        else:
                            output_source = outputs[source_mask_val]
                            label_source = y_val[source_mask_val]
                            output_target = outputs[target_mask_val]
                            label_target = y_val[target_mask_val]

                        if "zero_tensor" in active_speedups:
                            zero_loss = outputs.new_zeros(())
                            source_loss = source_factor * loss_fn(output_source, label_source) if output_source.size(
                                0) > 0 else zero_loss
                            target_loss = target_factor * loss_fn(output_target, label_target) if output_target.size(
                                0) > 0 else zero_loss
                        else:
                            source_loss = source_factor * loss_fn(output_source, label_source) if output_source.size(
                                0) > 0 else (torch.tensor(0.0, device=output_target.device))
                            target_loss = target_factor * loss_fn(output_target, label_target) if output_target.size(
                                0) > 0 else (torch.tensor(0.0, device=output_target.device))

                        total_loss = (source_loss + target_loss) / (source_factor + target_factor)

                    if isinstance(y_val, dict):  # Ensures correct format for multi-task models
                        if not isinstance(epoch_loss, dict):
                            epoch_loss = {task: 0.0 for task in source_loss}
                        for task in source_loss:
                            epoch_loss[task] += ((source_loss[task].item() if isinstance(source_loss,
                                                                                         dict) else source_loss) +
                                                 (target_loss[task].item() if isinstance(target_loss,
                                                                                         dict) else target_loss))

                    else:
                        epoch_loss += total_loss.item()

            if isinstance(y_val, dict):  # Ensures correct format for multi-task models
                if not isinstance(avg_val_loss, dict):
                    avg_val_loss = {task: 0.0 for task in epoch_loss}
                for task in epoch_loss:
                    avg_val_loss[task] += epoch_loss[task] / step
            else:
                avg_val_loss = epoch_loss / step
            sync_cuda()
            validation_time_seconds = time.perf_counter() - validation_start

            # Save the best model based on validation loss
            if isinstance(avg_val_loss, dict):
                if abs(avg_val_loss.get("har", 0)) < abs(best_loss):
                    best_loss = avg_val_loss.get("har", 0)
                    if profiler is not None:
                        profiler.sync_cuda()
                        _profile_start = time.perf_counter()
                    torch.save(model.state_dict(), best_model_file_name)
                    if profiler is not None:
                        profiler.sync_cuda()
                        profile_epoch["checkpoint_save_seconds"] += time.perf_counter() - _profile_start

            else:
                if abs(avg_val_loss) < abs(best_loss):
                    best_loss = avg_val_loss
                    if profiler is not None:
                        profiler.sync_cuda()
                        _profile_start = time.perf_counter()
                    torch.save(model.state_dict(), best_model_file_name)
                    if profiler is not None:
                        profiler.sync_cuda()
                        profile_epoch["checkpoint_save_seconds"] += time.perf_counter() - _profile_start

        # valid_callbacks at the end of the epoch
        for callback in valid_callbacks:
            callback.on_epoch_end(epoch)

        if verbose:
            print(
                f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_loss}, "
                f"Validation Loss: {avg_val_loss if loaded_validation_set else 'N/A'},  "
                f"LR: {training_schedule_callback.get_last_lr()[0]}")
        """
        # After validation loss is calculated
        if isinstance(avg_val_loss, dict):  # Ensures correct format for multi-task models
            training_schedule_callback.step(avg_val_loss['har'])
        else:
            training_schedule_callback.step(avg_val_loss)
        """
        # ---- scheduler step ----
        if isinstance(training_schedule_callback, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # Plateau requires a metric; prefer validation loss if available
            if loaded_validation_set is not None:
                metric = (avg_val_loss.get("har", 0) if isinstance(avg_val_loss, dict) else avg_val_loss)
                training_schedule_callback.step(metric)
            else:
                # fallback: step on training loss if you ran without validation this epoch
                metric = (avg_loss.get("har", 0) if isinstance(avg_loss, dict) else avg_loss)
                training_schedule_callback.step(metric)
        else:
            # CosineAnnealingLR and other epoch-based schedulers: step without metric
            training_schedule_callback.step()

        # Consistency evaluation at the end of each epoch
        if consistency_evaluation:
            prediction_callback = PredictionCallback(
                dataset={
                    "training_set": loaded_training_set,
                    "validation_set": loaded_validation_set,
                    "test_set": test_set,
                    "unlabelled_set": unlabelled_set
                },
                file_path=os.path.join(working_directory, "pred", tag, experiment_type),
                device=device
            )
            prediction_callback.predict_on_end(None, model, epoch, batch_size)  # Trigger consistency evaluation

        sync_cuda()
        total_epoch_time_seconds = time.perf_counter() - epoch_start
        if diagnostics_context is not None:
            try:
                from mc_sensitivity_test import sensitivity_io
                sensitivity_io.save_epoch_timing(diagnostics_context, {
                    "epoch": epoch + 1,
                    "training_time_seconds": training_time_seconds,
                    "validation_time_seconds": validation_time_seconds,
                    "mc_scoring_time_seconds": 0.0,
                    "total_epoch_time_seconds": total_epoch_time_seconds,
                })
                diagnostics_context.setdefault("totals", {}).setdefault("training", 0.0)
                diagnostics_context.setdefault("totals", {}).setdefault("validation", 0.0)
                diagnostics_context["totals"]["training"] += training_time_seconds
                diagnostics_context["totals"]["validation"] += validation_time_seconds
            except Exception as exc:
                print(f"WARNING: failed to save epoch timing diagnostics: {exc}")
        if profiler is not None:
            profiler.add_training_components({
                "round": profile_round,
                "epoch": epoch + 1,
                "tag": tag,
                "experiment_type": experiment_type,
                "num_train_samples": len(loaded_training_set.dataset),
                "num_validation_samples": len(loaded_validation_set.dataset) if loaded_validation_set is not None else 0,
                "num_train_batches": len(loaded_training_set),
                "num_validation_batches": len(loaded_validation_set) if loaded_validation_set is not None else 0,
                "validation_seconds": validation_time_seconds,
                "training_time_seconds": training_time_seconds,
                "total_epoch_time_seconds": total_epoch_time_seconds,
                "training_loss": _loss_to_plain(avg_loss),
                "validation_loss": _loss_to_plain(avg_val_loss) if loaded_validation_set else "",
                **profile_epoch,
            })
            profiler.add_epoch({
                "round": profile_round,
                "epoch": epoch + 1,
                "tag": tag,
                "experiment_type": experiment_type,
                "training_time_seconds": training_time_seconds,
                "validation_time_seconds": validation_time_seconds,
                "checkpoint_save_seconds": profile_epoch["checkpoint_save_seconds"],
                "total_epoch_time_seconds": total_epoch_time_seconds,
                "training_loss": _loss_to_plain(avg_loss),
                "validation_loss": _loss_to_plain(avg_val_loss) if loaded_validation_set else "",
            })

    if consistency_evaluation:
        compute_consistency(os.path.join(working_directory, "pred", tag, experiment_type))

    # Save the last model checkpoint
    if profiler is not None:
        profiler.sync_cuda()
        _profile_start = time.perf_counter()
    torch.save(model.state_dict(), last_model_file_name)
    if profiler is not None:
        profiler.sync_cuda()
        profiler.add_event("checkpoint_save_last", time.perf_counter() - _profile_start, round_index=profile_round)

    return best_model_file_name, last_model_file_name

def torch_model_predict(model, data, batch_size, shuffle=False, data_type="", testing_consistency_evaluation=False,
                        mc_consistency_evaluation=False, P=None, H=None,
                        mc_dropout_rate=0.5, mc_num_passes=100):
    """
    Predicts using a PyTorch model with data split into batches.

    Parameters:
    - model (torch.nn.Module): The PyTorch model to use for prediction.
    - data (numpy.ndarray): Input data for prediction.
    - batch_size (int): Batch size for prediction.

    Returns:
    - numpy.ndarray: Model predictions as a NumPy array.
    """
    if not isinstance(data, DataLoader):
        if data_type == "unlabelled_set":
            # batch_size = len(data['train'][0])
            # batch_size =  10000
            data = data_loader(data['train'], batch_size=10000, shuffle=shuffle, num_workers=0)
        else:
            # batch_size = len(data[0])
            # batch_size =  10000
            data = data_loader(data, batch_size=10000, shuffle=shuffle, num_workers=0)

    if isinstance(model, dict):
        model = model['model']

    # Backward compatible aliases: existing callers may still pass P/H.
    if P is not None:
        mc_dropout_rate = P
    if H is not None:
        mc_num_passes = H

    model.eval()
    device = next(model.parameters()).device
    # predictions = {} if hasattr(model, "task_heads") else []  # Dict for multi-task, list for single-task
    predictions = []
    all_outputs_stochastic = []
    std_stochastics = []
    with torch.no_grad():
        for step, (x, y, datasets_flag) in enumerate(data, start=1):
            x = x.to(device, non_blocking=True)
            if testing_consistency_evaluation or mc_consistency_evaluation:
                # enable_dropout(model)
                # for p in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]:
                for p in [mc_dropout_rate]:

                    for h in range(mc_num_passes):
                        enable_dropout(model, dropout=p)
                        outputs = model(x)  # [Batch, num of classes]

                        if isinstance(outputs, dict):
                            outputs = torch.nn.functional.softmax(outputs.get("har", 0), dim=-1)
                        else:
                            outputs = torch.nn.functional.softmax(outputs, dim=-1)

                        if h == 0:
                            outputs_stochastic = outputs

                            if isinstance(outputs, dict):
                                outputs_stochastic = outputs_stochastic.get("har", 0).unsqueeze(0)
                            else:
                                outputs_stochastic = outputs_stochastic.unsqueeze(0)
                        else:
                            if isinstance(outputs, dict):
                                outputs_stochastic = torch.cat((outputs_stochastic, outputs.get("har", 0).unsqueeze(0)), dim=0)
                            else:
                                outputs_stochastic = torch.cat((outputs_stochastic, outputs.unsqueeze(0)), dim=0)
                            # outputs_stochastic = torch.cat((outputs_stochastic, x.unsqueeze(0)), dim=0)
                mean_stochastic = torch.mean(outputs_stochastic, axis = 0) #[Batch, num of classes]
                std_stochastic = torch.std(outputs_stochastic, axis=0) #[Batch, num of classes]
                std_stochastics.append(std_stochastic.cpu().numpy())
                # we sort the stf and select the samples with the smallest (% proportion of the best) std
                outputs = mean_stochastic # [Batch, num of classes]
                predictions.append(outputs.cpu().numpy())
                all_outputs_stochastic.append(outputs_stochastic.cpu().numpy())

            else:
                outputs = model(x) # [Batch, num of classes]

                if isinstance(outputs, dict):
                    predictions.append(torch.nn.functional.softmax(outputs.get("har", 0), dim=-1).cpu().numpy())
                    # predictions.append(outputs['har'].cpu().numpy())
                else:
                    predictions.append(torch.nn.functional.softmax(outputs, dim=-1).cpu().numpy())
                    # predictions.append(outputs.cpu().numpy())

            # if isinstance(outputs, dict):  # Multi-task learning (outputs as dictionary)
            #     for task, task_output in outputs.items():
            #         task_output = task_output.cpu().numpy()  # Convert to NumPy
            #         if task not in predictions:
            #             predictions[task] = [task_output]  # Initialize list for each task
            #         else:
            #             predictions[task].append(task_output)
            # else:  # Single-task learning
            #     predictions.append(outputs.cpu().numpy())

    # Concatenate predictions
    if isinstance(predictions, dict):  # Multi-task: Stack each task separately
        predictions = {task: np.concatenate(task_preds, axis=0) for task, task_preds in predictions.items()}
        all_outputs_stochastic = {task: np.concatenate(task_preds, axis=0) for task, task_preds in all_outputs_stochastic.items()}
    else:  # Single-task: Just concatenate normally
        predictions = np.concatenate(predictions, axis=0)
        if predictions.ndim == 3:
            predictions = predictions.squeeze(1)

    if testing_consistency_evaluation or mc_consistency_evaluation:
        return predictions, np.concatenate(std_stochastics), np.concatenate(all_outputs_stochastic, axis=1)
    else:
        return predictions
