# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

from __future__ import annotations

import csv
import json
import platform
import statistics
import time
from pathlib import Path


class RuntimeProfiler:
    def __init__(self, output_dir: str | Path, run_id: str):
        self.output_dir = Path(output_dir)
        self.run_id = run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = time.perf_counter()
        self.rounds = []
        self.epochs = []
        self.training_components = []
        self.training_batch_details = []
        self.deep_operator_summary = []
        self.deep_backward_diagnostics = []
        self.deep_optimizer_summary = []
        self.augmentations = []
        self.events = []
        self.print_epoch_progress = False

    def sync_cuda(self) -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass

    def cuda_memory(self) -> dict:
        try:
            import torch
            if torch.cuda.is_available():
                return {
                    "cuda_memory_allocated": int(torch.cuda.memory_allocated()),
                    "cuda_memory_reserved": int(torch.cuda.memory_reserved()),
                    "cuda_max_memory_allocated": int(torch.cuda.max_memory_allocated()),
                }
        except Exception:
            pass
        return {
            "cuda_memory_allocated": 0,
            "cuda_memory_reserved": 0,
            "cuda_max_memory_allocated": 0,
        }

    def add_event(self, name: str, seconds: float, round_index=None, **extra) -> None:
        row = {
            "run_id": self.run_id,
            "round": "" if round_index is None else round_index,
            "name": name,
            "seconds": float(seconds),
            **self.cuda_memory(),
            **extra,
        }
        self.events.append(row)

    def add_round(self, row: dict) -> None:
        self.rounds.append({"run_id": self.run_id, **row, **self.cuda_memory()})

    def add_epoch(self, row: dict) -> None:
        self.epochs.append({"run_id": self.run_id, **row, **self.cuda_memory()})

    def add_training_components(self, row: dict) -> None:
        row = {"run_id": self.run_id, **row, **self.cuda_memory()}
        self.training_components.append(row)
        if self.print_epoch_progress:
            print(
                f"[PROFILE] round={row.get('round')} epoch={row.get('epoch')} "
                f"train={float(row.get('training_time_seconds', 0.0)):.3f}s"
            )
            print(f"[PROFILE]   loader={float(row.get('dataloader_wait_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   transfer={float(row.get('gpu_transfer_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   forward={float(row.get('forward_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   loss={float(row.get('loss_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   regularization={float(row.get('regularization_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   backward={float(row.get('backward_seconds', 0.0)):.3f}s")
            print(f"[PROFILE]   optimizer={float(row.get('optimizer_step_seconds', 0.0)):.3f}s")

    def add_augmentation(self, row: dict) -> None:
        self.augmentations.append({"run_id": self.run_id, **row})

    def add_training_batch_detail(self, row: dict) -> None:
        self.training_batch_details.append({"run_id": self.run_id, **row, **self.cuda_memory()})

    def add_deep_operator_rows(self, rows: list[dict]) -> None:
        for row in rows:
            self.deep_operator_summary.append({"run_id": self.run_id, **row})

    def add_deep_backward_diagnostic(self, row: dict) -> None:
        self.deep_backward_diagnostics.append({"run_id": self.run_id, **row})

    def add_deep_optimizer_summary(self, row: dict) -> None:
        self.deep_optimizer_summary.append({"run_id": self.run_id, **row})

    def _write_csv(self, path: Path, rows: list[dict]) -> None:
        if not rows:
            path.write_text("")
            return
        columns = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def system_info(self) -> dict:
        info = {
            "run_id": self.run_id,
            "platform": platform.platform(),
            "python": platform.python_version(),
        }
        try:
            import torch
            info.update({
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            })
        except Exception as exc:
            info["torch_error"] = str(exc)
        return info

    def summary(self) -> dict:
        total_runtime = time.perf_counter() - self.started_at
        total_training = sum(float(r.get("training_time_seconds", 0) or 0) for r in self.rounds)
        totals = {
            "total_runtime": total_runtime,
            "total_training": total_training,
            "total_validation": sum(float(r.get("validation_time_seconds", 0) or 0) for r in self.rounds),
            "total_mc_scoring": sum(float(r.get("mc_scoring_time_seconds", 0) or 0) for r in self.rounds),
            "total_augmentation": sum(float(r.get("total_seconds", 0) or 0) for r in self.augmentations),
            "total_dataloader_wait": sum(float(r.get("dataloader_wait_seconds", 0) or 0) for r in self.training_components),
            "total_gpu_transfer": sum(float(r.get("gpu_transfer_seconds", 0) or 0) for r in self.training_components),
            "total_forward": sum(float(r.get("forward_seconds", 0) or 0) for r in self.training_components),
            "total_loss": sum(float(r.get("loss_seconds", 0) or 0) for r in self.training_components),
            "total_regularization": sum(float(r.get("regularization_seconds", 0) or 0) for r in self.training_components),
            "total_backward": sum(float(r.get("backward_seconds", 0) or 0) for r in self.training_components),
            "total_optimizer_step": sum(float(r.get("optimizer_step_seconds", 0) or 0) for r in self.training_components),
            "total_checkpoint_io": sum(float(r.get("checkpoint_io_seconds", 0) or 0) for r in self.rounds)
            + sum(float(r.get("checkpoint_save_seconds", 0) or 0) for r in self.epochs),
            "total_evaluation": sum(float(r.get("evaluation_time_seconds", 0) or 0) for r in self.rounds),
        }
        percentages = {
            key + "_percent_of_training": ((value / total_training) * 100.0 if total_training > 0 else 0.0)
            for key, value in totals.items()
            if key not in {"total_runtime", "total_training"}
        }
        component_names = {
            "total_dataloader_wait": "dataloader_wait",
            "total_gpu_transfer": "gpu_transfer",
            "total_forward": "forward",
            "total_loss": "loss",
            "total_regularization": "regularization",
            "total_backward": "backward",
            "total_optimizer_step": "optimizer_step",
            "total_validation": "validation",
            "total_checkpoint_io": "checkpoint_io",
            "total_augmentation": "augmentation",
            "total_mc_scoring": "mc_scoring",
            "total_evaluation": "evaluation",
        }
        bottlenecks = [
            {
                "component": component_names.get(key, key),
                "seconds": value,
                "percent": percentages.get(key + "_percent_of_training", 0.0),
            }
            for key, value in totals.items()
            if key in component_names
        ]
        bottlenecks.sort(key=lambda item: item["seconds"], reverse=True)
        return {**totals, **percentages, "top_bottlenecks": bottlenecks}

    def detailed_summary(self) -> dict:
        total_training = sum(float(r.get("training_time_seconds", 0) or 0) for r in self.training_components)
        parent_fields = {
            "forward": "forward_total",
            "loss": "loss_total",
            "regularization": "reg_total",
            "backward": "backward_total",
            "optimizer": "optimizer_step",
        }
        excluded = {
            "run_id", "round", "epoch", "batch", "tag", "experiment_type",
            "num_batch_samples", "num_source_samples", "num_target_samples",
        }
        component_totals = {}
        for row in self.training_batch_details:
            for key, value in row.items():
                if key in excluded:
                    continue
                if not (key == "zero_grad" or key == "optimizer_step" or key == "batch_training_seconds"
                        or key.startswith(("forward_", "loss_", "reg_", "backward_"))):
                    continue
                try:
                    numeric = float(value)
                except Exception:
                    continue
                component_totals[key] = component_totals.get(key, 0.0) + numeric

        detailed_components = []
        optimizer_parent_seconds = component_totals.get("optimizer_step", 0.0) + component_totals.get("zero_grad", 0.0)
        for key, seconds in component_totals.items():
            parent = ""
            parent_seconds = None
            if key == "zero_grad":
                parent = "optimizer"
                parent_seconds = optimizer_parent_seconds
            for parent_name, parent_key in parent_fields.items():
                if parent:
                    break
                if key.startswith(parent_name) or key == parent_key:
                    parent = parent_name
                    parent_seconds = component_totals.get(parent_key)
                    break
            detailed_components.append({
                "component": key,
                "parent_component": parent,
                "seconds": seconds,
                "percent_of_training": (seconds / total_training * 100.0) if total_training else 0.0,
                "percent_of_parent": (seconds / parent_seconds * 100.0) if parent_seconds else 0.0,
            })
        detailed_components.sort(key=lambda item: item["seconds"], reverse=True)

        round_groups = {}
        epoch_groups = {}
        for row in self.training_batch_details:
            round_groups.setdefault(row.get("round", ""), []).append(row)
            epoch_groups.setdefault((row.get("round", ""), row.get("epoch", "")), []).append(row)

        def summarize_group(rows: list[dict], extra: dict) -> dict:
            summary = {"run_id": self.run_id, **extra, "profiled_batches": len(rows)}
            for key in component_totals:
                values = []
                for row in rows:
                    try:
                        values.append(float(row.get(key, 0.0) or 0.0))
                    except Exception:
                        pass
                total = sum(values)
                summary[key + "_sum"] = total
                summary[key + "_mean"] = statistics.mean(values) if values else 0.0
                summary[key + "_percent_of_training"] = (total / total_training * 100.0) if total_training else 0.0
            return summary

        round_summaries = []
        for round_index, rows in round_groups.items():
            round_summaries.append(summarize_group(rows, {"round": round_index}))
        epoch_summaries = []
        for (round_index, epoch), rows in epoch_groups.items():
            epoch_summaries.append(summarize_group(rows, {"round": round_index, "epoch": epoch}))
        return {
            "run_id": self.run_id,
            "profiled_batches": len(self.training_batch_details),
            "total_training_seconds": total_training,
            "top_detailed_bottlenecks": detailed_components[:30],
            "detailed_components": detailed_components,
            "epoch_summaries": epoch_summaries,
            "round_summaries": round_summaries,
            "deep_profiled_batches": len({
                (row.get("round"), row.get("epoch"), row.get("batch"))
                for row in self.deep_operator_summary
            }),
        }

    def write_outputs(self) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_csv(self.output_dir / "profile_rounds.csv", self.rounds)
        self._write_csv(self.output_dir / "profile_epochs.csv", self.epochs)
        self._write_csv(self.output_dir / "profile_training_components.csv", self.training_components)
        self._write_csv(self.output_dir / "profile_training_batch_details.csv", self.training_batch_details)
        detailed = self.detailed_summary()
        self._write_csv(self.output_dir / "profile_epoch_detailed_components.csv", detailed["epoch_summaries"])
        self._write_csv(self.output_dir / "profile_round_detailed_components.csv", detailed["round_summaries"])
        self._write_csv(self.output_dir / "profile_deep_operator_summary.csv", self.deep_operator_summary)
        self._write_csv(self.output_dir / "profile_deep_backward_diagnostics.csv", self.deep_backward_diagnostics)
        self._write_csv(self.output_dir / "profile_deep_optimizer_summary.csv", self.deep_optimizer_summary)
        self._write_csv(self.output_dir / "profile_augmentation.csv", self.augmentations)
        self._write_csv(self.output_dir / "round_timing_profile.csv", self.rounds)
        self._write_csv(self.output_dir / "training_component_timing.csv", self.training_components)
        (self.output_dir / "profile_system.json").write_text(json.dumps(self.system_info(), indent=2))
        summary = self.summary()
        (self.output_dir / "profile_summary.json").write_text(json.dumps(summary, indent=2))
        (self.output_dir / "profile_detailed_summary.json").write_text(json.dumps(detailed, indent=2))
        return summary


def get_profiler(ctx):
    if isinstance(ctx, dict):
        return ctx.get("profiler")
    return None
