"""System diagnostics, parameter budget check (<= 4B), and latency/memory profiler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter
from typing import Any, Mapping

MAX_PIPELINE_PARAMS = 4_000_000_000  # CS419 hard limit: 4B parameters


def count_parameters(model: Any) -> int:
    """Count total parameters of a PyTorch nn.Module (or wrapper with .model)."""
    import torch.nn as nn

    target = model
    if not isinstance(target, nn.Module) and hasattr(model, "model"):
        target = model.model
    if not isinstance(target, nn.Module):
        return 0
    return sum(p.numel() for p in target.parameters())


def check_parameter_budget(
    models: Mapping[str, Any],
    max_params: int = MAX_PIPELINE_PARAMS,
    *,
    enforce: bool = True,
) -> dict[str, int]:
    """Return per-model and total parameter counts; optionally enforce <= 4B limit."""
    breakdown: dict[str, int] = {}
    total = 0
    for name, mod in models.items():
        if mod is None:
            continue
        n = count_parameters(mod)
        breakdown[name] = n
        total += n
    breakdown["total"] = total
    if enforce and total > max_params:
        raise ValueError(
            f"Total pipeline parameters ({total:,}) exceed CS419 limit ({max_params:,})"
        )
    return breakdown


@dataclass(frozen=True)
class ProfileReport:
    """Diagnostics snapshot for the CS419 technical report."""

    num_queries: int
    total_time_s: float
    avg_latency_ms: float
    peak_ram_mb: float
    peak_vram_mb: float
    parameter_counts: dict[str, int]
    hardware: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


class SystemProfiler:
    """Context manager to measure wall time, peak RAM, and peak CUDA VRAM."""

    def __init__(self, models: Mapping[str, Any] | None = None):
        self.models = dict(models or {})
        self._start_time = 0.0
        self._end_time = 0.0
        self._peak_vram_mb = 0.0

    def __enter__(self) -> "SystemProfiler":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._start_time = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._end_time = perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                self._peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        except Exception:
            self._peak_vram_mb = 0.0

    def build_report(self, num_queries: int, *, enforce_budget: bool = True) -> ProfileReport:
        elapsed = max(0.0, self._end_time - self._start_time)
        avg_ms = (elapsed * 1000.0 / num_queries) if num_queries > 0 else 0.0
        # ru_maxrss is in KiB on Linux
        peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        param_counts = check_parameter_budget(self.models, enforce=enforce_budget)
        return ProfileReport(
            num_queries=num_queries,
            total_time_s=round(elapsed, 4),
            avg_latency_ms=round(avg_ms, 3),
            peak_ram_mb=round(peak_ram_mb, 2),
            peak_vram_mb=round(self._peak_vram_mb, 2),
            parameter_counts=param_counts,
            hardware=_collect_hardware_info(),
        )


def _collect_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info
