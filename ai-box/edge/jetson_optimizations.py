from __future__ import annotations

import logging
import platform
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def is_jetson() -> bool:
    if platform.machine() not in ("aarch64", "armv8l"):
        return False
    return Path("/etc/nv_tegra_release").exists()


def apply_torch_optimizations(use_fp16: bool = True) -> None:
    if not torch:
        return
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        if use_fp16:
            torch.set_float32_matmul_precision("high")


def set_max_performance() -> bool:
    """Set Jetson MAXN power mode and lock clocks; returns False on non-Jetson or failure."""
    if not is_jetson():
        return False
    try:
        subprocess.run(["sudo", "nvpmodel", "-m", "0"], check=True, capture_output=True, timeout=10)
        subprocess.run(["sudo", "jetson_clocks"], check=True, capture_output=True, timeout=10)
        logger.info("Jetson performance mode enabled (MAXN + jetson_clocks)")
        return True
    except Exception as exc:  # pragma: no cover
        logger.warning("Unable to apply Jetson max-performance mode: %s", exc)
        return False


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:
        return False


def resolve_trt_engine_path(model_path: str | Path) -> Path | None:
    engine = Path(model_path).with_suffix(".engine")
    return engine if engine.exists() else None
