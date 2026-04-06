from __future__ import annotations

import platform
from dataclasses import dataclass
from pathlib import Path

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    import pynvml as _pynvml  # type: ignore
    _pynvml.nvmlInit()
    _PYNVML_AVAILABLE = True
except Exception:  # pragma: no cover
    _pynvml = None  # type: ignore
    _PYNVML_AVAILABLE = False


@dataclass
class DeviceInfo:
    device: str
    cuda_available: bool
    name: str
    is_jetson: bool = False
    total_memory_mb: float = 0.0


class GPUManager:
    def __init__(self, preferred_device: str = "cuda") -> None:
        self.preferred_device = preferred_device

    @staticmethod
    def _is_jetson() -> bool:
        if platform.machine() not in ("aarch64", "armv8l"):
            return False
        try:
            return Path("/etc/nv_tegra_release").exists()
        except Exception:
            return False

    def device_info(self) -> DeviceInfo:
        cuda_available = bool(torch and torch.cuda.is_available())
        is_jetson = self._is_jetson()
        if self.preferred_device == "cuda" and cuda_available:
            props = torch.cuda.get_device_properties(0)
            name = torch.cuda.get_device_name(0)
            total_mb = props.total_memory / (1024 ** 2)
            return DeviceInfo(
                device="cuda",
                cuda_available=True,
                name=name,
                is_jetson=is_jetson,
                total_memory_mb=round(total_mb, 1),
            )
        return DeviceInfo(device="cpu", cuda_available=False, name="CPU", is_jetson=is_jetson)

    def gpu_usage_percent(self) -> float:
        if not (torch and torch.cuda.is_available()):
            return 0.0
        # Prefer pynvml — gives real SM utilisation rather than a memory proxy
        if _PYNVML_AVAILABLE and _pynvml is not None:
            try:
                handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
                util = _pynvml.nvmlDeviceGetUtilizationRates(handle)
                return float(util.gpu)
            except Exception:
                pass
        # Fallback: memory-allocated ratio
        used = torch.cuda.memory_allocated(0)
        total = torch.cuda.get_device_properties(0).total_memory
        return float(100.0 * used / max(total, 1))
