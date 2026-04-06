from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None

# jtop — jetson-stats, only present on Jetson hardware
try:
    from jtop import jtop as _JtopCls  # type: ignore
    _JTOP_AVAILABLE = True
except Exception:  # pragma: no cover
    _JtopCls = None
    _JTOP_AVAILABLE = False

# pynvml — NVIDIA Management Library, works on desktop CUDA GPUs
try:
    import pynvml as _pynvml  # type: ignore
    _pynvml.nvmlInit()
    _PYNVML_AVAILABLE = True
except Exception:  # pragma: no cover
    _pynvml = None  # type: ignore
    _PYNVML_AVAILABLE = False

try:
    import torch as _torch
except Exception:  # pragma: no cover
    _torch = None


@dataclass
class DeviceStats:
    cpu_percent: float
    mem_percent: float
    gpu_percent: float = 0.0
    gpu_mem_percent: float = 0.0
    gpu_temp_c: float = 0.0
    cpu_temp_c: float = 0.0
    power_mw: float = 0.0


class DeviceMonitor:
    """
    Cross-platform device statistics sampler.

    * On Jetson: uses ``jtop`` (jetson-stats) for GPU %, temperature, and power.
    * On desktop CUDA: uses ``pynvml`` for GPU utilisation and temperature;
      falls back to PyTorch memory-allocated ratio when pynvml is unavailable.
    * CPU / RAM always come from ``psutil``.
    """

    def __init__(self, use_jtop: bool = True) -> None:
        self._jtop = None
        if use_jtop and _JTOP_AVAILABLE and _JtopCls is not None:
            try:
                self._jtop = _JtopCls()
                self._jtop.start()
                logger.info("jtop initialised for Jetson hardware monitoring")
            except Exception as exc:  # pragma: no cover
                logger.warning("jtop init failed (non-fatal): %s", exc)
                self._jtop = None

    # ------------------------------------------------------------------
    def sample(self) -> DeviceStats:
        cpu_pct = float(psutil.cpu_percent()) if psutil else 0.0
        mem_pct = float(psutil.virtual_memory().percent) if psutil else 0.0

        gpu_pct = 0.0
        gpu_mem_pct = 0.0
        gpu_temp = 0.0
        cpu_temp = 0.0
        power_mw = 0.0

        # --- Jetson via jtop -------------------------------------------
        if self._jtop is not None:
            try:
                stats = self._jtop.stats
                gpu_pct = float(stats.get("GPU", 0.0))
                gpu_mem_pct = float(stats.get("GPU Memory Use", 0.0))
                gpu_temp = float(stats.get("Temp GPU", 0.0))
                cpu_temp = float(stats.get("Temp CPU", 0.0))
                power_mw = float(stats.get("Power TOT", 0.0))
            except Exception:
                pass

        # --- Desktop CUDA via pynvml ----------------------------------
        elif _PYNVML_AVAILABLE and _pynvml is not None:
            try:
                handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
                util = _pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_pct = float(util.gpu)
                mem_info = _pynvml.nvmlDeviceGetMemoryInfo(handle)
                gpu_mem_pct = float(100.0 * mem_info.used / max(mem_info.total, 1))
                gpu_temp = float(
                    _pynvml.nvmlDeviceGetTemperature(handle, _pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                pass

        # --- PyTorch memory ratio fallback ----------------------------
        elif _torch is not None and _torch.cuda.is_available():
            used = _torch.cuda.memory_allocated(0)
            total = _torch.cuda.get_device_properties(0).total_memory
            gpu_mem_pct = float(100.0 * used / max(total, 1))

        return DeviceStats(
            cpu_percent=cpu_pct,
            mem_percent=mem_pct,
            gpu_percent=gpu_pct,
            gpu_mem_percent=gpu_mem_pct,
            gpu_temp_c=gpu_temp,
            cpu_temp_c=cpu_temp,
            power_mw=power_mw,
        )

    # ------------------------------------------------------------------
    def close(self) -> None:
        """Release jtop handle if open."""
        if self._jtop is not None:
            try:
                self._jtop.close()
            except Exception:
                pass
            self._jtop = None
