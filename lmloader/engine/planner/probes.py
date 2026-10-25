"""机器实测：空闲/总显存、空闲内存、page cache 预热。

façade 把这几个名字 re-export 成自己的全局，而唯一的调用者
（``plan_for_model`` / ``plan_coexistence_for_models``）住在 façade 里，
所以 ``monkeypatch.setattr(offload_planner, "free_vram_mb", ...)`` 照常生效。
"""

from __future__ import annotations

import subprocess
from typing import Optional

from lmloader.logger import logger


def free_vram_mb() -> Optional[float]:
    """Sum free VRAM across CUDA devices via nvidia-smi (no console window)."""
    from lmloader.infra.proc_util import no_window_kwargs
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            **no_window_kwargs(),
        )
        vals = [float(x) for x in r.stdout.replace('"', "").splitlines() if x.strip()]
        if not vals:
            return None
        return sum(vals)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"free VRAM probe failed: {e}")
        return None


def free_ram_mb() -> Optional[float]:
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)
    except Exception:  # noqa: BLE001
        return None


def vram_total_mb() -> Optional[float]:
    """Sum installed VRAM across CUDA devices via nvidia-smi (no console window)."""
    from lmloader.infra.proc_util import no_window_kwargs
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            **no_window_kwargs(),
        )
        vals = [float(x) for x in r.stdout.replace('"', "").splitlines() if x.strip()]
        return sum(vals) if vals else None
    except Exception as e:  # noqa: BLE001
        logger.debug(f"total VRAM probe failed: {e}")
        return None


def prewarm_page_cache(path: str) -> bool:
    """Read the whole model file once so mmap faults hit page cache.

    Called off the event loop by the loader; failure is benign (first token
    is just slow, nothing breaks).
    """
    try:
        with open(path, "rb") as f:
            while f.read(16 << 20):
                pass
        return True
    except OSError:
        return False
