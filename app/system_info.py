import gc
import platform
import sys
import time
from typing import Any, Dict, Optional

import torch


def _cuda_device_info(index: int) -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(index)
    allocated = int(torch.cuda.memory_allocated(index))
    reserved = int(torch.cuda.memory_reserved(index))
    max_allocated = int(torch.cuda.max_memory_allocated(index))
    max_reserved = int(torch.cuda.max_memory_reserved(index))

    free_bytes: Optional[int] = None
    total_bytes: Optional[int] = None
    if hasattr(torch.cuda, "mem_get_info"):
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            free_bytes = int(free_bytes)
            total_bytes = int(total_bytes)
        except Exception:
            free_bytes = None
            total_bytes = None

    return {
        "index": int(index),
        "name": getattr(props, "name", None),
        "compute_capability": [int(props.major), int(props.minor)] if props else None,
        "total_memory": int(getattr(props, "total_memory", 0)) if props else None,
        "free_memory": free_bytes,
        "allocated_memory": allocated,
        "reserved_memory": reserved,
        "max_allocated_memory": max_allocated,
        "max_reserved_memory": max_reserved,
    }


def _mps_memory() -> Dict[str, Any]:
    allocated = None
    reserved = None
    if getattr(torch, "mps", None) is not None:
        if hasattr(torch.mps, "current_allocated_memory"):
            try:
                allocated = int(torch.mps.current_allocated_memory())
            except Exception:
                allocated = None
        if hasattr(torch.mps, "current_reserved_memory"):
            try:
                reserved = int(torch.mps.current_reserved_memory())
            except Exception:
                reserved = None

    return {
        "allocated_memory": allocated,
        "reserved_memory": reserved,
    }


def get_system_info(preferred_device: Optional[str] = None) -> Dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    mps_available = bool(getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
    device = preferred_device or ("cuda" if cuda_available else "mps" if mps_available else "cpu")

    cuda_devices = []
    if cuda_available:
        for i in range(torch.cuda.device_count()):
            cuda_devices.append(_cuda_device_info(i))

    return {
        "timestamp": int(time.time()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "torch": {
            "version": getattr(torch, "__version__", None),
        },
        "device": {
            "preferred": preferred_device,
            "active": device,
            "cuda_available": cuda_available,
            "mps_available": mps_available,
        },
        "cuda": {
            "device_count": int(torch.cuda.device_count()) if cuda_available else 0,
            "devices": cuda_devices,
        },
        "mps": {
            "available": mps_available,
            "memory": _mps_memory() if mps_available else {"allocated_memory": None, "reserved_memory": None},
        },
    }


def release_memory(preferred_device: Optional[str] = None) -> Dict[str, Any]:
    before = get_system_info(preferred_device=preferred_device)

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    if getattr(torch, "mps", None) is not None and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass

    after = get_system_info(preferred_device=preferred_device)
    return {
        "timestamp": int(time.time()),
        "before": before,
        "after": after,
    }

