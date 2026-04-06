from __future__ import annotations

import importlib.util

import torch


def detect_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "gpu":
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("GPU was requested but CUDA is not available")
    return "cuda" if torch.cuda.is_available() else "cpu"


def capabilities() -> dict[str, bool | str]:
    return {
        "numba": importlib.util.find_spec("numba") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "cuda": bool(torch.cuda.is_available()),
        "selected_auto_device": detect_device("auto"),
    }
