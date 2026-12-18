"""Checks that the installed PyTorch and NumPy can work together."""
import platform
import sys

import numpy as np
import torch


def check_torch_numpy_bridge() -> None:
    """Raise ImportError if PyTorch cannot exchange arrays with the installed NumPy.

    PyTorch builds made for NumPy 1.x (for example 2.2.2, the last release with
    Intel-Mac wheels) can still be imported next to NumPy 2, but every
    conversion between tensors and arrays then raises "RuntimeError: Numpy is
    not available". torch-choice needs those conversions, for instance to build
    the results table at the end of ``fit``. Without this check a model would
    train to completion and fail only afterwards.
    """
    try:
        # Name the device and the dtype. A program can change both defaults
        # before it imports torch-choice (torch.set_default_device,
        # torch.set_default_dtype), and a tensor on a GPU, or of a dtype that
        # NumPy lacks such as bfloat16, cannot be converted even when PyTorch
        # and NumPy work together.
        torch.zeros(1, dtype=torch.float32, device="cpu").numpy()
    except RuntimeError as error:
        if "numpy is not available" not in str(error).lower():
            raise
        if sys.platform == "darwin" and platform.machine() == "x86_64":
            remedy = (
                "PyTorch no longer publishes builds for Intel Macs, so install "
                'NumPy 1.x: pip install "numpy<2".'
            )
        else:
            remedy = (
                'Install NumPy 1.x (pip install "numpy<2") or upgrade PyTorch to a '
                "release that supports NumPy 2."
            )
        raise ImportError(
            f"torch-choice cannot run in this environment: PyTorch {torch.__version__} "
            f"cannot exchange arrays with NumPy {np.__version__}. This usually means "
            f"that PyTorch was built for NumPy 1.x while NumPy 2 is installed. {remedy}"
        ) from error
