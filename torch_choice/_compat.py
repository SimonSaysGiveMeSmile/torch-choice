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
        # Installed on its own, NumPy 1.x would leave the packages that need
        # NumPy 2 in place (pandas 3.1 and SciPy 1.18, for example), and they
        # would then fail to import. Naming torch-choice in the same command
        # makes the installer choose versions of its dependencies that accept
        # NumPy 1.x. torchvision is upgraded with PyTorch for a similar reason:
        # the torchvision built for the old PyTorch fails to import next to a
        # newer one.
        numpy_1 = 'pip install "numpy<2" torch-choice'
        if sys.platform == "darwin" and platform.machine() == "x86_64":
            remedy = (
                "PyTorch no longer publishes builds for Intel Macs, so go back to "
                "NumPy 1.x. Install it together with torch-choice, so that pandas "
                f"and the other packages that depend on NumPy follow: {numpy_1}"
            )
        else:
            remedy = (
                "Either go back to NumPy 1.x, installed together with torch-choice "
                "so that pandas and the other packages that depend on NumPy follow "
                f"({numpy_1}), or upgrade PyTorch and torchvision together to "
                "releases that support NumPy 2 (pip install --upgrade torch "
                "torchvision)."
            )
        raise ImportError(
            f"torch-choice cannot run in this environment: PyTorch {torch.__version__} "
            f"cannot exchange arrays with NumPy {np.__version__}. This usually means "
            f"that PyTorch was built for NumPy 1.x while NumPy 2 is installed. {remedy}"
        ) from error
