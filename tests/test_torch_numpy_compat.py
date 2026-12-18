import unittest
from unittest import mock

import numpy as np
import torch

from torch_choice import _compat
from torch_choice._compat import check_torch_numpy_bridge


def _broken_bridge():
    # A PyTorch build made for NumPy 1.x fails exactly like this once NumPy 2
    # is installed.
    return mock.patch.object(
        torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")
    )


class TestTorchNumpyBridgeCheck(unittest.TestCase):
    def test_passes_in_a_working_environment(self):
        check_torch_numpy_bridge()

    @unittest.skipUnless(
        hasattr(torch, "set_default_device"), "needs torch.set_default_device"
    )
    def test_passes_when_the_default_device_is_not_the_cpu(self):
        # A program may select a GPU as the default device before it imports
        # torch-choice. A tensor on another device cannot be converted to an
        # array directly, which says nothing about PyTorch and NumPy. The
        # "meta" device stands in for a GPU because every machine has it.
        if hasattr(torch, "get_default_device"):
            previous = torch.get_default_device()
        else:
            previous = "cpu"
        torch.set_default_device("meta")
        try:
            check_torch_numpy_bridge()
        finally:
            torch.set_default_device(previous)

    def test_passes_when_numpy_lacks_the_default_dtype(self):
        # NumPy has no bfloat16, so a tensor of that dtype cannot be converted
        # even though PyTorch and NumPy work together.
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
        except Exception:
            self.skipTest("this PyTorch does not accept bfloat16 as the default dtype")
        try:
            check_torch_numpy_bridge()
        finally:
            torch.set_default_dtype(previous)

    def test_broken_bridge_raises_import_error_with_instructions(self):
        with _broken_bridge(), mock.patch.object(_compat.sys, "platform", "linux"):
            with self.assertRaises(ImportError) as caught:
                check_torch_numpy_bridge()

        message = str(caught.exception)
        self.assertIn(torch.__version__, message)
        self.assertIn(np.__version__, message)
        # NumPy 1.x on its own would break the packages that need NumPy 2, and
        # a newer PyTorch on its own would break torchvision.
        self.assertIn('pip install "numpy<2" torch-choice', message)
        self.assertIn("upgrade PyTorch and torchvision together", message)
        self.assertIn("pip install --upgrade torch torchvision", message)

    def test_intel_mac_is_told_to_install_numpy_1(self):
        # There is no newer PyTorch to upgrade to on an Intel Mac.
        with _broken_bridge(), mock.patch.object(
            _compat.sys, "platform", "darwin"
        ), mock.patch.object(_compat.platform, "machine", return_value="x86_64"):
            with self.assertRaises(ImportError) as caught:
                check_torch_numpy_bridge()

        message = str(caught.exception)
        self.assertIn("Intel Macs", message)
        self.assertIn('pip install "numpy<2" torch-choice', message)
        self.assertNotIn("upgrade PyTorch", message)
        self.assertNotIn("--upgrade", message)

    def test_other_runtime_errors_are_not_masked(self):
        unrelated = RuntimeError("unrelated failure")
        with mock.patch.object(torch.Tensor, "numpy", side_effect=unrelated):
            with self.assertRaisesRegex(RuntimeError, "unrelated failure"):
                check_torch_numpy_bridge()


if __name__ == "__main__":
    unittest.main()
