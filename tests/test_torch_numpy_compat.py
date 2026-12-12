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

    def test_broken_bridge_raises_import_error_with_instructions(self):
        with _broken_bridge(), mock.patch.object(_compat.sys, "platform", "linux"):
            with self.assertRaises(ImportError) as caught:
                check_torch_numpy_bridge()

        message = str(caught.exception)
        self.assertIn(torch.__version__, message)
        self.assertIn(np.__version__, message)
        self.assertIn("numpy<2", message)
        self.assertIn("upgrade PyTorch", message)

    def test_intel_mac_is_told_to_install_numpy_1(self):
        # There is no newer PyTorch to upgrade to on an Intel Mac.
        with _broken_bridge(), mock.patch.object(
            _compat.sys, "platform", "darwin"
        ), mock.patch.object(_compat.platform, "machine", return_value="x86_64"):
            with self.assertRaises(ImportError) as caught:
                check_torch_numpy_bridge()

        message = str(caught.exception)
        self.assertIn("Intel Macs", message)
        self.assertIn("numpy<2", message)
        self.assertNotIn("upgrade PyTorch", message)

    def test_other_runtime_errors_are_not_masked(self):
        unrelated = RuntimeError("unrelated failure")
        with mock.patch.object(torch.Tensor, "numpy", side_effect=unrelated):
            with self.assertRaisesRegex(RuntimeError, "unrelated failure"):
                check_torch_numpy_bridge()


if __name__ == "__main__":
    unittest.main()
