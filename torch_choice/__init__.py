__version__ = '1.0.7'

# Stop at import, with instructions, if PyTorch cannot work with the installed
# NumPy. The alternative is a failure at the end of training.
from ._compat import check_torch_numpy_bridge as _check_torch_numpy_bridge

_check_torch_numpy_bridge()

from .utils.run_helper_lightning import run
from .utils.estimation_output import EstimationOutput