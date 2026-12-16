"""Top-level package for lazyqml"""

__author__ = """QHPC Group (University of Oviedo)"""
__email__ = "https://qhpc.uniovi.es"
__version__ = "0.1.24"

import multiprocessing
import warnings

if multiprocessing.current_process().name == "MainProcess":  # Warn once, not in every worker process.
    warnings.warn(
        "LazyQML is outdated and has been superseded by PLazyQML: "
        "https://github.com/QHPC-SP-Research-Lab/PLazyQML",
        FutureWarning,
        stacklevel=2,
    )

from .lazyqml import QuantumClassifier

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

__all__ = ['QuantumClassifier']