"""QNNRegressor: variational quantum neural network regression, stdlib only."""

from .benchmark import run_benchmark
from .data import DATASET_NAMES, make_dataset, train_test_split
from .metrics import mean_absolute_error, mean_squared_error, r2_score
from .model import QNNRegressor
from .ridge import RidgeRegressor

__version__ = "1.0.0"

__all__ = [
    "QNNRegressor",
    "RidgeRegressor",
    "make_dataset",
    "train_test_split",
    "run_benchmark",
    "mean_squared_error",
    "mean_absolute_error",
    "r2_score",
    "DATASET_NAMES",
    "__version__",
]
