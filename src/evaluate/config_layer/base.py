from enum import Enum, unique
from typing import Any

from itertools import product
from typing import Any, Generic, Type, TypeVar, TypedDict


# TypeVar for generic hyperparameter expansion
T = TypeVar("T")


class ConfigPurpose(Enum):
    """Purpose of the configuration - determines search space size."""

    HYPERPARAMETER_SEARCH = (
        "hyperparameter_search"  # Full grid for hyperparameter_search command
    )
    DECORRELATION_EXPLORATION = (
        "decorrelation_exploration"  # Large decorrelation grid, narrow clustering
    )
    CORRELATION_ANALYSIS = (
        "correlation_analysis"  # Reduced grid for correlation studies
    )
    FULL_EVALUATION = (
        "full_evaluation"  # All decorrelation functions, narrow clustering
    )
    EVALUATE = "evaluate"  # Single best config for evaluation command

    def __str__(self) -> str:
        return self.value


@unique
class DatasetName(Enum):
    """Supported datasets with specific configurations."""

    SCIDOCS = "scidocs"
    CQADUPSTACK_MERGED = "cqadupstack_merged"

    def __str__(self) -> str:
        return self.value


HyperparameterAlias = dict[str, Any]


class HyperparameterEntry(TypedDict, Generic[T]):
    klass: Type[T]
    hyperparameters: HyperparameterAlias | None


def get_p_values(purpose: ConfigPurpose) -> list[float]:
    """Return the list of p (centroid/follower mixing) values to test.

    For decorrelation exploration we use only two p values to halve the
    search space while still covering centroid-heavy (0.2) and
    follower-heavy (0.6) regimes.
    """
    match purpose:
        case ConfigPurpose.DECORRELATION_EXPLORATION:
            return [0.2, 0.6]
        case _:
            return [0.2, 0.4, 0.6, 0.8]
