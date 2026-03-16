import logging
import os
import pathlib
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Dict, Tuple

from beir import util
from beir.datasets.data_loader import GenericDataLoader

logger = logging.getLogger(__name__)


@contextmanager
def suppress_logger(logger_name: str, level: int = logging.WARNING):
    """
    Context manager to temporarily suppress logging for a specific logger.

    Args:
        logger_name: Name of the logger to suppress
        level: Logging level to set (default: WARNING)

    Yields:
        None
    """
    target_logger = logging.getLogger(logger_name)
    original_level = target_logger.level
    target_logger.setLevel(level)
    try:
        yield
    finally:
        target_logger.setLevel(original_level)


suppress_beir_logging = partial(suppress_logger, "beir")


def load_dataset(
    dataset_name: str, base_dir: pathlib.Path, *, suppress_logging: bool = False
) -> Tuple[Dict, Dict, Dict]:
    """
    Load a BEIR dataset.

    Args:
        dataset_name: Name of the dataset (e.g., 'scifact', 'trec-covid')
        base_dir: Base directory for datasets
        suppress_logging: If True, suppress logging during download and load

    Returns:
        Tuple of (corpus, queries, qrels)
    """
    out_dir = os.path.join(base_dir, "datasets")
    data_path = os.path.join(out_dir, dataset_name)

    context = suppress_beir_logging() if suppress_logging else nullcontext()

    with context:
        if not os.path.exists(data_path):
            base_url = (
                "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
            )
            url = f"{base_url}/{dataset_name}.zip"

            data_path = util.download_and_unzip(url, out_dir)

        corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(
            split="test"
        )

    if not suppress_logging:
        logger.info(f"Loaded {len(corpus)} documents and {len(queries)} queries")
    return corpus, queries, qrels
