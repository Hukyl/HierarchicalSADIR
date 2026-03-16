import logging
import time
from contextlib import contextmanager

local_logger = logging.getLogger(__name__)


@contextmanager
def log_timing(
    intro_message: str, outro_message: str, *, logger: logging.Logger | None = None
):
    logger = logger or local_logger

    logger.info(f"{intro_message}")
    timing: dict[str, float] = {"elapsed": 0.0}
    start_time = time.time()
    yield timing
    end_time = time.time()
    timing["elapsed"] = end_time - start_time
    logger.info(outro_message.format(timing["elapsed"]))
