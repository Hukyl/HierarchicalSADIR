import logging
import os
import sys

import tqdm

from beir.logging import LoggingHandler

# Detect if output is redirected to a file
# Check both stdout and stderr since logs can go to either
_is_output_redirected = not (sys.stdout.isatty() and sys.stderr.isatty())

# If output is redirected, disable tqdm progress bars globally
# This prevents tqdm from interfering with file output
if _is_output_redirected:
    os.environ["TQDM_DISABLE"] = "1"
    # Patch tqdm to ensure all instances are disabled
    _original_tqdm = tqdm.tqdm

    def _disabled_tqdm(*args, **kwargs):
        kwargs["disable"] = True
        return _original_tqdm(*args, **kwargs)

    tqdm.tqdm = _disabled_tqdm

# Configure logging handler based on output redirection
if _is_output_redirected:
    # Use regular StreamHandler when output is redirected to file
    # This ensures logs work properly even when tqdm is disabled
    handler = logging.StreamHandler(sys.stderr)
else:
    # Use BEIR's LoggingHandler when outputting to terminal
    # This allows tqdm progress bars to work correctly
    handler = LoggingHandler()

logging.basicConfig(
    format="[%(asctime)s.%(msecs)03d] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[handler],
    force=True,  # Force reconfiguration if already configured
)

from .evaluate import evaluate, hyperparameter_search

__all__ = ["evaluate", "hyperparameter_search"]
