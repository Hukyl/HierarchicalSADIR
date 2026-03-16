"""Tests for logutils.log_timing timing capture."""

import time

from src.logutils import log_timing


def test_log_timing_yields_elapsed_time():
    # Arrange
    sleep_duration = 0.05

    # Act
    with log_timing("Start", "Done in {:.2f}s") as t:
        time.sleep(sleep_duration)

    # Assert
    assert t["elapsed"] >= sleep_duration
    assert t["elapsed"] < sleep_duration + 0.5  # generous upper bound


def test_log_timing_backward_compat_without_as():
    # Arrange / Act — no `as` clause, should not raise
    with log_timing("Start", "Done in {:.2f}s"):
        pass

    # Assert — if we got here, the context manager works without `as`
    assert True


def test_log_timing_elapsed_is_zero_before_block():
    # Arrange
    captured = None

    # Act
    with log_timing("Start", "Done in {:.2f}s") as t:
        captured = t["elapsed"]

    # Assert — inside the block, elapsed is still 0.0 (set after yield resumes)
    assert captured == 0.0
    assert t["elapsed"] > 0.0 or t["elapsed"] == 0.0  # block was trivial
