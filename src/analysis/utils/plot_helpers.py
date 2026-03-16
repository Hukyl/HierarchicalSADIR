"""Shared plot styling helpers."""

from typing import Any


def _apply_plot_style(ax: Any) -> None:
    """Apply consistent styling to axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="0.9", zorder=0)
    ax.set_axisbelow(True)
