"""Shared matplotlib style so every figure in the project looks consistent."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from src import config

# Categorical colors (validated for color-vision deficiencies) and chart chrome.
SPEED_COLORS = {"blitz": "#257de0", "rapid": "#f47230"}
ACCENT = "#00b894"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQUENTIAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "blues", ["#f4f9ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]
)


def apply_style() -> None:
    """Recessive axes and grid, thin lines, readable text."""
    plt.rcParams.update(
        {
            "figure.figsize": (8, 4.5),
            "figure.dpi": 110,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def label_line_end(ax: plt.Axes, x: float, y: float, text: str, color: str) -> None:
    """Direct label at the end of a line (identity never relies on color alone)."""
    ax.annotate(
        text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
        color=TEXT, fontsize=9, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color, "lw": 1.5},
    )


def save_figure(fig: plt.Figure, name: str, directory: Path = config.FIGURES_DIR) -> Path:
    """Save a figure as PNG under ``docs/figures``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path)
    return path
