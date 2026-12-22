"""The two plots used in the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e1e0d9"


def _clean(ax, grid_axis: str) -> None:
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_systems(summary: pd.DataFrame, path: Path, metric: str = "nDCG@10") -> None:
    """Horizontal bars, one per system, in table order."""
    values = summary[metric]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(values) + 1.3))
    bars = ax.barh(values.index, values, color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values.max() * 1.15, 0.01))
    ax.set_xlabel(f"{metric} (higher is better)", color=MUTED)
    ax.set_title(f"{metric} on held-out test claims", loc="left", color=INK)
    _clean(ax, "x")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_changes(per_query: pd.DataFrame, baseline: str, path: Path) -> None:
    """For each system: how many queries got better or worse than the baseline."""
    others = [c for c in per_query.columns if c != baseline]
    change = per_query[others].sub(per_query[baseline], axis=0)
    better = (change > 1e-9).sum()
    worse = (change < -1e-9).sum()

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(others) + 1.5))
    up = ax.barh(others, better, color=BLUE, height=0.55, label="better")
    down = ax.barh(others, -worse, color="#e34948", height=0.55, label="worse")
    ax.bar_label(up, labels=better.astype(str), padding=5, color=INK)
    ax.bar_label(down, labels=worse.astype(str), padding=5, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.invert_yaxis()
    limit = max(better.max(), worse.max(), 1) * 1.2
    ax.set_xlim(-limit, limit)
    ax.xaxis.set_major_formatter(lambda x, _: f"{abs(x):.0f}")
    ax.set_xlabel(f"Queries whose nDCG@10 changed, out of {len(per_query)}", color=MUTED)
    ax.set_title(f"Queries improved and harmed, compared with {baseline}", loc="left", color=INK)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28), labelcolor=MUTED)
    _clean(ax, "x")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
