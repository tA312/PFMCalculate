from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import matplotlib.pyplot as plt


def _robust_ylim(ax, values) -> None:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if vals.size < 3:
        return
    lo, hi = np.nanpercentile(vals, [1.0, 99.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)


def _voltage_sweeps(rows: list[Mapping[str, float]], y_key: str) -> list[tuple[np.ndarray, np.ndarray]]:
    xy: list[tuple[float, float]] = []
    for row in rows:
        x = float(row.get("bias_plot", row["bias"]))
        y = float(row.get(y_key, float("nan")))
        if np.isfinite(x) and np.isfinite(y):
            xy.append((x, y))
    if len(xy) < 2:
        return [(np.asarray([x for x, _ in xy]), np.asarray([y for _, y in xy]))] if xy else []

    sweeps: list[list[tuple[float, float]]] = []
    current = [xy[0]]
    direction = 0
    for prev, cur in zip(xy, xy[1:]):
        dx = cur[0] - prev[0]
        step_dir = 1 if dx > 0 else -1 if dx < 0 else direction
        if direction == 0 and step_dir != 0:
            direction = step_dir
        elif step_dir != 0 and direction != 0 and step_dir != direction:
            sweeps.append(current)
            current = [prev]
            direction = step_dir
        current.append(cur)
    sweeps.append(current)

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for sweep in sweeps:
        if len(sweep) < 2:
            continue
        out.append((np.asarray([x for x, _ in sweep], dtype=float), np.asarray([y for _, y in sweep], dtype=float)))
    return out


def _plot_sweeps(ax, sweeps: list[tuple[np.ndarray, np.ndarray]], color: str, label: str, **kwargs) -> list[float]:
    values: list[float] = []
    for idx, (x, y) in enumerate(sweeps):
        ax.plot(x, y, color=color, label=label if idx == 0 else None, **kwargs)
        values.extend(y.tolist())
    return values


def plot_loop_summary(points: Iterable[Mapping[str, float]], output: str | Path, title: str = "PFM loop summary") -> Path:
    rows = list(points)
    if not rows:
        raise ValueError("no points to plot")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    ax_q = axes[1, 1]
    ax_f0 = ax_q.twinx()
    states = [("on", "#2563eb"), ("off", "#dc2626")]
    plotted_values = {ax: [] for ax in axes.flat}
    f0_values: list[float] = []

    for state, color in states:
        sub = sorted([r for r in rows if r.get("state") == state], key=lambda r: float(r.get("cycle_id", 0.0)))
        if not sub:
            continue

        plotted_values[axes[0, 0]].extend(
            _plot_sweeps(axes[0, 0], _voltage_sweeps(sub, "phase"), color, state, marker="o", ms=3, lw=1.4)
        )
        plotted_values[axes[0, 1]].extend(
            _plot_sweeps(axes[0, 1], _voltage_sweeps(sub, "phasd"), color, state, marker="o", ms=3, lw=1.4)
        )
        plotted_values[axes[1, 0]].extend(
            _plot_sweeps(axes[1, 0], _voltage_sweeps(sub, "amp"), color, state, marker="o", ms=3, lw=1.4)
        )
        plotted_values[ax_q].extend(
            _plot_sweeps(ax_q, _voltage_sweeps(sub, "qfac"), color, f"{state} Q", marker="o", ms=3, lw=1.2)
        )
        freq_sweeps = [(x, y / 1000.0) for x, y in _voltage_sweeps(sub, "freq0")]
        f0_values.extend(
            _plot_sweeps(ax_f0, freq_sweeps, color, f"{state} f0", marker="s", ms=2.5, lw=1.0, ls="--", alpha=0.65)
        )

    axes[0, 0].set_title("Raw PFM phase")
    axes[0, 0].set_ylabel("Phase (deg)")
    axes[0, 1].set_title("SHO drive phase")
    axes[0, 1].set_ylabel("Phasd (deg)")
    axes[1, 0].set_title("PFM amplitude")
    axes[1, 0].set_ylabel("Amp")
    ax_q.set_title("SHO Q factor and resonance")
    ax_q.set_ylabel("Q factor")
    ax_f0.set_ylabel("f0 (kHz)")

    for ax in axes.flat:
        ax.set_xlabel("Bias (V)")
        ax.grid(True, alpha=0.25)
        _robust_ylim(ax, plotted_values.get(ax, []))
    _robust_ylim(ax_f0, f0_values)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(frameon=False, fontsize=9)
    handles1, labels1 = ax_q.get_legend_handles_labels()
    handles2, labels2 = ax_f0.get_legend_handles_labels()
    ax_q.legend(handles1 + handles2, labels1 + labels2, frameon=False, fontsize=8, loc="upper right")

    fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output
