from __future__ import annotations

from pathlib import Path
import math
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


def _fmt_feature(value: object, precision: int = 3) -> str:
    try:
        v = float(value)
    except Exception:
        return "nan"
    if not math.isfinite(v):
        return "nan"
    if abs(v) >= 1000 or (0 < abs(v) < 0.001):
        return f"{v:.{precision}e}"
    return f"{v:.{precision}g}"


def _feature_summary(features: Mapping[str, Mapping[str, float]] | None) -> str:
    if not features:
        return ""
    lines = []
    for state in ("on", "off"):
        vals = features.get(state)
        if not vals:
            continue
        lines.append(
            " | ".join(
                [
                    f"{state}",
                    f"area={_fmt_feature(vals.get('loop_area_norm'))}",
                    f"imprint={_fmt_feature(vals.get('imprint'))} V",
                    f"Ec width={_fmt_feature(vals.get('coercive_width'))} V",
                    f"SHO area={_fmt_feature(vals.get('sho_loop_area_norm'))}",
                    f"SHO imprint={_fmt_feature(vals.get('sho_imprint'))} V",
                ]
            )
        )
    return "\n".join(lines)


def plot_loop_summary(
    points: Iterable[Mapping[str, float]],
    output: str | Path,
    title: str = "PFM loop summary",
    features: Mapping[str, Mapping[str, float]] | None = None,
) -> Path:
    rows = list(points)
    if not rows:
        raise ValueError("no points to plot")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12.8), constrained_layout=True)
    layout_engine = fig.get_layout_engine()
    if layout_engine is not None:
        layout_engine.set(rect=(0.0, 0.0, 1.0, 0.91))
    ax_ampd = axes[1, 1]
    ax_q = axes[2, 0]
    ax_f0 = axes[2, 1]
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
        plotted_values[ax_ampd].extend(
            _plot_sweeps(ax_ampd, _voltage_sweeps(sub, "ampd"), color, state, marker="o", ms=3, lw=1.4)
        )
        plotted_values[ax_q].extend(
            _plot_sweeps(ax_q, _voltage_sweeps(sub, "qfac"), color, f"{state} Q", marker="o", ms=3, lw=1.2)
        )
        freq_sweeps = [(x, y / 1000.0) for x, y in _voltage_sweeps(sub, "freq0")]
        f0_values.extend(
            _plot_sweeps(ax_f0, freq_sweeps, color, state, marker="s", ms=2.5, lw=1.2, alpha=0.75)
        )

    axes[0, 0].set_title("Raw PFM phase")
    axes[0, 0].set_ylabel("Phase (deg)")
    axes[0, 1].set_title("SHO drive phase")
    axes[0, 1].set_ylabel("Phasd (deg)")
    axes[1, 0].set_title("PFM amplitude")
    axes[1, 0].set_ylabel("Amp")
    ax_ampd.set_title("SHO drive amplitude")
    ax_ampd.set_ylabel("Ampd")
    ax_q.set_title("SHO Q factor")
    ax_q.set_ylabel("Q factor")
    ax_f0.set_title("SHO resonance frequency")
    ax_f0.set_ylabel("f0 (kHz)")

    for ax in axes.flat:
        ax.set_xlabel("Bias (V)")
        ax.grid(True, alpha=0.25)
        _robust_ylim(ax, plotted_values.get(ax, []))
    _robust_ylim(ax_f0, f0_values)

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0], ax_ampd, ax_q, ax_f0):
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle(title, fontsize=14, y=0.995)
    summary = _feature_summary(features)
    if summary:
        fig.text(
            0.5,
            0.955,
            summary,
            ha="center",
            va="top",
            fontsize=10,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output
