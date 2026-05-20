from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


DEFAULT_SHO_FREQ_OFFSET_HZ = 10000.0
SCALAR_FEATURE_NAMES = ("loop_area_norm", "imprint", "coercive_width", "remanent_contrast")


@dataclass
class LoopResult:
    points: List[Dict[str, float]]
    features: Dict[str, Dict[str, float]]
    metadata: Dict[str, Any]


def _strip_prefix(col: str) -> str:
    c = str(col).strip().replace("\ufeff", "")
    c = re.sub(r"^Image\d+", "", c)
    return c.strip(" _\t")


def _looks_like_igor_label_row(row: List[str]) -> bool:
    labels = {str(x).strip().lower() for x in row}
    return "bias" in labels and ("phase" in labels or "phas2" in labels) and ("amp" in labels or "freq" in labels)


def read_loop_csv(path: str | Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f"empty loop csv: {path}")

    header_row = 1 if len(rows) > 2 and _looks_like_igor_label_row(rows[1]) else 0
    cols = [_strip_prefix(c) for c in rows[header_row]]
    rows_data = rows[header_row + 1 :]

    if cols and cols[0].lower() in {"x/y", "x"}:
        cols = cols[1:]
        rows_data = [r[1:] if len(r) > 0 else r for r in rows_data]

    data: Dict[str, List[float]] = {c: [] for c in cols}
    for row in rows_data:
        for i, c in enumerate(cols):
            v = np.nan
            if i < len(row) and row[i] != "":
                try:
                    v = float(row[i])
                except Exception:
                    v = np.nan
            data[c].append(v)
    return {c: np.asarray(arr, dtype=float) for c, arr in data.items()}


def read_sidecar_metadata(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    candidates = [
        path.with_name(path.stem + "_meta.json"),
        path.with_suffix(path.suffix + ".json"),
        path.with_suffix(".json"),
    ]
    for p in candidates:
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def _find_col(cols: Iterable[str], token: str) -> str:
    t = token.lower()
    for c in cols:
        if c.lower() == t:
            return c
    for c in cols:
        if c.lower().endswith(t):
            return c
    for c in cols:
        if t in c.lower():
            return c
    raise KeyError(f"column not found: {token}")


def _meta_float(meta: Dict[str, Any], key: str) -> Optional[float]:
    val = meta.get(key)
    if val is None:
        return None
    try:
        out = float(val)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _igor_wrap(x: np.ndarray, period: float) -> np.ndarray:
    return x - period * np.floor(x / period + 0.5)


def _sho_params_from_meta(meta: Dict[str, Any]) -> Tuple[float, float, float]:
    freq_offset = _meta_float(meta, "DFRTFrequencyWidth")
    if freq_offset is None or freq_offset <= 0.0:
        drive0 = _meta_float(meta, "DriveFrequency")
        drive1 = _meta_float(meta, "DriveFrequency1")
        if drive0 is not None and drive1 is not None:
            freq_offset = drive1 - drive0
    if freq_offset is None or freq_offset <= 0.0:
        freq_offset = DEFAULT_SHO_FREQ_OFFSET_HZ

    phase0 = _meta_float(meta, "PhaseOffset")
    phase1 = _meta_float(meta, "PhaseOffset1")
    phase2_offset = (phase0 - phase1) if phase0 is not None and phase1 is not None else 0.0

    amp_invols = _meta_float(meta, "AmpInvOLS")
    amp2_invols = _meta_float(meta, "Amp2InvOLS")
    if amp_invols is not None and amp2_invols is not None and abs(amp2_invols) > 1e-30:
        amp2_scale = amp_invols / amp2_invols
    else:
        amp2_scale = 1.0

    return float(freq_offset), float(phase2_offset), float(amp2_scale)


def solve_sho_params(
    amp1: np.ndarray,
    amp2: np.ndarray,
    phase1_deg: np.ndarray,
    phase2_deg: np.ndarray,
    freq1: np.ndarray,
    freq2: np.ndarray,
) -> Dict[str, np.ndarray]:
    amp1 = np.asarray(amp1, dtype=float)
    amp2 = np.asarray(amp2, dtype=float)
    phs1 = _igor_wrap(np.asarray(phase1_deg, dtype=float) * math.pi / 180.0, 2.0 * math.pi)
    phs2 = _igor_wrap(np.asarray(phase2_deg, dtype=float) * math.pi / 180.0, 2.0 * math.pi)
    freq1 = np.asarray(freq1, dtype=float)
    freq2 = np.asarray(freq2, dtype=float)

    with np.errstate(all="ignore"):
        dphs = _igor_wrap(phs2 - phs1, 2.0 * math.pi)
        valid = dphs >= 0.0
        phs1 = np.where(valid, phs1, np.nan)
        phs2 = np.where(valid, phs2, np.nan)
        a = (amp1 * freq1) / (amp2 * freq2)
        b = np.tan(phs2 - phs1)
        x1 = (-1.0 + np.sign(b) * np.sqrt(1.0 + b * b) / a) / b
        x2 = (1.0 - np.sign(b) * np.sqrt(1.0 + b * b) * a) / b
        qfac = (
            np.sqrt(freq1 * freq2)
            * np.sqrt(freq2 * x1 - freq1 * x2)
            * np.sqrt(freq1 * x1 - freq2 * x2)
            / (freq2 * freq2 - freq1 * freq1)
        )
        freq0 = np.sqrt(freq1 * freq2) * np.sqrt(freq2 * x1 - freq1 * x2) / np.sqrt(freq1 * x1 - freq2 * x2)
        ampd = amp1 * np.sqrt((freq0 * freq0 - freq1 * freq1) ** 2 + (freq0 * freq1 / qfac) ** 2) / (
            freq0 * freq0
        )
        phasd = phs1 - np.arctan2(freq0 * freq1 / qfac, freq0 * freq0 - freq1 * freq1)
        phasd = _igor_wrap(phasd, 2.0 * math.pi) * 180.0 / math.pi
    return {"ampd": ampd, "phasd": phasd, "qfac": qfac, "freq0": freq0}


def _rolling_median(x: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or x.size == 0:
        return x.astype(float, copy=True)
    out = np.empty_like(x, dtype=float)
    half = window // 2
    for i in range(x.size):
        a = max(0, i - half)
        b = min(x.size, i + half + 1)
        with np.errstate(all="ignore"):
            out[i] = np.nanmedian(x[a:b])
    return out


def bias_plateau_segments(
    bias: np.ndarray,
    trim_frac: float = 0.25,
    smooth_window: int = 5,
    min_seg_points: int = 6,
    core_start_offset: int = 11,
    core_stop_offset: int = 37,
) -> List[Tuple[int, int, int, int]]:
    bias = np.asarray(bias, dtype=float)
    if bias.size < 4:
        return []
    bias_s = _rolling_median(bias, smooth_window)
    db = np.abs(np.diff(bias_s))
    finite_db = db[np.isfinite(db)]
    if finite_db.size == 0:
        return []
    with np.errstate(all="ignore"):
        max_abs_bias = float(np.nanmax(np.abs(bias_s))) if np.isfinite(np.nanmax(np.abs(bias_s))) else 0.0
    diff_thr = max(float(np.nanpercentile(finite_db, 90.0)) * 0.30, max_abs_bias * 1e-4, 1e-12)
    edges = np.where(db > diff_thr)[0] + 1
    bounds = np.concatenate(([0], edges, [bias.size]))

    out: List[Tuple[int, int, int, int]] = []
    for i in range(len(bounds) - 1):
        start = int(bounds[i])
        stop = int(bounds[i + 1])
        n = stop - start
        if n < min_seg_points:
            continue
        if n >= core_start_offset + max(3, min_seg_points // 2):
            core_start = start + min(core_start_offset, n - 1)
            core_stop = start + min(core_stop_offset, n)
        else:
            trim = int(n * trim_frac)
            core_start = start + trim
            core_stop = stop - trim
        if core_stop <= core_start or (core_stop - core_start) < max(3, min_seg_points // 2):
            core_start, core_stop = start, stop
        out.append((start, stop, core_start, core_stop))
    return out


def _mean_window(x: np.ndarray, start: int, stop: int) -> float:
    window = x[start:stop]
    if window.size == 0 or not np.isfinite(window).any():
        return float("nan")
    with np.errstate(all="ignore"):
        v = float(np.nanmean(window))
    return v if math.isfinite(v) else float("nan")


def infer_on_off_labels(seg_bias: np.ndarray) -> List[str]:
    n = int(seg_bias.size)
    if n == 0:
        return []
    if n == 1:
        return ["on"]
    start_is_on = abs(float(seg_bias[0])) >= abs(float(seg_bias[1]))
    return ["on" if ((i % 2 == 0) == start_is_on) else "off" for i in range(n)]


def _empty_scalar_features() -> Dict[str, float]:
    return {k: float("nan") for k in SCALAR_FEATURE_NAMES}


def _finite_xy(rows: List[Dict[str, float]], y_key: str) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray([float(r.get("bias_plot", r["bias"])) for r in rows], dtype=float)
    y = np.asarray([float(r.get(y_key, float("nan"))) for r in rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def _loop_area_norm(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    xr = float(np.nanmax(x) - np.nanmin(x))
    yr = float(np.nanmax(y) - np.nanmin(y))
    if xr <= 0.0 or yr <= 0.0:
        return float("nan")
    xn = (x - float(np.nanmin(x))) / xr
    yn = (y - float(np.nanmin(y))) / yr
    x_closed = np.concatenate([xn, xn[:1]])
    y_closed = np.concatenate([yn, yn[:1]])
    area = 0.5 * abs(float(np.sum(x_closed[:-1] * y_closed[1:] - x_closed[1:] * y_closed[:-1])))
    return area if math.isfinite(area) else float("nan")


def _crossing_biases(x: np.ndarray, y: np.ndarray) -> List[float]:
    if x.size < 2:
        return []
    center = 0.5 * (float(np.nanmin(y)) + float(np.nanmax(y)))
    yy = y - center
    out: List[float] = []
    for i in range(x.size - 1):
        y0, y1 = float(yy[i]), float(yy[i + 1])
        x0, x1 = float(x[i]), float(x[i + 1])
        if not all(math.isfinite(v) for v in (x0, x1, y0, y1)):
            continue
        if y0 == 0.0:
            out.append(x0)
        elif y0 * y1 <= 0.0 and abs(y1 - y0) > 1e-12:
            out.append(x0 + (0.0 - y0) * (x1 - x0) / (y1 - y0))
    if len(out) <= 2:
        return out
    order = np.argsort(np.abs(np.asarray(out, dtype=float)))
    return [float(out[int(i)]) for i in order[:2]]


def _remanent_contrast(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    neg = y[x < 0]
    pos = y[x > 0]
    if neg.size == 0 or pos.size == 0:
        order = np.argsort(np.abs(x))
        vals = y[order[: min(2, y.size)]]
        if vals.size < 2:
            return float("nan")
        return float(np.nanmax(vals) - np.nanmin(vals))
    return float(np.nanmean(pos) - np.nanmean(neg))


def _scalar_features_for_rows(rows: List[Dict[str, float]], y_key: str) -> Dict[str, float]:
    x, y = _finite_xy(rows, y_key)
    if x.size == 0:
        return _empty_scalar_features()
    crossings = _crossing_biases(x, y)
    if len(crossings) >= 2:
        imprint = 0.5 * (float(crossings[0]) + float(crossings[1]))
        coercive_width = abs(float(crossings[0]) - float(crossings[1]))
    else:
        imprint = float("nan")
        coercive_width = float("nan")
    return {
        "loop_area_norm": _loop_area_norm(x, y),
        "imprint": imprint,
        "coercive_width": coercive_width,
        "remanent_contrast": _remanent_contrast(x, y),
    }


def _prefixed(prefix: str, values: Dict[str, float]) -> Dict[str, float]:
    return {prefix + k: v for k, v in values.items()}


def calculate_loop(path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> LoopResult:
    path = Path(path)
    channels = read_loop_csv(path)
    meta = dict(read_sidecar_metadata(path))
    if metadata:
        meta.update(metadata)

    cols = list(channels.keys())
    bias_col = _find_col(cols, "Bias")
    phase_col = _find_col(cols, "Phase")
    amp_col = _find_col(cols, "Amp")
    phas2_col = _find_col(cols, "Phas2") if any("phas2" in c.lower() for c in cols) else ""
    freq_col = _find_col(cols, "Freq") if any("freq" in c.lower() for c in cols) else ""
    amp2_col = _find_col(cols, "Amp2") if any("amp2" in c.lower() for c in cols) else ""
    freq2_col = _find_col(cols, "Freq2") if any("freq2" in c.lower() for c in cols) else ""

    bias = channels[bias_col]
    amp = channels[amp_col]
    phase = channels[phase_col]
    phas2 = channels[phas2_col] if phas2_col else 180.0 - phase
    freq = channels[freq_col] if freq_col else np.full_like(bias, np.nan, dtype=float)
    amp2 = channels[amp2_col] if amp2_col else amp
    freq_offset_hz, meta_phase2_offset, meta_amp2_scale = _sho_params_from_meta(meta)
    freq2 = channels[freq2_col] if freq2_col else freq + freq_offset_hz

    phas2 = phas2 + meta_phase2_offset
    amp2 = amp2 * meta_amp2_scale

    finite = np.isfinite(bias)
    bias, amp, phase, phas2, freq, amp2, freq2 = [a[finite] for a in (bias, amp, phase, phas2, freq, amp2, freq2)]
    if bias.size < 10:
        raise ValueError(f"not enough finite bias points in {path}")

    sho_cols = {}
    for key, token in (("ampd", "Ampd"), ("phasd", "Phasd"), ("qfac", "QFac"), ("freq0", "Freq0")):
        try:
            sho_cols[key] = _find_col(cols, token)
        except KeyError:
            sho_cols[key] = ""
    if all(sho_cols.values()):
        sho = {k: channels[sho_cols[k]][finite] for k in ("ampd", "phasd", "qfac", "freq0")}
    else:
        sho = solve_sho_params(amp, amp2, phase, phas2, freq, freq2)

    segments = bias_plateau_segments(bias)
    if not segments:
        raise ValueError(f"no bias plateaus found in {path}")

    rows: List[Dict[str, float]] = []
    for seg_id, (seg_start, seg_stop, core_start, core_stop) in enumerate(segments):
        rows.append(
            {
                "segment_id": float(seg_id),
                "seg_start": float(seg_start),
                "seg_stop": float(seg_stop - 1),
                "core_start": float(core_start),
                "core_stop": float(core_stop - 1),
                "bias": _mean_window(bias, core_start, core_stop),
                "amp": _mean_window(amp, core_start, core_stop),
                "phase": _mean_window(phase, core_start, core_stop),
                "phas2": _mean_window(phas2, core_start, core_stop),
                "freq": _mean_window(freq, core_start, core_stop),
                "ampd": _mean_window(sho["ampd"], core_start, core_stop),
                "phasd": _mean_window(sho["phasd"], core_start, core_stop),
                "qfac": _mean_window(sho["qfac"], core_start, core_stop),
                "freq0": _mean_window(sho["freq0"], core_start, core_stop),
            }
        )

    labels = infer_on_off_labels(np.asarray([r["bias"] for r in rows], dtype=float))
    for i, (r, label) in enumerate(zip(rows, labels)):
        r["state"] = label
        r["cycle_id"] = float(i // 2)
        r["bias_on_pair"] = float(r["bias"])
        r["bias_plot"] = float(r["bias"])

    on_vals = np.asarray([float(r["bias"]) for r in rows if r["state"] == "on"], dtype=float)
    off_vals = np.asarray([float(r["bias"]) for r in rows if r["state"] == "off"], dtype=float)
    on_scale = float(np.nanmax(np.abs(on_vals))) if on_vals.size else 0.0
    off_med = float(np.nanmedian(np.abs(off_vals))) if off_vals.size else 0.0
    if on_scale > 0.0 and off_vals.size > 0 and off_med <= 0.08 * on_scale:
        paired_rows: List[Dict[str, float]] = []
        pending_on: Optional[Dict[str, float]] = None
        cycle = 0
        for r in rows:
            if r["state"] == "on":
                r["cycle_id"] = float(cycle)
                r["bias_on_pair"] = float(r["bias"])
                r["bias_plot"] = float(r["bias"])
                pending_on = r
            elif pending_on is not None:
                paired_rows.append(pending_on)
                r["cycle_id"] = float(cycle)
                r["bias_on_pair"] = float(pending_on["bias"])
                r["bias_plot"] = float(pending_on["bias"])
                paired_rows.append(r)
                pending_on = None
                cycle += 1
        rows = paired_rows

    state_features: Dict[str, Dict[str, float]] = {}
    for state in ("on", "off"):
        state_rows = [r for r in rows if r["state"] == state and int(float(r.get("cycle_id", 0.0))) >= 1]
        raw = _scalar_features_for_rows(state_rows, "phase")
        raw.update(_prefixed("sho_", _scalar_features_for_rows(state_rows, "phasd")))
        state_features[state] = raw

    return LoopResult(points=rows, features=state_features, metadata=meta)


def write_points_csv(points: List[Dict[str, float]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "state",
        "segment_id",
        "bias",
        "bias_plot",
        "bias_on_pair",
        "cycle_id",
        "amp",
        "phase",
        "phas2",
        "freq",
        "ampd",
        "phasd",
        "qfac",
        "freq0",
        "seg_start",
        "seg_stop",
        "core_start",
        "core_stop",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in points:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
