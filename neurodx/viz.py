"""Phase 3 visualisations.

- scalp_topomap: interpolated head map of channel activity for an event
  (bipolar channels placed at the midpoint of their two 10-20 electrodes)
- eeg_probability_overlay: EEG traces with the seizure probability as a red
  heat overlay (specs.md, Diagnostics Agent)
- interactive_timeline: standalone Plotly page (probability + per-channel activity)
"""
from __future__ import annotations

import json
from html import escape as html_escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

# Azimuthal 2-D layout of the 10-20 electrodes used by CHB-MIT (x: right, y: nose)
_R = 0.8
_ANGLES = {"FP2": 18, "F8": 54, "T8": 90, "P8": 126, "O2": 162,
           "O1": 198, "P7": 234, "T7": 270, "F7": 306, "FP1": 342}
ELECTRODES: Dict[str, Tuple[float, float]] = {
    k: (_R * np.sin(np.radians(a)), _R * np.cos(np.radians(a))) for k, a in _ANGLES.items()}
ELECTRODES.update({"F3": (-0.36, 0.42), "F4": (0.36, 0.42), "FZ": (0.0, 0.40),
                   "C3": (-0.40, 0.0), "C4": (0.40, 0.0), "CZ": (0.0, 0.0),
                   "P3": (-0.36, -0.42), "P4": (0.36, -0.42), "PZ": (0.0, -0.40)})


def channel_positions(ch_names: Sequence[str]) -> Tuple[np.ndarray, List[int]]:
    pos, keep = [], []
    for i, ch in enumerate(ch_names):
        parts = ch.upper().split("-")
        if len(parts) == 2 and all(p in ELECTRODES for p in parts):
            a, b = ELECTRODES[parts[0]], ELECTRODES[parts[1]]
            pos.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
            keep.append(i)
    return np.array(pos), keep


def scalp_topomap(values: np.ndarray, ch_names: Sequence[str], title: str = "",
                  ax: Optional[plt.Axes] = None, vmax: Optional[float] = None) -> plt.Figure:
    pos, keep = channel_positions(ch_names)
    fig = ax.figure if ax is not None else plt.figure(figsize=(4.4, 4.6))
    ax = ax or fig.add_subplot(111)
    v = np.asarray(values, float)[keep]
    g = np.linspace(-1, 1, 160)
    gx, gy = np.meshgrid(g, g)
    pts = np.vstack([pos, [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)]])
    vals = np.concatenate([v, np.full(24, np.nanmin(v))])          # fade to the rim
    z = griddata(pts, vals, (gx, gy), method="cubic")
    z[gx ** 2 + gy ** 2 > 1] = np.nan
    vmax = vmax or max(float(np.nanmax(v)), 1e-6)
    im = ax.imshow(z, extent=(-1, 1, -1, 1), origin="lower", cmap="magma", vmin=0, vmax=vmax)
    ax.contour(gx, gy, z, levels=6, colors="white", linewidths=0.4, alpha=0.5)
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=1.5, color="#1f2d3d"))
    ax.add_patch(Polygon([(-0.09, 0.995), (0, 1.12), (0.09, 0.995)], closed=True, fill=False,
                         lw=1.5, color="#1f2d3d"))                    # nose
    for x in (-1, 1):                                                # ears
        ax.add_patch(matplotlib.patches.Ellipse((x * 1.03, 0), 0.08, 0.28, fill=False, lw=1.5,
                                                color="#1f2d3d"))
    for name, (x, y) in ELECTRODES.items():
        ax.plot(x, y, "o", ms=3, color="white", mec="#1f2d3d", mew=0.5)
        ax.text(x, y - 0.075, name.title(), ha="center", va="top", fontsize=6, color="#1f2d3d",
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.6})
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.1, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("activity (robust z)", fontsize=8)
    return fig


def event_topomaps(activity: np.ndarray, starts: np.ndarray, window_sec: float,
                   ch_names: Sequence[str], events: Sequence, max_events: int = 3) -> Optional[plt.Figure]:
    """One head map per detected event (mean activity over the event), or a
    single map over the most suspicious window when nothing was detected."""
    spans = [(e.onset_sec, e.offset_sec) for e in list(events)[:max_events]]
    if not spans:
        return None
    vmax = 0.0
    maps = []
    for on, off in spans:
        idx = (starts >= on - 1e-6) & (starts + window_sec <= off + 1e-6)
        if not idx.any():
            idx = np.argmin(np.abs(starts - on)) == np.arange(len(starts))
        m = np.clip(activity[:, idx].mean(axis=1), 0, None)
        maps.append(m)
        vmax = max(vmax, float(m.max()))
    fig, axes = plt.subplots(1, len(maps), figsize=(4.4 * len(maps), 4.6), squeeze=False)
    for ax, m, (on, off) in zip(axes[0], maps, spans):
        scalp_topomap(m, ch_names, f"Event {on:.0f}–{off:.0f}s", ax=ax, vmax=vmax)
    fig.tight_layout()
    return fig


def eeg_probability_overlay(signal: np.ndarray, sfreq: float, ch_names: Sequence[str],
                            starts: np.ndarray, window_sec: float, proba: np.ndarray,
                            max_points: int = 6000) -> plt.Figure:
    """Whole recording, all channels, with P(seizure) as a red background heat."""
    n = signal.shape[1]
    step = max(1, n // max_points)
    x = signal[:, ::step]
    t = np.arange(x.shape[1]) * step / sfreq
    fig, ax = plt.subplots(figsize=(11, 5.2))
    centers = starts + window_sec / 2
    heat = np.interp(t, centers, proba, left=proba[0] if len(proba) else 0,
                     right=proba[-1] if len(proba) else 0)[None, :]
    off = 6.0
    ax.imshow(heat, aspect="auto", cmap="Reds", vmin=0, vmax=1, alpha=0.75,
              extent=[0, t[-1] if len(t) else 1, -(len(ch_names) - 0.5) * off, 0.5 * off],
              interpolation="bilinear")
    for i in range(len(ch_names)):
        # keep each channel inside its lane so the red overlay stays visible
        ax.plot(t, np.clip(x[i] * 0.6, -off * 0.45, off * 0.45) - i * off, lw=0.25,
                color="#1f2d3d", alpha=0.85)
    ax.set_yticks([-i * off for i in range(len(ch_names))])
    ax.set_yticklabels(ch_names, fontsize=6.5)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.set_xlabel("time (s)")
    ax.set_title("EEG with seizure-probability overlay (red = higher P)", fontsize=9)
    fig.tight_layout()
    return fig


def interactive_timeline(path: Path, starts: np.ndarray, window_sec: float, proba: np.ndarray,
                         raw_proba: np.ndarray, activity: np.ndarray, ch_names: Sequence[str],
                         threshold: float, events: Sequence, title: str) -> Path:
    """Standalone HTML (Plotly from CDN) — zoom/hover through the recording."""
    t = (starts + window_sec / 2).round(2).tolist()
    data = [
        {"x": t, "y": np.round(raw_proba, 4).tolist(), "name": "window P", "type": "scatter",
         "line": {"color": "#9aa5b1", "width": 1}, "xaxis": "x", "yaxis": "y"},
        {"x": t, "y": np.round(proba, 4).tolist(), "name": "smoothed P", "type": "scatter",
         "line": {"color": "#1f4e79", "width": 2}, "xaxis": "x", "yaxis": "y"},
        {"x": t, "y": list(ch_names), "z": np.round(activity, 2).tolist(), "type": "heatmap",
         "colorscale": "Magma", "zmin": 0, "zmax": 10, "xaxis": "x", "yaxis": "y2",
         "colorbar": {"title": "activity", "len": 0.6, "y": 0.3}, "name": "activity"},
    ]
    shapes = [{"type": "line", "xref": "x", "yref": "y", "x0": 0, "x1": t[-1] if t else 1,
               "y0": threshold, "y1": threshold, "line": {"color": "#c0392b", "dash": "dash"}}]
    for e in events:
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": e.onset_sec,
                       "x1": e.offset_sec, "y0": 0, "y1": 1, "fillcolor": "#e67e22",
                       "opacity": 0.15, "line": {"width": 0}})
    layout = {"title": title, "height": 720, "hovermode": "x unified", "shapes": shapes,
              "xaxis": {"title": "time (s)", "anchor": "y2"},
              "yaxis": {"domain": [0.62, 1], "range": [0, 1.05], "title": "P(seizure)"},
              "yaxis2": {"domain": [0, 0.55], "autorange": "reversed", "tickfont": {"size": 9}},
              "margin": {"l": 70, "r": 20, "t": 50, "b": 50}}
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html_escape(title)}</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script></head>
<body style="font-family:system-ui,sans-serif;margin:16px"><div id="plot"></div>
<p style="font-size:12px;color:#7b8a99">Research prototype — not a medical device. Drag to zoom, double-click to reset.</p>
<script>Plotly.newPlot("plot", {json.dumps(data)}, {json.dumps(layout)}, {{responsive: true}});</script>
</body></html>"""
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path
