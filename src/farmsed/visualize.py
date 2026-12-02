"""Spectrogram + one timeline row per animal, with detected events drawn as bars.

If reference events are given they are drawn as a hatched outline under each
prediction row, so mistakes are visible at a glance.
"""
from __future__ import annotations

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from .config import ANIMALS, SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS
from .postprocess import Event

# Validated categorical palette (fixed order = config.ANIMALS). Row labels carry
# identity too, so color is never the only cue.
COLORS = {"dog": "#2a78d6", "cat": "#eb6834", "sheep": "#1baf7a",
          "cow": "#eda100", "rooster": "#e87ba4"}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def plot_events(y: np.ndarray, events: list[Event], out_path, title: str = "",
                reference: list[Event] | None = None, sr: int = SAMPLE_RATE) -> None:
    duration = len(y) / sr
    fig, (ax_s, ax_e) = plt.subplots(
        2, 1, figsize=(14, 6.5), sharex=True, facecolor=SURFACE,
        gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.08})
    for ax in (ax_s, ax_e):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    db = librosa.power_to_db(mel, ref=np.max)
    ax_s.imshow(db, origin="lower", aspect="auto", cmap="Greys", vmin=-80, vmax=0,
                extent=[0, duration, 0, N_MELS], interpolation="nearest")
    ax_s.set_ylabel("mel band", color=INK_2, fontsize=9)
    if title:
        ax_s.set_title(title, loc="left", color=INK, fontsize=12, pad=10)

    lane_h = 0.62
    for row, animal in enumerate(ANIMALS[::-1]):
        base = row
        if reference is not None:
            for ev in (e for e in reference if e.animal == animal):
                ax_e.add_patch(Rectangle((ev.start, base - 0.4), ev.end - ev.start, 0.16,
                                         facecolor="none", edgecolor=INK_2, hatch="////",
                                         linewidth=0.8))
        for ev in (e for e in events if e.animal == animal):
            ax_e.add_patch(Rectangle((ev.start, base - lane_h / 2 + (0.08 if reference else 0)),
                                     ev.end - ev.start, lane_h - (0.16 if reference else 0),
                                     facecolor=COLORS[animal], edgecolor=SURFACE, linewidth=2))
    ax_e.set_yticks(range(len(ANIMALS)), ANIMALS[::-1])
    ax_e.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
    ax_e.set_ylim(-0.6, len(ANIMALS) - 0.4)
    ax_e.set_xlim(0, duration)
    ax_e.set_xlabel("time (s)", color=INK_2, fontsize=9)
    ax_e.grid(axis="x", color=GRID, linewidth=0.8)
    ax_e.set_axisbelow(True)
    if reference is not None:
        ax_e.legend(handles=[Patch(facecolor=INK_2, label="detected (colored bar)"),
                             Patch(facecolor="none", edgecolor=INK_2, hatch="////", label="reference")],
                    loc="upper right", bbox_to_anchor=(1, 1.13), ncol=2, frameon=False,
                    fontsize=9, labelcolor=INK_2)
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
