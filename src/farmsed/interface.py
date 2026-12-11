"""The contract every model implements, and a loader used by run.py.

A model is any object with:

    name: str
    predict_frames(wav_path) -> (times [N] seconds, probs [N, len(CLASSES)])

`probs` are independent per-class probabilities in [0, 1] (multi-label: rows do
NOT need to sum to 1). Column order is config.CLASSES. `times` are window
centers, normally produced by audio.frame_audio so all models share one grid.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from .audio import load_audio, frame_audio
from .config import CLASSES


class FramePredictor(Protocol):
    name: str

    def predict_frames(self, wav_path) -> tuple[np.ndarray, np.ndarray]: ...


class EnergyBaseline:
    """Placeholder model so the pipeline runs before the real models exist.

    Loud windows get a flat 'some animal' score, quiet windows are background.
    It is NOT a classifier; it only exercises post-processing, plotting and
    scoring end to end.
    """

    name = "energy-baseline"

    def predict_frames(self, wav_path):
        frames, times = frame_audio(load_audio(wav_path))
        rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
        db = 20 * np.log10(rms / (rms.max() + 1e-12))
        loud = np.clip((db + 30) / 20, 0, 1)           # -30 dB -> 0, -10 dB -> 1
        probs = np.zeros((len(times), len(CLASSES)), dtype=np.float32)
        probs[:, :5] = loud[:, None] * 0.6
        probs[:, 5] = 1 - loud
        return times, probs


def load_model(name: str) -> FramePredictor:
    """Return a ready-to-use model by name: 'classic', 'dl', 'crnn' or 'baseline'."""
    if name == "classic":
        from .classic.model import load
        return load()
    if name == "dl":
        from .dl.model import load
        return load()
    if name == "stacked":
        from .stacked.model import load
        return load()
    if name == "hybrid":
        from .hybrid.model import load
        return load()
    if name == "crnn":
        from .crnn.model import load
        return load()
    if name == "baseline":
        return EnergyBaseline()
    raise ValueError(f"unknown model {name!r}; expected classic, dl, crnn or baseline")
