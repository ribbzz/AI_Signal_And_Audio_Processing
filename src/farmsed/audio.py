"""Audio loading and framing shared by every model."""
from __future__ import annotations

import numpy as np
import librosa

from .config import SAMPLE_RATE, WINDOW_S, HOP_S


def load_audio(path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file as mono float32 at `sr`."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def frame_audio(y: np.ndarray, sr: int = SAMPLE_RATE,
                window_s: float = WINDOW_S, hop_s: float = HOP_S
                ) -> tuple[np.ndarray, np.ndarray]:
    """Slice a signal into overlapping windows centered every `hop_s` seconds.

    Returns (frames [N, window_len], centers [N] in seconds). Window k is
    centered at t = k * hop_s; the signal is zero-padded so windows at the
    start and end of the file are full length.
    """
    win = int(round(window_s * sr))
    hop = int(round(hop_s * sr))
    half = win // 2
    n = max(1, (len(y) - 1) // hop + 1)
    padded = np.pad(y, (half, win))
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)[::hop][:n]
    return windows, np.arange(n) * hop / sr
