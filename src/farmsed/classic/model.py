"""Classical approach: hand-crafted features per window + multi-label classifier.

Owner: Amjad. Implement `ClassicModel.predict_frames` and `load()`; run.py and
the evaluation already call them. Use audio.frame_audio so the time grid is
shared with the DL model, and save the fitted model to models/classic.joblib.

Starting point for features (extend freely): `window_features` below.
Training must be multi-label (e.g. OneVsRestClassifier, or one binary
classifier per class), never a single softmax label per window.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from ..config import SAMPLE_RATE

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "classic.joblib"


def window_features(frame: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Mean and std of MFCCs (+ deltas) and common spectral descriptors for one window."""
    mfcc = librosa.feature.mfcc(y=frame, sr=sr, n_mfcc=20)
    feats = [mfcc, librosa.feature.delta(mfcc),
             librosa.feature.spectral_centroid(y=frame, sr=sr),
             librosa.feature.spectral_bandwidth(y=frame, sr=sr),
             librosa.feature.spectral_rolloff(y=frame, sr=sr),
             librosa.feature.spectral_flatness(y=frame),
             librosa.feature.zero_crossing_rate(frame),
             librosa.feature.rms(y=frame)]
    return np.concatenate([np.r_[f.mean(axis=1), f.std(axis=1)] for f in feats])


class ClassicModel:
    name = "classic"

    def __init__(self, estimator=None):
        self.estimator = estimator

    def predict_frames(self, wav_path):
        raise NotImplementedError("Classical model not implemented yet (see issue tracker)")


def load() -> ClassicModel:
    import joblib
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found: train the classical model first")
    return ClassicModel(joblib.load(MODEL_PATH))
