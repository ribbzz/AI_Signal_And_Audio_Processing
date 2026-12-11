"""Hybrid: a weighted average of the classical model, the CNN and the CRNN.

All three scores are put on the CRNN's 23 ms grid (the windowed models' 0.25 s
scores are linearly interpolated) and averaged per animal with weights chosen
on the fold-4 validation minutes (`scripts/tune_hybrid.py`, stored in
params/hybrid.json). Background = 1 - max(animals).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import ANIMALS, CLASSES

PARAMS_PATH = Path(__file__).resolve().parents[3] / "params" / "hybrid.json"
MEMBERS = ("classic", "dl", "crnn")


def fuse(outputs: dict, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    """outputs: {member: (times, probs)}; weights: {member: w}. Returns (crnn_times, fused probs)."""
    times = outputs["crnn"][0]
    fused = np.zeros((len(times), len(CLASSES)), dtype=np.float32)
    total = sum(weights.get(m, 0.0) for m in outputs)
    for m, (t, p) in outputs.items():
        w = weights.get(m, 0.0) / total
        if w == 0:
            continue
        for k in range(len(ANIMALS)):
            fused[:, k] += w * (p[:, k] if m == "crnn" else np.interp(times, t, p[:, k]))
    fused[:, CLASSES.index("background")] = 1 - fused[:, :len(ANIMALS)].max(axis=1)
    return times, fused


class HybridModel:
    name = "hybrid"

    def __init__(self, members: dict, weights: dict):
        self.members, self.weights = members, weights

    def predict_frames(self, wav_path):
        outputs = {m: model.predict_frames(wav_path) for m, model in self.members.items() if self.weights.get(m, 0) > 0}
        return fuse(outputs, self.weights)


def load() -> HybridModel:
    from ..interface import load_model
    weights = json.loads(PARAMS_PATH.read_text())["weights"]
    return HybridModel({m: load_model(m) for m in MEMBERS if weights.get(m, 0) > 0}, weights)
