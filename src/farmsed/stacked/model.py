"""Stacked hybrid: a trained head decides, per animal, how much to trust each model.

The fixed-weight hybrid gives every animal the same 50/25/25 mix. Here a
logistic regression per animal takes the three models' scores (as logits, on
the CRNN's 23 ms grid) and learns its own weights, e.g. "for dog, trust the
CNN". Variant "own": each animal sees only the three scores for that animal
(3 weights + bias, easy to read). Variant "all": each animal sees all 15
scores, so e.g. a high CNN sheep score can lower the cow probability.

The head is trained on fold-4 minutes the base models never trained on
(scripts/train_stacked.py) and stored as plain numbers in models/stacked.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import ANIMALS, CLASSES

ROOT = Path(__file__).resolve().parents[3]
HEAD_PATH = ROOT / "models" / "stacked.json"
MEMBERS = ("classic", "dl", "crnn")


def member_logits(outputs: dict) -> tuple[np.ndarray, np.ndarray]:
    """{member: (times, probs)} -> (crnn times [T], logits [T, 3 members, 5 animals])."""
    times = outputs["crnn"][0]
    feats = np.zeros((len(times), len(MEMBERS), len(ANIMALS)), dtype=np.float32)
    for j, m in enumerate(MEMBERS):
        t, p = outputs[m]
        for k in range(len(ANIMALS)):
            v = p[:, k] if m == "crnn" else np.interp(times, t, p[:, k])
            v = np.clip(v, 1e-4, 1 - 1e-4)
            feats[:, j, k] = np.log(v / (1 - v))
    return times, feats


def design(feats: np.ndarray, k: int, variant: str) -> np.ndarray:
    """Features used by animal k's regression."""
    return feats[:, :, k] if variant == "own" else feats.reshape(len(feats), -1)


def apply_head(feats: np.ndarray, head: dict) -> np.ndarray:
    probs = np.zeros((len(feats), len(CLASSES)), dtype=np.float32)
    for k, a in enumerate(ANIMALS):
        z = design(feats, k, head["variant"]) @ np.asarray(head["coef"][a]) + head["intercept"][a]
        probs[:, k] = 1 / (1 + np.exp(-z))
    probs[:, CLASSES.index("background")] = 1 - probs[:, :len(ANIMALS)].max(axis=1)
    return probs


class StackedModel:
    name = "stacked"

    def __init__(self, members: dict, head: dict):
        self.members, self.head = members, head

    def predict_frames(self, wav_path):
        times, feats = member_logits({m: model.predict_frames(wav_path) for m, model in self.members.items()})
        return times, apply_head(feats, self.head)


def load() -> StackedModel:
    from ..interface import load_model
    return StackedModel({m: load_model(m) for m in MEMBERS}, json.loads(HEAD_PATH.read_text()))
