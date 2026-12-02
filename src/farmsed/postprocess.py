"""Turn frame-level probabilities into sound events.

Steps, applied to each animal class independently (classes may overlap):
1. median smoothing of the probability curve (removes one-frame flickers)
2. hysteresis thresholding: an event starts when p > `on` and continues
   while p > `off` (off <= on), so a noisy middle does not split an event
3. gap filling: events of the same class separated by < `min_gap_s` merge
4. minimum duration: events shorter than `min_dur_s` are dropped

All parameters are per class so they can be tuned on the soundscapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json

import numpy as np
from scipy.signal import medfilt

from .config import ANIMALS, CLASSES, HOP_S


@dataclass
class Event:
    start: float
    end: float
    animal: str

    def to_json(self) -> dict:
        return {"event_start": f"{self.start:.2f}", "event_end": f"{self.end:.2f}",
                "animal": self.animal}


@dataclass
class PostParams:
    on: float = 0.5
    off: float = 0.35
    median_frames: int = 3       # odd; 1 disables smoothing
    min_gap_s: float = 0.5
    min_dur_s: float = 0.3

    @staticmethod
    def load(path) -> dict[str, "PostParams"]:
        """Load {animal: PostParams} from JSON; missing classes use defaults."""
        raw = json.loads(open(path).read()) if path else {}
        default = PostParams(**raw.get("default", {}))
        return {a: PostParams(**{**asdict(default), **raw.get(a, {})}) for a in ANIMALS}


def _segments(active: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i, j) where `active` is True."""
    edges = np.diff(np.concatenate([[0], active.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _hysteresis(p: np.ndarray, on: float, off: float) -> np.ndarray:
    weak = p > off
    out = np.zeros_like(weak)
    for i, j in _segments(weak):
        if (p[i:j] > on).any():
            out[i:j] = True
    return out


def frames_to_events(times: np.ndarray, probs: np.ndarray,
                     params: dict[str, PostParams] | PostParams | None = None,
                     duration: float | None = None, hop_s: float = HOP_S) -> list[Event]:
    """Convert (times [N], probs [N, len(CLASSES)]) into a sorted event list.

    Each frame stands for the interval [t - hop/2, t + hop/2] around its center.
    """
    if params is None or isinstance(params, PostParams):
        params = {a: params or PostParams() for a in ANIMALS}
    if duration is None:
        duration = float(times[-1] + hop_s / 2) if len(times) else 0.0
    events: list[Event] = []
    for animal in ANIMALS:
        prm = params[animal]
        p = probs[:, CLASSES.index(animal)].astype(float)
        if prm.median_frames > 1 and len(p) >= prm.median_frames:
            p = medfilt(p, prm.median_frames)
        spans = [(max(0.0, times[i] - hop_s / 2), min(duration, times[j - 1] + hop_s / 2))
                 for i, j in _segments(_hysteresis(p, prm.on, prm.off))]
        merged: list[list[float]] = []
        for s, e in spans:
            if merged and s - merged[-1][1] < prm.min_gap_s:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        events += [Event(s, e, animal) for s, e in merged if e - s >= prm.min_dur_s]
    return sorted(events, key=lambda ev: (ev.start, ev.animal))


def events_to_json(events: list[Event]) -> list[dict]:
    return [ev.to_json() for ev in events]


def load_events(path) -> list[Event]:
    """Read events in the project JSON format (used for predictions and ground truth)."""
    return [Event(float(d["event_start"]), float(d["event_end"]), d["animal"])
            for d in json.loads(open(path).read())]
