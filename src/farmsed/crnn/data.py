"""Frame-labelled training mixtures for the CRNN.

Clips are loaded once (22.05 kHz mono), trimmed to their non-silent span and
cached. Mixtures follow the same recipe as `farmsed.soundscapes` (background
bed + animal calls at random times and loudness, overlaps allowed) and use the
same event definition (non-silent spans, gaps < 0.3 s merged, overlapping
calls of one animal merged), so every 23 ms frame gets an exact multi-hot label.
"""
from __future__ import annotations

import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..audio import load_audio
from ..config import ANIMALS, SAMPLE_RATE
from ..soundscapes import active_intervals, list_clips

MAX_CLIP_S = 8.0


def _load(path: str):
    y = load_audio(path)
    spans = active_intervals(y, SAMPLE_RATE)
    if not spans:
        return None
    a, b = int(spans[0][0] * SAMPLE_RATE), int(spans[-1][1] * SAMPLE_RATE)
    return y[a:b].astype(np.float32), [(s - spans[0][0], e - spans[0][0]) for s, e in spans]


def load_pool(roots: list[tuple[Path, set[str] | None]], workers: int = 8) -> dict[str, list]:
    """{class: [(audio, spans), ...]} for ANIMALS + 'others' from (folder, folds) pairs."""
    paths = {c: [] for c in ANIMALS + ["others"]}
    for root, folds in roots:
        for c, files in list_clips(root, folds).items():
            paths[c] += [str(p) for p in files]
    pool = {}
    with Pool(workers) as p:
        for c, files in paths.items():
            pool[c] = [r for r in p.map(_load, files, chunksize=8) if r is not None]
    return pool


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def mix(pool: dict, rng: random.Random, duration: float, n_events: tuple[int, int]):
    """One mixture: (audio [n], events [(start, end, animal)])."""
    sr = SAMPLE_RATE
    n = int(duration * sr)
    out = np.zeros(n, dtype=np.float32)
    pos = -int(rng.uniform(0, 2) * sr)
    while pos < n and pool["others"]:
        b, _ = rng.choice(pool["others"])
        b = b / (_rms(b) + 1e-9) * 0.02 * rng.uniform(0.3, 1.0)
        lo = max(pos, 0)
        seg = b[lo - pos: lo - pos + (n - lo)]
        out[lo:lo + len(seg)] += seg
        pos += max(len(b) - int(0.5 * sr), int(0.5 * sr))
    out += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.002, n).astype(np.float32)
    events = []
    for _ in range(rng.randint(*n_events)):
        animal = rng.choice([a for a in ANIMALS if pool[a]])
        y, spans = rng.choice(pool[animal])
        if len(y) > MAX_CLIP_S * sr:                          # crop long clips around a call
            s0 = rng.choice(spans)[0]
            a = max(0.0, s0 - rng.uniform(0, 0.5))
            b = a + MAX_CLIP_S
            y = y[int(a * sr): int(b * sr)]
            spans = [(max(s, a) - a, min(e, b) - a) for s, e in spans if e > a and s < b]
            spans = [(s, e) for s, e in spans if e - s >= 0.1]
            if not spans:
                continue
        if len(y) >= n:
            continue
        loud = np.concatenate([y[int(s * sr):int(e * sr)] for s, e in spans])
        y = y / (_rms(loud) + 1e-9) * 0.1 * 10 ** (rng.uniform(-12, 0) / 20)
        onset = rng.uniform(0, duration - len(y) / sr)
        st = int(onset * sr)
        out[st:st + len(y)] += y
        events += [(onset + s, onset + e, animal) for s, e in spans]
    peak = np.abs(out).max()
    if peak > 0.99:
        out = out / peak * 0.99
    # overlapping calls of the same animal -> one event (same as soundscapes.combine_overlaps)
    merged = []
    for s, e, a in sorted(events, key=lambda t: (t[2], t[0])):
        if merged and merged[-1][2] == a and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), a)
        else:
            merged.append((s, e, a))
    return out, merged


def frame_labels(events, n_frames: int, hop: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Multi-hot [n_frames, 5]; frame i is centred at i * hop / sr."""
    t = np.arange(n_frames) * hop / sr
    y = np.zeros((n_frames, len(ANIMALS)), dtype=np.float32)
    for s, e, a in events:
        y[(t >= s) & (t < e), ANIMALS.index(a)] = 1
    return y


def _make(args):
    pool, seed, duration, n_events = args
    return mix(pool, random.Random(seed), duration, n_events)


_POOL = None


def _init(pool):
    global _POOL
    _POOL = pool


def _make_global(args):
    seed, duration, n_events = args
    return mix(_POOL, random.Random(seed), duration, n_events)


def make_many(pool, count: int, seed: int, duration: float = 10.0, n_events=(0, 4), workers: int = 8):
    with Pool(workers, initializer=_init, initargs=(pool,)) as p:
        return p.map(_make_global, [(seed * 1_000_003 + i, duration, n_events) for i in range(count)], chunksize=64)
