"""Generate synthetic ~1 minute farmyard recordings with ground-truth events.

Animal clips are placed at random times over a background bed made from the
`others` clips plus a little noise, with deliberate overlaps and random
loudness. The ground truth for each placed clip is its NON-SILENT parts
(ESC-50 clips contain silence padding), so event boundaries are realistic.

    python -m farmsed.soundscapes --data data/seed --out data/soundscapes --n 20 --folds 5

Use --folds to build soundscapes only from clips your models did NOT train on
(ESC-50 file names start with the fold number, e.g. 5-9032-A-0.wav).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .audio import load_audio
from .config import ANIMALS, SAMPLE_RATE
from .postprocess import Event, events_to_json

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg"}


def list_clips(root: Path, folds: set[str] | None) -> dict[str, list[Path]]:
    out = {}
    for cls in ANIMALS + ["others"]:
        files = sorted(p for p in (root / cls).glob("*") if p.suffix.lower() in AUDIO_EXT)
        if folds:
            files = [p for p in files if p.name.split("-")[0] in folds]
        out[cls] = files
    return out


def active_intervals(y: np.ndarray, sr: int, top_db: float = 30, merge_gap_s: float = 0.3
                     ) -> list[tuple[float, float]]:
    """Non-silent parts of a clip, in seconds, with short gaps merged."""
    spans = [(s / sr, e / sr) for s, e in librosa.effects.split(y, top_db=top_db)]
    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= 0.1]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def combine_overlaps(events: list[Event]) -> list[Event]:
    """One reference interval per continuously active species."""
    merged = []
    for event in sorted(events, key=lambda e: (e.animal, e.start)):
        if merged and merged[-1].animal == event.animal and event.start <= merged[-1].end:
            previous = merged[-1]
            merged[-1] = Event(previous.start, max(previous.end, event.end), event.animal)
        else:
            merged.append(event)
    return sorted(merged, key=lambda e: (e.start, e.animal))


def make_soundscape(clips: dict[str, list[Path]], rng: random.Random, duration: float = 60.0,
                    n_events: tuple[int, int] = (8, 16), sr: int = SAMPLE_RATE
                    ) -> tuple[np.ndarray, list[Event]]:
    n = int(duration * sr)
    bed = np.zeros(n, dtype=np.float32)
    pos = 0
    while pos < n and clips["others"]:                     # background bed
        b = load_audio(rng.choice(clips["others"]), sr)
        b = b / (_rms(b) + 1e-9) * 0.02 * rng.uniform(0.3, 1.0)
        bed[pos:pos + len(b)] += b[: n - pos]
        pos += len(b) - int(0.5 * sr)
    bed += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 0.002, n).astype(np.float32)

    mix = bed.copy()
    events: list[Event] = []
    for _ in range(rng.randint(*n_events)):
        animal = rng.choice([a for a in ANIMALS if clips[a]])
        y = load_audio(rng.choice(clips[animal]), sr)
        spans = active_intervals(y, sr)
        if not spans:
            continue
        y = y[int(spans[0][0] * sr): int(spans[-1][1] * sr)]   # trim silence padding
        spans = [(s - spans[0][0], e - spans[0][0]) for s, e in spans]
        if len(y) >= n:
            continue
        loud = np.concatenate([y[int(s * sr):int(e * sr)] for s, e in spans])
        y = y / (_rms(loud) + 1e-9) * 0.1 * 10 ** (rng.uniform(-12, 0) / 20)
        onset = rng.uniform(0, duration - len(y) / sr)
        start = int(onset * sr)
        mix[start:start + len(y)] += y
        events += [Event(round(onset + s, 2), round(onset + e, 2), animal) for s, e in spans]

    peak = np.abs(mix).max()
    if peak > 0.99:
        mix = mix / peak * 0.99
    return mix, combine_overlaps(events)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with dog/ cat/ sheep/ cow/ rooster/ others/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--folds", default="", help="comma-separated ESC-50 folds to draw clips from, e.g. 5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    clips = list_clips(args.data, set(args.folds.split(",")) if args.folds else None)
    for cls, files in clips.items():
        print(f"{cls:<8} {len(files)} clips")
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for i in range(args.n):
        mix, events = make_soundscape(clips, rng, args.duration)
        name = f"soundscape_{i:03d}"
        sf.write(args.out / f"{name}.wav", mix, SAMPLE_RATE)
        (args.out / f"{name}.json").write_text(json.dumps(events_to_json(events), indent=1))
        print(f"{name}: {len(events)} events")


if __name__ == "__main__":
    main()
