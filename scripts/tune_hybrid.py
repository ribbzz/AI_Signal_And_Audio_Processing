"""Choose the hybrid's weights and event settings on validation recordings only.

    uv run --no-sync python scripts/tune_hybrid.py --validation data/validation

For every weight combination (steps of 0.25 over classic / CNN / CRNN, CRNN
weight > 0 so the 23 ms grid exists), the per-animal event settings are tuned
exactly as in scripts/tune.py; the combination with the best validation event
F1 wins. Writes params/hybrid.json (weights + per-animal settings).
"""
import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from farmsed.config import ANIMALS
from farmsed.evaluate import match
from farmsed.hybrid.model import MEMBERS, PARAMS_PATH, fuse
from farmsed.interface import load_model
from farmsed.postprocess import PostParams, frames_to_events, load_events


def tune_events(cases, hop):
    """Per-animal grid search (same grid as tune.py for frame-level models). Returns (settings, counts)."""
    best = {a: (-1, None, None) for a in ANIMALS}
    for on in (.25, .4, .55, .7, .85):
        for median in (1, 5, 9, 15):
            for gap in (.1, .2, .35, .55):
                prm = PostParams(on=on, off=on * .75, median_frames=median, min_gap_s=gap, min_dur_s=.20)
                counts = {a: [0, 0, 0] for a in ANIMALS}
                for (times, probs), duration, ref in cases:
                    found = match(frames_to_events(times, probs, prm, duration, hop_s=hop), ref)
                    for a in ANIMALS:
                        counts[a] = [counts[a][0] + found[a]["tp"], counts[a][1] + found[a]["fp"], counts[a][2] + found[a]["fn"]]
                for a, (tp, fp, fn) in counts.items():
                    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
                    if f1 > best[a][0]:
                        best[a] = (f1, asdict(prm), (tp, fp, fn))
    tp, fp, fn = (sum(best[a][2][i] for a in ANIMALS) for i in range(3))
    return {a: best[a][1] for a in ANIMALS}, 2 * tp / max(1, 2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", type=Path, required=True)
    args = ap.parse_args()
    models = {m: load_model(m) for m in MEMBERS}
    files = sorted(args.validation.glob("*.wav"))
    raw = [({m: models[m].predict_frames(w) for m in MEMBERS}, sf.info(w).duration, load_events(w.with_suffix(".json"))) for w in files]
    steps = (0, .25, .5, .75, 1)
    results = []
    for wc, wd, wr in itertools.product(steps, steps, steps):
        if wr == 0 or abs(wc + wd + wr - 1) > 1e-9:
            continue
        weights = {"classic": wc, "dl": wd, "crnn": wr}
        cases = [(fuse(outs, weights), dur, ref) for outs, dur, ref in raw]
        hop = float(cases[0][0][0][1] - cases[0][0][0][0])
        settings, f1 = tune_events(cases, hop)
        results.append((f1, weights, settings))
        print(f"classic {wc:.2f}  cnn {wd:.2f}  crnn {wr:.2f}  ->  validation event F1 {f1:.3f}", flush=True)
    f1, weights, settings = max(results, key=lambda r: r[0])
    PARAMS_PATH.write_text(json.dumps({"weights": weights, **settings}, indent=2) + "\n")
    print(f"best: {weights}  validation F1 {f1:.3f}  -> {PARAMS_PATH}")


if __name__ == "__main__":
    main()
