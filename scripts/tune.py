"""Choose event thresholds on validation recordings only."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from farmsed.config import ANIMALS
from farmsed.interface import load_model
from farmsed.evaluate import match
from farmsed.postprocess import PostParams, load_events, frames_to_events
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--model", choices=["classic", "dl", "crnn", "stacked"], required=True)
    args = parser.parse_args()
    model = load_model(args.model)
    cases = [(model.predict_frames(p), sf.info(p).duration, load_events(p.with_suffix(".json")))
             for p in sorted(args.validation.glob("*.wav"))]
    if not cases:
        parser.error("validation folder contains no WAV files")
    best = {a: -1 for a in ANIMALS}
    settings = {}
    step = float(cases[0][0][0][1] - cases[0][0][0][0])
    hop = step if step < 0.1 else 0.25    # windowed models keep their 0.25 s grid
    fine = hop < 0.1                      # frame-level model (CRNN): smoothing spans more frames
    medians = (1, 5, 9, 15) if fine else (1, 3)
    gaps = (.1, .2, .35, .55) if fine else (.20, .55)
    for on in (.25, .4, .55, .7, .85):
        for median in medians:
            for gap in gaps:
                params = PostParams(on=on, off=on*.75, median_frames=median, min_gap_s=gap, min_dur_s=.20)
                counts = {a: [0, 0, 0] for a in ANIMALS}
                for (times, probs), duration, ref in cases:
                    found = match(frames_to_events(times, probs, params, duration, hop_s=hop), ref)
                    for a in ANIMALS:
                        for i, key in enumerate(("tp", "fp", "fn")):
                            counts[a][i] += found[a][key]
                for a, (tp, fp, fn) in counts.items():
                    f1 = 2*tp / max(1, 2*tp + fp + fn)
                    if f1 > best[a]:
                        best[a], settings[a] = f1, asdict(params)
    Path(f"params/{args.model}.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(best)


if __name__ == "__main__":
    main()
