"""End-to-end pipeline: one .wav in -> events JSON + plot out.

    uv run python run.py recording.wav --model classic
    uv run python run.py recording.wav --model dl --out outputs/ --params params/dl.json
    uv run python run.py data/soundscapes/soundscape_000.wav --model baseline \
        --ref data/soundscapes/soundscape_000.json      # also prints the score

Models: classic, dl, baseline (energy placeholder, for testing the pipeline).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from farmsed.audio import load_audio
from farmsed.config import SAMPLE_RATE
from farmsed.evaluate import format_table, match, scores
from farmsed.interface import load_model
from farmsed.postprocess import PostParams, events_to_json, frames_to_events, load_events
from farmsed.visualize import plot_events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--model", default="classic", choices=["classic", "dl", "crnn", "hybrid", "stacked", "baseline"])
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--params", type=Path, default=None,
                    help="post-processing JSON; defaults to params/<model>.json if it exists")
    ap.add_argument("--ref", type=Path, default=None, help="reference events JSON to overlay and score")
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = load_model(args.model)
    params_path = args.params or Path(__file__).resolve().parent / "params" / f"{args.model}.json"
    params = PostParams.load(params_path if params_path.exists() else None)

    times, probs = model.predict_frames(args.wav)
    y = load_audio(args.wav)
    step = float(times[1] - times[0]) if len(times) > 1 else 0.25
    hop_s = step if step < 0.1 else 0.25   # windowed models keep their 0.25 s grid; the CRNN uses its 23 ms frames
    events = frames_to_events(times, probs, params, duration=len(y) / SAMPLE_RATE, hop_s=hop_s)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.wav.stem}_{args.model}"
    json_path, png_path = args.out / f"{stem}.json", args.out / f"{stem}.png"
    json_path.write_text(json.dumps(events_to_json(events), indent=1))
    reference = load_events(args.ref) if args.ref else None
    plot_events(y, events, png_path, reference=reference,
                title=f"{args.wav.name}: {len(events)} events detected ({args.model} model)")

    print(f"{len(events)} events -> {json_path}\nplot -> {png_path}")
    if reference is not None:
        print(format_table(scores(match(events, reference))))
    print(f"done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
