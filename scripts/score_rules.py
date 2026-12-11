"""Score run.py outputs under several matching rules (docs/notes.md, "How strict is our scoring?").

    uv run --no-sync python scripts/score_rules.py --pred outputs --ref data/test --model dl

Rules: both ends within 0.5 s (our main metric), start within 0.5 s only, and
any overlap in time; each also with calls of one animal less than 1 s apart
merged into one reference event.
"""
import argparse
from pathlib import Path

from farmsed.config import ANIMALS
from farmsed.postprocess import Event, load_events

RULES = {
    "both ends within 0.5 s (ours)": lambda p, r: abs(p.start - r.start) <= .5 and abs(p.end - r.end) <= .5,
    "start within 0.5 s only": lambda p, r: abs(p.start - r.start) <= .5,
    "any overlap": lambda p, r: p.start < r.end and r.start < p.end,
}


def merge(events, gap):
    out = []
    for e in sorted(events, key=lambda e: (e.animal, e.start)):
        if out and out[-1].animal == e.animal and e.start - out[-1].end < gap:
            out[-1] = Event(out[-1].start, max(out[-1].end, e.end), e.animal)
        else:
            out.append(e)
    return out


def count(pred, ref, ok):
    tp = fp = fn = 0
    for a in ANIMALS:
        P = [e for e in pred if e.animal == a]
        R = [e for e in ref if e.animal == a]
        pairs = sorted((abs(p.start - r.start) + abs(p.end - r.end), i, j)
                       for i, p in enumerate(P) for j, r in enumerate(R) if ok(p, r))
        used_p, used_r = set(), set()
        for _, i, j in pairs:
            if i not in used_p and j not in used_r:
                used_p.add(i)
                used_r.add(j)
        tp += len(used_p)
        fp += len(P) - len(used_p)
        fn += len(R) - len(used_r)
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True, help="folder with <name>_<model>.json from run.py")
    ap.add_argument("--ref", type=Path, required=True, help="folder with reference <name>.json")
    ap.add_argument("--model", choices=["classic", "dl", "crnn", "hybrid", "stacked", "baseline"], required=True)
    args = ap.parse_args()
    for label, gap in (("each call separate", None), ("calls < 1 s apart merged", 1.0)):
        for name, ok in RULES.items():
            tp = fp = fn = 0
            for ref_path in sorted(args.ref.glob("*.json")):
                ref = load_events(ref_path)
                pred = load_events(args.pred / f"{ref_path.stem}_{args.model}.json")
                if gap:
                    ref = merge(ref, gap)
                a, b, c = count(pred, ref, ok)
                tp, fp, fn = tp + a, fp + b, fn + c
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f = 2 * p * r / (p + r) if p + r else 0.0
            print(f"{label:26} {name:30} F1 {f:.2f}  P {p:.2f}  R {r:.2f}")


if __name__ == "__main__":
    main()
