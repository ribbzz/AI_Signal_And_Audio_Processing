"""Event-based scoring with the project's ±0.5 s tolerance.

A predicted event matches a reference event of the same animal when BOTH its
start and its end are within `tolerance` seconds. Each reference event can be
matched once (greedy, closest first). Reports precision, recall and F1 per
animal and micro-averaged overall.

    python -m farmsed.evaluate --pred outputs/ --ref data/soundscapes/
matches <name>.json in --pred with <name>.json in --ref.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import ANIMALS, TOLERANCE_S
from .postprocess import Event, load_events


def match(pred: list[Event], ref: list[Event], tolerance: float = TOLERANCE_S
          ) -> dict[str, dict[str, int]]:
    counts = {a: {"tp": 0, "fp": 0, "fn": 0} for a in ANIMALS}
    for a in ANIMALS:
        p = [e for e in pred if e.animal == a]
        r = [e for e in ref if e.animal == a]
        pairs = sorted(
            (abs(pe.start - re.start) + abs(pe.end - re.end), i, j)
            for i, pe in enumerate(p) for j, re in enumerate(r)
            if abs(pe.start - re.start) <= tolerance and abs(pe.end - re.end) <= tolerance)
        used_p, used_r = set(), set()
        for _, i, j in pairs:
            if i not in used_p and j not in used_r:
                used_p.add(i); used_r.add(j)
        counts[a]["tp"] = len(used_p)
        counts[a]["fp"] = len(p) - len(used_p)
        counts[a]["fn"] = len(r) - len(used_r)
    return counts


def scores(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    def prf(tp, fp, fn):
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    out = {a: prf(**c) for a, c in counts.items()}
    total = {k: sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn")}
    out["overall"] = prf(**total)
    return out


def add(a: dict, b: dict) -> dict:
    return {cls: {k: a[cls][k] + b[cls][k] for k in a[cls]} for cls in a}


def format_table(s: dict[str, dict[str, float]]) -> str:
    lines = [f"{'class':<10}{'P':>7}{'R':>7}{'F1':>7}{'TP':>6}{'FP':>6}{'FN':>6}"]
    for cls, v in s.items():
        lines.append(f"{cls:<10}{v['precision']:>7.2f}{v['recall']:>7.2f}{v['f1']:>7.2f}"
                     f"{v['tp']:>6}{v['fp']:>6}{v['fn']:>6}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True, help="folder of predicted <name>.json")
    ap.add_argument("--ref", type=Path, required=True, help="folder of reference <name>.json")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE_S)
    ap.add_argument("--model", choices=["classic", "dl", "crnn", "hybrid", "stacked", "baseline"], help="score run.py outputs for this model")
    args = ap.parse_args()
    total = None
    for ref_path in sorted(args.ref.glob("*.json")):
        pred_path = args.pred / (f"{ref_path.stem}_{args.model}.json" if args.model else ref_path.name)
        pred = load_events(pred_path)
        c = match(pred, load_events(ref_path), args.tolerance)
        total = c if total is None else add(total, c)
    if total is None:
        raise SystemExit(f"no reference .json files in {args.ref}")
    print(format_table(scores(total)))


if __name__ == "__main__":
    main()
