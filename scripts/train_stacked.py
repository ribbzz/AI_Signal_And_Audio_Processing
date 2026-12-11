"""Train the stacked head on fold-4 minutes the base models never trained on.

    uv run --no-sync python -m farmsed.soundscapes --data data/seed --out data/stack_train --n 40 --folds 4 --seed 400
    uv run --no-sync python scripts/train_stacked.py --train data/stack_train --variant own

Every 23 ms frame gets a 0/1 label per animal from the minute's true events;
one logistic regression per animal is fitted on the three models' score
logits. Writes models/stacked.json (coefficients as plain numbers).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from farmsed.config import ANIMALS
from farmsed.interface import load_model
from farmsed.postprocess import load_events
from farmsed.stacked.model import HEAD_PATH, MEMBERS, design, member_logits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--variant", choices=["own", "all"], default="own")
    ap.add_argument("--C", type=float, default=1.0, help="inverse regularisation strength")
    args = ap.parse_args()
    models = {m: load_model(m) for m in MEMBERS}
    X, Y = [], []
    for wav in sorted(args.train.glob("*.wav")):
        times, feats = member_logits({m: models[m].predict_frames(wav) for m in MEMBERS})
        y = np.zeros((len(times), len(ANIMALS)), np.float32)
        for e in load_events(wav.with_suffix(".json")):
            y[(times >= e.start) & (times < e.end), ANIMALS.index(e.animal)] = 1
        X.append(feats); Y.append(y)
    X, Y = np.concatenate(X), np.concatenate(Y)
    print(f"{len(X)} frames from {len(list(args.train.glob('*.wav')))} minutes; positive share {Y.mean(0).round(3)}")
    head = {"variant": args.variant, "members": list(MEMBERS), "coef": {}, "intercept": {}}
    for k, a in enumerate(ANIMALS):
        clf = LogisticRegression(C=args.C, max_iter=2000).fit(design(X, k, args.variant), Y[:, k])
        head["coef"][a] = clf.coef_[0].round(4).tolist()
        head["intercept"][a] = round(float(clf.intercept_[0]), 4)
        if args.variant == "own":
            w = dict(zip(["classical", "CNN", "CRNN"], clf.coef_[0].round(2)))
            print(f"{a:8} weights {w}  bias {clf.intercept_[0]:+.2f}")
    HEAD_PATH.write_text(json.dumps(head, indent=1) + "\n")
    print(f"saved {HEAD_PATH}")


if __name__ == "__main__":
    main()
