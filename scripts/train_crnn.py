"""Train the CRNN on frame-labelled mixtures. Run from the repository root.

    uv run --no-sync python scripts/train_crnn.py --data data/seed --extra data/extra

Training mixtures use ESC-50 folds 1-3 (+ extra audio); validation mixtures use
fold 4 and pick the best epoch. Fold 5 is never touched. Saves models/crnn.pt.
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from farmsed.crnn.data import frame_labels, load_pool, make_many
from farmsed.crnn.model import CRNN, HOP, MODEL_PATH


def features(net, pool, count, seed, n_frames, dev, batch=1000):
    """Generate mixtures in batches and keep only fp16 log-mel + frame labels (raw audio is too big)."""
    xs, ys = [], []
    for k in range(0, count, batch):
        mixes = make_many(pool, min(batch, count - k), seed * 1000 + k)
        wave = torch.from_numpy(np.stack([m[0] for m in mixes]))
        with torch.no_grad():
            for i in range(0, len(wave), 100):
                xs.append(net.frontend.logmel(wave[i:i + 100].to(dev)).half().cpu())
        ys.append(torch.from_numpy(np.stack([frame_labels(m[1], n_frames, HOP) for m in mixes])))
        del mixes, wave
    return torch.cat(xs), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--extra", type=Path, action="append", default=[])
    ap.add_argument("--train", type=int, default=12000, help="10 s training mixtures")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    train_pool = load_pool([(args.data, {"1", "2", "3"})] + [(e, None) for e in args.extra])
    val_pool = load_pool([(args.data, {"4"})])
    print("clips:", {k: len(v) for k, v in train_pool.items()}, f"({time.time() - t0:.0f} s)", flush=True)
    n_frames = 10 * 22050 // HOP + 1
    net = CRNN().to(dev)
    xtr, ytr = features(net, train_pool, args.train, args.seed, n_frames, dev)
    xva, yva = features(net, val_pool, 800, args.seed + 1, n_frames, dev)
    print(f"mixtures ready: train {tuple(xtr.shape)}, val {tuple(xva.shape)}, positive frames {ytr.mean(0).mean(0).numpy().round(3)}"
          f" ({time.time() - t0:.0f} s)", flush=True)
    sample = xtr[:2000].float()                    # per-band normalisation from training audio
    net.frontend.mean.copy_(sample.mean(dim=(0, 2))[:, None].to(dev))
    net.frontend.std.copy_((sample.std(dim=(0, 2))[:, None] + 1e-3).to(dev))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.epochs * ((len(xtr) + 31) // 32))
    lossf = torch.nn.BCEWithLogitsLoss()
    best = (1e9, None)
    for epoch in range(args.epochs):
        net.train()
        for idx in torch.randperm(len(xtr)).split(32):
            x = xtr[idx].to(dev).float() + 2 * torch.empty(len(idx), 1, 1, device=dev).uniform_(0.5, 1.5).log()  # random gain
            loss = lossf(net.forward_logmel(x), ytr[idx].to(dev))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
        net.eval(); vl, tp, fp, fn = 0.0, 0, 0, 0
        with torch.no_grad():
            for i in range(0, len(xva), 64):
                out = net.forward_logmel(xva[i:i + 64].to(dev).float()); yv = yva[i:i + 64].to(dev)
                vl += lossf(out, yv).item() * len(out)
                p = out.sigmoid() > 0.5
                tp += (p & (yv > 0)).sum().item(); fp += (p & (yv == 0)).sum().item(); fn += (~p & (yv > 0)).sum().item()
        vl /= len(xva); f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        tag = ""
        if vl < best[0]:
            best = (vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}); tag = "  *best"
        print(f"epoch {epoch + 1:2d}/{args.epochs}  train {loss.item():.3f}  val {vl:.3f}  val frame-F1 {f1:.3f}{tag}  ({time.time() - t0:.0f} s)", flush=True)
    torch.save(best[1], MODEL_PATH)
    print(f"saved {MODEL_PATH} (val loss {best[0]:.3f})")


if __name__ == "__main__":
    main()
