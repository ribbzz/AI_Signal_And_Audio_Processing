"""Fit both detectors on ESC folds 1-3 (plus optional --extra folders). Run from the repository root."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from farmsed.audio import frame_audio, load_audio
from farmsed.config import CLASSES, SAMPLE_RATE
from farmsed.features import descriptors, image
from farmsed.classic.model import MODEL_PATH as CLASSIC_PATH
from farmsed.dl.model import MODEL_PATH as DL_PATH, Network
from farmsed.soundscapes import list_clips


def active_windows(path, cap=None):
    """Windows with energy near their center; at most `cap` loudest ones per clip."""
    frames, _ = frame_audio(load_audio(path))
    energy = np.mean(frames[:, SAMPLE_RATE//3:2*SAMPLE_RATE//3] ** 2, axis=1)
    keep = np.flatnonzero(energy > max(1e-10, energy.max() * 0.06))
    if cap is not None and len(keep) > cap:
        keep = keep[np.argsort(energy[keep])[-cap:]]
    return list(frames[keep])


def examples(root, rng, n, extra=()):
    seed_clips = list_clips(root, {"1", "2", "3"})
    extra_clips = [list_clips(e, None) for e in extra]
    pools = []
    for label, paths in seed_clips.items():
        windows = []
        for path in paths:
            windows.extend(active_windows(path))
        for clips in extra_clips:
            for path in clips.get(label, []):
                windows.extend(active_windows(path, cap=10))
        if not windows:
            raise ValueError(f"No training windows for {label}")
        pools.append(windows)

    def sample(index, level):
        frame = pools[index][rng.integers(len(pools[index]))]
        return frame * (level / max(np.sqrt(np.mean(frame ** 2)), 1e-5))

    features, targets = [], []
    for i in range(n):
        mix = sample(5, rng.uniform(.002, .025))
        target = np.zeros(len(CLASSES), dtype=np.float32)
        count = rng.choice([0, 1, 2], p=[.22, .52, .26])
        if count == 0 and i % 4 == 0:
            mix *= 0
        for index in rng.choice(5, count, replace=False):
            mix += sample(index, rng.uniform(.02, .10))
            target[index] = 1
        target[-1] = count == 0
        features.append(image(mix[None])[0])
        targets.append(target)
    return np.stack(features), np.stack(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--extra", type=Path, action="append", default=[],
                        help="extra folder(s) with dog/ cat/ sheep/ cow/ rooster/ others/, all used for training")
    parser.add_argument("--n", type=int, default=3600, help="number of mixed training windows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    x, y = examples(args.data, rng, args.n, args.extra)
    print("training windows:", x.shape, "positives per class:", y.sum(0).astype(int), flush=True)
    feat = descriptors(x)
    mean, scale = feat.mean(0), feat.std(0).clip(.01)
    centers = (feat - mean) / scale
    k = np.exp(-cdist(centers, centers, "sqeuclidean") / centers.shape[1])
    k.flat[::len(k)+1] += .15
    weights = solve(k, y, assume_a="pos")
    np.savez_compressed(CLASSIC_PATH, mean=mean, scale=scale, centers=centers, weights=weights)
    net = Network()
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    inputs, labels = torch.from_numpy(x), torch.from_numpy(y)
    for epoch in range(20):
        for batch in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(inputs[batch]), labels[batch])
            loss.backward()
            opt.step()
        print(f"epoch {epoch+1}/20", flush=True)
    torch.save(net.state_dict(), DL_PATH)


if __name__ == "__main__":
    main()
