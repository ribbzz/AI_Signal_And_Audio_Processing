"""Deep learning approach: log-mel spectrogram windows -> CNN / CRNN, multi-label.

Owner: Majd. Implement `DLModel.predict_frames` and `load()`; run.py and the
evaluation already call them. Use audio.frame_audio so the time grid is shared
with the classical model, sigmoid outputs (BCE loss) in config.CLASSES order,
and save the checkpoint to models/dl.pt.

Install the extra dependencies with:  uv sync --extra dl
"""
from __future__ import annotations

from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "dl.pt"


class DLModel:
    name = "dl"

    def __init__(self, net=None, device: str = "cpu"):
        self.net = net
        self.device = device

    def predict_frames(self, wav_path):
        raise NotImplementedError("DL model not implemented yet (see issue tracker)")


def load() -> DLModel:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found: train the DL model first")
    raise NotImplementedError("load the checkpoint into DLModel here")
