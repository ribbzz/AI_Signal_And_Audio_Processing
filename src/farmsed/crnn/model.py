"""CRNN: convolutions over the log-mel image, then a bidirectional GRU over time.

Unlike the windowed models (one decision per 0.25 s from a 1 s window), the
CRNN labels every 23 ms frame: the convolutions describe each short slice of
sound (pooling only along frequency, so time resolution is kept) and the GRU
reads the slices in order, in both directions, to decide where calls start and
end. Five sigmoid outputs (one per animal); background = 1 - max(animals).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..audio import load_audio
from ..config import ANIMALS, CLASSES, SAMPLE_RATE

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "crnn.pt"
N_FFT, HOP, N_MELS = 1024, 512, 64


class Frontend(nn.Module):
    """Log-mel spectrogram, normalised per mel band with training statistics."""

    def __init__(self):
        super().__init__()
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP,
                                                        n_mels=N_MELS, f_min=40, center=True)
        self.register_buffer("mean", torch.zeros(N_MELS, 1))
        self.register_buffer("std", torch.ones(N_MELS, 1))

    def logmel(self, wave):                        # [B, samples] -> raw log-mel [B, mels, frames]
        return torch.log(self.mel(wave) + 1e-6)

    def forward(self, wave):
        return (self.logmel(wave) - self.mean) / self.std


class CRNN(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.frontend = Frontend()
        layers, ch = [], 1
        for out, pool in ((32, 4), (64, 4), (64, 2)):
            layers += [nn.Conv2d(ch, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d((pool, 1))]
            ch = out
        self.cnn = nn.Sequential(*layers, nn.Dropout(0.2))
        self.gru = nn.GRU(64 * (N_MELS // 32), hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, len(ANIMALS))

    def forward(self, wave):                       # [B, samples] -> logits [B, frames, 5]
        return self.forward_logmel(self.frontend.logmel(wave))

    def forward_logmel(self, logmel):              # raw log-mel [B, mels, frames] -> logits [B, frames, 5]
        x = (logmel - self.frontend.mean) / self.frontend.std
        x = self.cnn(x[:, None])                    # [B, C, F', T]
        x = x.flatten(1, 2).transpose(1, 2)         # [B, T, C*F']
        return self.head(self.gru(x)[0])


class CRNNModel:
    name = "crnn"

    def __init__(self, net: CRNN, device: str):
        self.net, self.device = net.eval().to(device), device

    @torch.inference_mode()
    def predict_frames(self, wav_path):
        y = torch.from_numpy(load_audio(wav_path))[None].to(self.device)
        animals = torch.sigmoid(self.net(y))[0].cpu().numpy()
        probs = np.zeros((len(animals), len(CLASSES)), dtype=np.float32)
        probs[:, :len(ANIMALS)] = animals
        probs[:, CLASSES.index("background")] = 1 - animals.max(axis=1)
        return np.arange(len(animals)) * HOP / SAMPLE_RATE, probs


def load(device: str | None = None) -> CRNNModel:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = CRNN()
    net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return CRNNModel(net, device)
