"""Small convolutional network with independent class logits."""
from pathlib import Path
import torch
from torch import nn
from ..config import CLASSES
from ..features import predict_file

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "dl.pt"


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for width in (12, 24, 32):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width),
                           nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(32 * 5, len(CLASSES))

    def forward(self, x):
        encoded = self.encoder((x[:, None] + 10) / 5)
        return self.head(encoded.amax(dim=3).flatten(1))


class DLModel:
    name = "dl"

    def __init__(self, network):
        self.network = network.eval()

    @torch.inference_mode()
    def predict(self, images):
        return self.network(torch.from_numpy(images)).sigmoid().numpy()

    def predict_frames(self, wav_path):
        return predict_file(wav_path, self.predict)


def load():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    net = Network()
    net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return DLModel(net)
