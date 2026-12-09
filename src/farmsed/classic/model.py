"""RBF kernel ridge regression on handcrafted timbre statistics."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from ..features import descriptors, predict_file

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "classic.npz"


class ClassicModel:
    name = "classic"

    def __init__(self, mean, scale, centers, weights):
        self.mean, self.scale = mean, scale
        self.centers, self.weights = centers, weights

    def predict(self, images):
        x = (descriptors(images) - self.mean) / self.scale
        kernel = np.exp(-cdist(x, self.centers, "sqeuclidean") / x.shape[1])
        return np.clip(kernel @ self.weights, 0, 1)

    def predict_frames(self, wav_path):
        return predict_file(wav_path, self.predict)


def load():
    with np.load(MODEL_PATH) as state:
        return ClassicModel(**dict(state))
