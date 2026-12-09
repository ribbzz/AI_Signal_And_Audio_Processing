"""Log-mel images and handcrafted timbre summaries, shared by training and inference."""
import librosa
import numpy as np
from scipy.fft import dct
from .config import SAMPLE_RATE

WINDOW = np.hanning(512).astype("float32")
MEL = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=512, n_mels=40, fmin=40)


def image(frames):
    slices = np.lib.stride_tricks.sliding_window_view(frames, 512, axis=-1)[:, ::256]
    power = np.abs(np.fft.rfft(slices * WINDOW)) ** 2
    mel = power.astype("float32") @ MEL.T
    return np.log(np.maximum(mel, 1e-9)).transpose(0, 2, 1)


def descriptors(images):
    cepstra = dct(images, axis=1, norm="ortho")[:, :16]
    return np.concatenate([images.mean(2), images.std(2), cepstra.std(2),
                           np.abs(np.diff(cepstra, axis=2)).mean(2),
                           np.percentile(images, 85, axis=2)], axis=1)


def predict_file(path, predictor):
    from .audio import frame_audio, load_audio
    frames, times = frame_audio(load_audio(path))
    probs = np.concatenate([predictor(image(frames[i:i+32])) for i in range(0, len(times), 32)])
    return times, probs
