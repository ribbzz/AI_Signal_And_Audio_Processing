"""Shared constants. Changing anything here affects every model: tell the team first."""

# Output order of every model's probability columns. Do not reorder.
CLASSES = ["dog", "cat", "sheep", "cow", "rooster", "background"]
ANIMALS = CLASSES[:5]
BACKGROUND = "background"

SAMPLE_RATE = 22_050   # Hz, all audio is resampled to this, mono
WINDOW_S = 1.0         # analysis window length (seconds)
HOP_S = 0.25           # step between windows (seconds) -> 4 predictions per second

# Log-mel settings shared by feature extractors
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64

# Scoring tolerance from the project brief (seconds, on both onset and offset)
TOLERANCE_S = 0.5
