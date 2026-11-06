<img src="assets/icon.svg" width="64" height="64" alt="">

# AI in Signal and Audio Processing: Farmyard Sound Event Detection

EPITA course project (50% of the final grade).

**Team:** Rabeeh Abou Ismail · Amjad Bsat · Majd Hammoud

## The task

A farmer leaves a microphone near the animals overnight. Given the `.wav` recording, our system must detect every **sound event** (start time, end time, label) for five animal classes: **dog, cat, sheep, cow, rooster**. It must also handle a sixth **background** class: silence, ambient noise and any other sound.

- Several animals can vocalize **at the same time**, so the model is **multi-label**: one sigmoid per class, never one softmax label per frame.
- A detection counts as correct if its start and end are within **±500 ms** of the true event.
- We must deliver **two solutions**: a classical ML pipeline (hand-crafted features plus a classifier) and a deep learning pipeline (CNN, CRNN, etc.).

For each input file, the pipeline produces:

1. **A JSON report**:
   ```json
   [
     {"event_start": "2.4", "event_end": "3.1", "animal": "sheep"},
     {"event_start": "2.8", "event_end": "5.5", "animal": "dog"}
   ]
   ```
2. **A visualization**: the waveform or spectrogram of the full file, with each detected event drawn as a segment and one color or row per animal.

**Presentation day:** we receive an unseen recording of about 1 minute and have **15 minutes** to produce the JSON and the plot, then **10 minutes** to present. The pipeline must be ready to run with a single command before the session starts.

## Seed data

`dataset/` is a curated subset of [ESC-50](https://github.com/karolpiczak/ESC-50). It has 40 clips per animal and 80 clips in `others/`, each clip 5 s long at 44.1 kHz in mono. That is too small on its own, and every clip is a single isolated sound, which is very different from a continuous recording with overlapping animals.

**Leakage warning:** ESC-50 file names look like `{fold}-{source_id}-{take}-{class}.wav`. Clips that share a `source_id` (for example `1-47819-A` and `1-47819-B`) are cut from the same original recording. Split train and validation **by fold or source ID, never at random**.

## Division of work

Each person owns one workstream from start to finish, including its part of the presentation. Everyone reviews each other's pull requests.

### Rabeeh Abou Ismail: evaluation, event detection and the end-to-end pipeline

- **Evaluation set:** generate synthetic "farmyard" soundscapes about 1 minute long. Mix animal clips at random times over background and ambient noise, with deliberate overlaps and varied signal-to-noise ratios, and write a ground-truth annotation file for each.
- **Evaluation harness:** event-based precision, recall and F1 with the ±500 ms tolerance, both per class and overall. Both approaches are scored with this same script.
- **Post-processing,** turning frame probabilities into events:
  - per-class thresholds, possibly hysteresis (a higher threshold to start an event than to keep it going)
  - median smoothing
  - gap filling (merging events separated by a short gap)
  - minimum event duration
  - tuning all of these on the synthetic set
- **Pipeline command:** `run.py input.wav --model {classic,dl}` writes `events.json` and `events.png`.
- **Integration:** maintain the repo and its structure, and assemble the final slides.
- **Presents:** the event detection and post-processing logic and why we chose it, plus the live demo.

### Amjad Bsat: data and the classical ML approach

- **Data sourcing:** extend the seed set with the full ESC-50 (other folds and classes for background), Freesound, other open datasets and our own recordings. Record the source and license of every clip.
- **Cleaning:** resample everything to a common rate, convert to mono, normalize loudness, and trim or segment clips so that labels match the audio actually containing the sound.
- **Background class:** silence, wind, rain, insects, machinery, human voices and other farm noises. This is what lets the system "say nothing".
- **Splits and data card:** leakage-free train and validation splits, plus a short data card listing counts per class and the decisions made.
- **Classical model:** windowed features such as MFCCs with deltas, spectral centroid, bandwidth, rolloff and flatness, zero-crossing rate, chroma and RMS, each summarized by mean and standard deviation per window. Then a multi-label classifier, for example one-vs-rest SVM, random forest or gradient boosting, with standardized features and calibrated probabilities.
- **Presents:** data sourcing, preprocessing and the classical approach.

### Majd Hammoud: the deep learning approach

- **Input features:** log-mel spectrograms using the shared frame and hop configuration below.
- **Model:** start with a CNN and then try a CRNN (CNN plus GRU) for better timing. Optionally compare with pretrained audio embeddings (PANNs, YAMNet, BEATs) plus a small trained head.
- **Training:** multi-label loss (binary cross-entropy), SpecAugment, time shift, gain changes, added noise and **mixup between classes**, so the model sees overlapping animals during training.
- **Evaluation:** report frame-level and event-level results on the shared synthetic evaluation set. Export the trained model as a checkpoint plus inference code that follows the shared interface.
- **Presents:** the deep learning approach and a failure analysis comparing the two models.

### Shared interface (agree on this first)

Every model exposes the same function, so post-processing, evaluation and the pipeline command work with either one:

```python
def predict_frames(wav_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_times_s [N], probs [N, 6]) for classes
    [dog, cat, sheep, cow, rooster, background]."""
```

Suggested defaults:

| Setting | Value |
| --- | --- |
| Sample rate | 22.05 kHz |
| Analysis window | 1.0 s |
| Hop | 0.25 s |
| Frame timestamps | center of each window |

A 0.25 s hop keeps the timing error well below the 500 ms tolerance.

## Plan

| Phase | Goal | Owners |
| --- | --- | --- |
| 1. Setup | Repo, environment, shared interface, baseline features, first synthetic soundscapes | All |
| 2. Data | Extended and cleaned dataset, background class, leakage-free splits | Amjad (data); Rabeeh (soundscapes) |
| 3. Models | First classical and deep learning models scored by the evaluation harness | Amjad; Majd |
| 4. Post-processing | Tuned thresholds, smoothing, gap filling and minimum duration; JSON and plot output | Rabeeh |
| 5. Hardening | Error analysis, retraining, failure cases, timed dry runs on unseen recordings | All |
| 6. Presentation | Slides (about 10 min) and a rehearsed demo | All |

Before the final session, run at least two **timed dry runs**: a fresh clone, an unseen 1-minute file and a 15-minute limit, producing both outputs with each model.

## Presentation (10 min)

| Part | Speaker |
| --- | --- |
| Data sourcing and preprocessing | Amjad |
| Classical approach | Amjad |
| Deep learning approach | Majd |
| Event detection and post-processing logic | Rabeeh |
| Where the system fails and why | Majd and Rabeeh |
| Live result on the unseen recording | Rabeeh |

## Repository layout

```
data/            # not committed: raw/, processed/, soundscapes/ (+ data card)
src/
  features.py    # shared framing + feature extraction
  classic/       # classical ML training + predict_frames
  dl/            # deep learning training + predict_frames
  postprocess.py # frame probabilities -> events
  evaluate.py    # event-based metrics, ±500 ms tolerance
  visualize.py   # waveform/spectrogram + event segments
  soundscapes.py # synthetic evaluation mixtures
run.py           # wav -> events.json + events.png
models/          # trained checkpoints (or download script)
```
