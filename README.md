<img src="assets/icon.svg" width="64" height="64" alt="">

# AI in Signal and Audio Processing: Farmyard Sound Event Detection

EPITA course project (50% of the final grade).

**Team:** Rabeeh Abou Ismail · Amjad Bsat · Majd Hammoud

> **Presentation: Saturday 12 December 2026, Group 3 slot 10:30–11:00, online (moved from 5 December).** The test audio arrives at **10:15**, and the JSON and plot must be ready by 10:30.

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

**Presentation day:** the teacher sends each group an unseen recording of about 1 minute **15 minutes before its slot**. The JSON and the plot must be ready when the slot starts. Each group then has **30 minutes**: 10 minutes of presentation, 10 minutes of result evaluation and 10 minutes of questions. The pipeline must be ready to run with a single command beforehand.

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

- **Data sourcing:** the seed set already contains every ESC-50 clip for our five animals (40 each). Extra animal clips must therefore come from Freesound or other open datasets such as FSD50K or AudioSet. The rest of ESC-50 (about 1,800 clips from 45 other classes) is a quick source of background sound. Record the source and license of every clip.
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

## Schedule (final sprint to Sat 12 Dec)

The priority is a pipeline that **works end to end with both models**, then improving it. Optional extras (CRNN, pretrained embeddings, recording our own audio) happen only once the basics run.

| Day | Rabeeh | Amjad | Majd |
| --- | --- | --- | --- |
| **Done (2–3 Dec)** | Repo skeleton, shared interface, soundscape generator, `evaluate.py`, `postprocess.py`, `visualize.py`, `run.py`. | | |
| **Wed 9 Dec** | Tuning script for the post-processing and the Colab backup notebook (neither needs the real models). | Set up (README guide), start the classical model on the seed data. | Set up (README guide), start the CNN on the seed data. |
| **Thu 10 Dec** | Review and merge model pull requests. Run the first scores on the soundscapes. | **Classical model in a pull request by the evening** (seed data is fine). Extra data only if time allows. | **CNN in a pull request by the evening** (seed data is fine). |
| **Fri 11 Dec** | Freeze both models **by 14:00**. Tune post-processing per model, then two timed dry runs (fresh clone, unseen soundscape, 15-minute limit). Collect failure plots. | Retrain with extra data if ready (before 14:00). Data and classical slides. | Retrain with augmentation (before 14:00). Deep learning and failure-analysis slides. |
| **Sat 12 Dec** | 10:15: run both models on the test audio. 10:30: present (Group 3 slot). | Present. | Present. |

**Check-ins:** a 10-minute call every evening (Wed, Thu, Fri) to share scores on the soundscapes and agree the next day's work.

## How we work

The course gives no rules on how the group should organize itself. The brief only says groups of 3, a 10-minute presentation and a live run. These are our own rules:

- **Branches:**
  - `main`: **stable only**. It receives merges from `dev` only, once tests pass and the pipeline runs end to end. The presentation runs from `main`.
  - `dev`: the integration branch and the repo's default branch. All feature work is merged here.
  - Feature branches: one per task, created from `dev` and named `<name>/<topic>` (`amjad/data`, `amjad/classic`, `majd/cnn`, `rabeeh/tuning`...). Open the pull request **into `dev`**, never into `main`.
  - Both `main` and `dev` are protected: nobody pushes to them directly, and everything goes through a pull request.
- **Reviews:** another team member skims and approves each pull request within a few hours. Don't block on reviews in the last 48 hours.
- **Before opening a pull request:** `uv run pytest -q` passes, and `run.py` works on at least one soundscape with your model.
- **The shared interface is fixed:** `predict_frames` and the class order don't change without telling the others.
- **Data stays out of git:** share data in a team drive plus `scripts/download_data.py`. Trained models are small, so commit them to `models/` (each file under 100 MB) so a fresh clone can run the demo.
- **Environment:** a single `pyproject.toml` managed with `uv`. Add dependencies through it, never with a stray `pip install`.
- **Demo machine:** Rabeeh's laptop (RTX 2070). A backup is a Colab notebook that clones the repo and runs `run.py`.
- **Notes for the slides:** everyone writes down every decision and failure they notice in `docs/notes.md` as they go. That file becomes the "why we chose it" and "where it fails" parts of the presentation.

## What Amjad and Majd need to do

The shared code is ready: framing, event merging, scoring, plots, test recordings and `run.py` all work. Your job is to make your model implement **one function**, `predict_frames`. Everything else then works with your model automatically.

### 1. Set up (about 10 minutes)

```bash
git clone https://github.com/ribbzz/AI_Signal_And_Audio_Processing.git
cd AI_Signal_And_Audio_Processing
git checkout dev
uv sync                    # Majd: uv sync --extra dl   (installs PyTorch)
uv run pytest -q           # should print "9 passed"
```

**Data:** Rabeeh shares the course `dataset/` folder in the group chat. Then:

```bash
uv run python scripts/download_data.py --seed "/path/to/dataset"     # -> data/seed/
uv run python -m farmsed.soundscapes --data data/seed --out data/soundscapes --n 20 --folds 5
```

**Fold 5 is reserved for testing** (the soundscapes are built from it). Train on folds 1–4 only, or the scores will lie.

### 2. Create your branch from `dev`

```bash
git checkout dev && git pull
git checkout -b amjad/classic        # or amjad/data, majd/cnn ...
```

### 3. Implement your model

The contract is the same for both models:

- **Input:** a path to a `.wav` file of any length.
- **Output:** `(times, probs)`. `times` comes straight from `frame_audio`. `probs` has shape `[len(times), 6]`, holds values between 0 and 1, and its columns are in `config.CLASSES` order: dog, cat, sheep, cow, rooster, background.
- **Multi-label:** a sigmoid or one-vs-rest probability per class. Rows don't need to sum to 1, and two animals can both be high.

**Labeling training windows:** cut each training clip with `frame_audio`. A window gets the clip's animal label only if it overlaps the sound itself. ESC-50 clips have silent padding, so windows that fall in that padding are `background`. Use `farmsed.soundscapes.active_intervals(y, sr)` to find where the sound actually is. Clips from `others/` are `background`.

**Amjad**, in `src/farmsed/classic/model.py`:

```python
def predict_frames(self, wav_path):
    frames, times = frame_audio(load_audio(wav_path))
    X = np.stack([window_features(f) for f in frames])
    probs = self.estimator.predict_proba(X)        # e.g. a fitted OneVsRestClassifier pipeline
    return times, probs                            # columns in CLASSES order
```

- Put the training code in `src/farmsed/classic/train.py`.
- Save the fitted pipeline (scaler plus classifier) with `joblib.dump(..., "models/classic.joblib")`.
- `load()` is already written.

**Majd**, in `src/farmsed/dl/model.py`:

```python
def predict_frames(self, wav_path):
    frames, times = frame_audio(load_audio(wav_path))
    mel = librosa.feature.melspectrogram(y=frames, sr=SAMPLE_RATE, n_fft=N_FFT,
                                         hop_length=HOP_LENGTH, n_mels=N_MELS)   # [N, n_mels, T]
    x = torch.from_numpy(librosa.power_to_db(mel)).float().unsqueeze(1).to(self.device)
    with torch.no_grad():
        probs = torch.sigmoid(self.net(x)).cpu().numpy()                       # [N, 6]
    return times, probs
```

- Put the training code in `src/farmsed/dl/train.py`.
- Save the weights to `models/dl.pt`, and complete `load()` so it builds the network and loads them.
- Load to CPU when there's no GPU, so the model also runs on Colab and other laptops.

### 4. Test your model

```bash
uv run python run.py data/soundscapes/soundscape_000.wav --model classic --ref data/soundscapes/soundscape_000.json
```

This prints per-animal precision, recall and F1, and saves `outputs/soundscape_000_classic.png`, where your detections sit above the true events. To score all 20 soundscapes at once, run `run.py` on each file and then `python -m farmsed.evaluate --pred outputs/ --ref data/soundscapes/`.

### 5. Hand in

- Commit the code **and** the model file (`models/classic.joblib` or `models/dl.pt`, under 100 MB). Never commit the data.
- Add your decisions and the failures you saw to `docs/notes.md`. That's your slide material.
- Push your branch and open a pull request **into `dev`**. Mention the issue it closes, for example `Closes #6`.
- Leave the event-merging settings alone. Rabeeh tunes them for both models in #3.

### Deadlines

| When | Amjad | Majd |
| --- | --- | --- |
| **Thu 10 Dec, evening** | Classical model in a pull request (#6), even if it's trained only on the seed data | CNN in a pull request (#7), even if it's trained only on the seed data |
| **Fri 11 Dec, 14:00** | Final model, retrained on the extended data if it's ready (#5) | Final model, retrained with augmentation (#8) |
| **Fri 11 Dec, evening** | Slides for your parts (#10) | Slides for your parts (#10) |

**If the extra data isn't ready by Thursday evening, both models train on the seed data only.** A working model on less data beats a better model that isn't finished.

## Presentation day (Group 3: 10:30–11:00, online)

| Time | What happens |
| --- | --- |
| **Before 10:00** | All three online and in a call together. Fresh `git pull` of `main` on the demo laptop, `uv run pytest -q` passes, slides open. Backup: the Colab notebook is ready, and so is a second laptop with the repo. |
| **10:15** | The teacher sends the test audio. Rabeeh runs `uv run python run.py <audio>.wav --model classic`, then `--model dl` (each takes seconds). |
| **10:15–10:30** | Open both plots and check them quickly, so we're ready to explain them. Keep the JSON and the plots ready to share on screen. |
| **10:30** | Join the teacher's virtual meeting (Group 3 slot). |
| **10:30–10:40** | Presentation (table below). |
| **10:40–10:50** | Result evaluation: show the JSON and the plot for both models on the test audio, and explain the detections, the misses and why. |
| **10:50–11:00** | Questions: each person answers for their own part. |

### Presentation (10 min)

| Part | Speaker |
| --- | --- |
| Data sourcing and preprocessing | Amjad |
| Classical approach | Amjad |
| Deep learning approach | Majd |
| Event detection and post-processing logic | Rabeeh |
| Where the system fails and why | Majd and Rabeeh |
| Live result on the unseen recording | Rabeeh |

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync                      # core dependencies (add --extra dl for PyTorch)
uv run pytest -q             # unit tests

# 1. Data (not in git): copy the course seed dataset into data/seed/
uv run python scripts/download_data.py --seed "/path/to/Support de cours/project/dataset"

# 2. Synthetic 1-minute test recordings with ground truth, from held-out fold 5
uv run python -m farmsed.soundscapes --data data/seed --out data/soundscapes --n 20 --folds 5

# 3. Run the pipeline on one file (baseline = placeholder until the real models exist)
uv run python run.py data/soundscapes/soundscape_000.wav --model baseline \
    --ref data/soundscapes/soundscape_000.json

# 4. Score a folder of predictions against the ground truth
uv run python -m farmsed.evaluate --pred outputs/ --ref data/soundscapes/
```

On presentation day: `uv run python run.py <recording>.wav --model classic` and again with `--model dl`. Each writes `outputs/<name>_<model>.json` and `.png`.

## Repository layout

```
src/farmsed/
  config.py       # shared constants: class order, sample rate, window/hop
  audio.py        # load_audio + frame_audio (the shared time grid)
  interface.py    # predict_frames contract, load_model, energy baseline
  classic/model.py# classical features + classifier          (Amjad)
  dl/model.py     # log-mel CNN / CRNN                       (Majd)
  postprocess.py  # frame probabilities -> events             (Rabeeh)
  evaluate.py     # event-based P/R/F1 with ±0.5 s tolerance  (Rabeeh)
  visualize.py    # spectrogram + per-animal event rows       (Rabeeh)
  soundscapes.py  # synthetic test recordings + ground truth  (Rabeeh)
run.py            # wav -> events JSON + plot
scripts/          # data download / preparation
params/           # tuned post-processing settings per model
models/           # trained checkpoints, committed (each < 100 MB)
docs/notes.md     # decisions and failure log for the slides
data/             # not committed: seed/, raw/, soundscapes/
tests/            # pytest unit tests
```
