# Farmyard sound event detection

EPITA · Rabeeh Abou Ismail, Amjad Bsat and Majd Hammoud

Given a WAV, either trained detector writes a JSON event list and a spectrogram with one timeline per species. Dog, cat, sheep, cow and rooster can overlap. Background-only frames can produce an empty event list.

## Run the live demo

Install the environment **before the session**. From the repository root, with Python 3.12 and uv:

```sh
uv sync --locked --extra dl
uv run --no-sync pytest -q
uv run --no-sync python run.py "recording.wav" --model classic
uv run --no-sync python run.py "recording.wav" --model dl
uv run --no-sync python run.py "recording.wav" --model hybrid   # best system: average of all three models
```

Open `outputs/recording_classic.json` and `outputs/recording_classic.png`, or the corresponding `_dl` files. Each JSON object contains `animal`, `event_start` and `event_end` in seconds from the beginning of the file. The two commands can run offline once installed. The weights and thresholds live in `models/` and `params/`. For a known reference, append `--ref reference.json` to print event scores and overlay the reference on the plot.

The [Colab backup](docs/backup.ipynb) runs the same commands in Colab if the demo laptop fails. It uses `main` by default, so set it up before the session.

## Presentation day (Group 3: Saturday 12 December, 10:30–11:00, online)

The teacher sends the test audio **15 minutes before our slot**, and the JSON and plot must be ready when the slot starts. The slot lasts **30 minutes**: 10 minutes of presentation, 10 minutes of result evaluation and 10 minutes of questions. The slides are [docs/presentation.pdf](docs/presentation.pdf): 15 slides for the talk, the result evaluation and questions, plus backup slides A–E. [docs/speaker-script.pdf](docs/speaker-script.pdf) has what to say on every slide, who says it, and answers to likely questions. [docs/notes.md](docs/notes.md) has the talk plan, every score and the failure analysis.

| Time | What happens |
| --- | --- |
| **Before 10:00** | All three in a call. On the demo laptop: `git pull` on `main`, `uv sync --locked --extra dl`, tests pass, slides open. The Colab backup is set up as well. |
| **10:15** | The test audio arrives. Run `run.py` on it with `--model classic`, `--model dl` and `--model hybrid` (a few seconds each). |
| **10:15–10:30** | Open both JSON files and plots, and agree how to explain the detections, the misses and where the two models disagree. |
| **10:30–10:40** | Presentation (speakers in `docs/notes.md`). |
| **10:40–10:50** | Result evaluation: walk through the JSON and plot for both models on the test audio. |
| **10:50–11:00** | Questions: each person answers for their own part. Majd should be ready to explain the CNN, and Amjad the data and the classical model. |

## Reproduce training and evaluation

The course seed is supplied separately (course OneDrive: `Support de cours/project/dataset`). Copy it to `data/seed/` with `uv run --no-sync python scripts/download_data.py --seed <path-to-dataset>`. Training replaces both local checkpoints. Tuning replaces the selected model's thresholds.

```sh
# Extra audio (downloads FSD50K clips + ESC-50; UrbanSound8K is UrbanSound8K_mini.zip from the course OneDrive, unzipped)
uv run --no-sync python scripts/fetch_extra.py --seed data/seed --out data/extra --urbansound <UrbanSound8K_mini folder>
uv run --no-sync python scripts/train.py --data data/seed --extra data/extra --n 8000
uv run --no-sync python -m farmsed.soundscapes --data data/seed --out data/validation --n 8 --folds 4 --seed 41
uv run --no-sync python scripts/tune.py --validation data/validation --model classic
uv run --no-sync python scripts/tune.py --validation data/validation --model dl
uv run --no-sync python scripts/train_crnn.py --data data/seed --extra data/extra          # CRNN, about 5 min on a GPU
uv run --no-sync python scripts/tune.py --validation data/validation --model crnn
uv run --no-sync python scripts/tune_hybrid.py --validation data/validation               # hybrid weights + settings
uv run --no-sync python -m farmsed.soundscapes --data data/seed --out data/rehearsal --n 10 --folds 5 --seed 51
uv run --no-sync python -m farmsed.soundscapes --data data/seed --out data/rehearsal7 --n 10 --folds 5 --seed 7   # second half of the 20 test minutes in docs/notes.md
```

To repeat the full evaluation on Windows, run from PowerShell:

```powershell
foreach ($model in 'classic','dl') {
    foreach ($wav in Get-ChildItem data/rehearsal/*.wav) {
        uv run --no-sync python run.py $wav.FullName --model $model
    }
    uv run --no-sync python -m farmsed.evaluate --pred outputs --ref data/rehearsal --model $model
}
```

## Team workflow

Use a feature branch for review into `dev`. Promote reviewed changes to `main` after testing both models. Amjad presents data and classical ML, Majd presents the CNN, and Rabeeh presents event detection and the live run. The energy baseline is available for debugging the output pipeline.
