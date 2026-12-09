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
```

Open `outputs/recording_classic.json` and `outputs/recording_classic.png`, or the corresponding `_dl` files. Each JSON object contains `animal`, `event_start` and `event_end` in seconds from the beginning of the file. The two commands can run offline once installed. The weights and thresholds live in `models/` and `params/`. For a known reference, append `--ref reference.json` to print event scores and overlay the reference on the plot.

**Presentation:** Group 3, Saturday 12 December 2026. The team schedule has audio delivery at 10:15 and presentation at 10:30. Open [the local slide deck](docs/presentation.html) in a browser. Use Page Down to advance. [Evaluation and speaker notes](docs/notes.md) include the timing criterion and a worked failure example.

The [Colab backup](docs/backup.ipynb) is prepared for use after the reviewed checkpoints are available on the selected remote revision. The local demo uses the working-tree checkpoints immediately.

## Reproduce training and evaluation

The course seed is supplied separately. In this workspace its location is `../project/dataset`. Training replaces both local checkpoints. Tuning replaces the selected model's thresholds.

```sh
uv run --no-sync python scripts/train.py --data ../project/dataset
uv run --no-sync python -m farmsed.soundscapes --data ../project/dataset --out data/validation --n 8 --folds 4 --seed 41
uv run --no-sync python scripts/tune.py --validation data/validation --model classic
uv run --no-sync python scripts/tune.py --validation data/validation --model dl
uv run --no-sync python -m farmsed.soundscapes --data ../project/dataset --out data/rehearsal --n 10 --folds 5 --seed 51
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
