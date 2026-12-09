"""Exercise the shipped checkpoints and the CLI output naming contract."""
import json
import sys
import numpy as np
import pytest
import soundfile as sf
from farmsed import evaluate
from farmsed.config import CLASSES
from farmsed.interface import load_model
from farmsed.postprocess import PostParams, frames_to_events
from pathlib import Path


@pytest.mark.parametrize("model", ["classic", "dl"])
def test_silence_with_shipped_checkpoint(tmp_path, model):
    if model == "dl":
        pytest.importorskip("torch")
    wav = tmp_path / "quiet.wav"
    sf.write(wav, np.zeros((32000, 2)), 16000)
    times, probs = load_model(model).predict_frames(wav)
    assert probs.shape == (len(times), len(CLASSES))
    assert np.all((0 <= probs) & (probs <= 1))
    params = PostParams.load(Path(__file__).resolve().parents[1] / "params" / f"{model}.json")
    assert frames_to_events(times, probs, params, duration=2) == []


def test_directory_scorer_requires_named_prediction(tmp_path, monkeypatch, capsys):
    ref, pred = tmp_path / "ref", tmp_path / "pred"
    ref.mkdir()
    pred.mkdir()
    events = json.dumps([{"animal": "dog", "event_start": "0", "event_end": "1"}])
    (ref / "example.json").write_text(events)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--ref", str(ref), "--pred", str(pred), "--model", "classic"])
    with pytest.raises(FileNotFoundError):
        evaluate.main()
    (pred / "example_classic.json").write_text(events)
    evaluate.main()
    overall = capsys.readouterr().out.splitlines()[-1].split()
    assert overall == ["overall", "1.00", "1.00", "1.00", "1", "0", "0"]
