import numpy as np

from farmsed.config import CLASSES, HOP_S
from farmsed.postprocess import PostParams, frames_to_events


def probs_for(animal, curve):
    p = np.zeros((len(curve), len(CLASSES)))
    p[:, CLASSES.index(animal)] = curve
    return np.arange(len(curve)) * HOP_S, p


def test_single_event_boundaries():
    times, p = probs_for("dog", [0, 0, 0.9, 0.9, 0.9, 0.9, 0, 0])
    (ev,) = frames_to_events(times, p, PostParams(median_frames=1, min_dur_s=0))
    assert ev.animal == "dog"
    assert np.isclose(ev.start, 2 * HOP_S - HOP_S / 2)
    assert np.isclose(ev.end, 5 * HOP_S + HOP_S / 2)


def test_short_gap_is_filled():
    times, p = probs_for("cow", [0.9, 0.9, 0, 0.9, 0.9])
    events = frames_to_events(times, p, PostParams(median_frames=1, min_gap_s=0.5, min_dur_s=0))
    assert len(events) == 1


def test_short_event_dropped():
    times, p = probs_for("cat", [0, 0.9, 0, 0, 0, 0])
    assert frames_to_events(times, p, PostParams(median_frames=1, min_dur_s=0.3)) == []


def test_hysteresis_keeps_dip_inside_event():
    times, p = probs_for("sheep", [0.9, 0.4, 0.4, 0.9])
    events = frames_to_events(times, p, PostParams(on=0.5, off=0.3, median_frames=1, min_gap_s=0, min_dur_s=0))
    assert len(events) == 1


def test_overlapping_classes_both_reported():
    times = np.arange(6) * HOP_S
    p = np.zeros((6, len(CLASSES)))
    p[:, CLASSES.index("dog")] = 0.9
    p[2:, CLASSES.index("rooster")] = 0.9
    events = frames_to_events(times, p, PostParams(median_frames=1, min_dur_s=0))
    assert {e.animal for e in events} == {"dog", "rooster"}
