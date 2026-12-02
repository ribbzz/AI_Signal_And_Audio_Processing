from farmsed.evaluate import match, scores
from farmsed.postprocess import Event


def test_within_tolerance_matches():
    c = match([Event(1.3, 2.4, "dog")], [Event(1.0, 2.0, "dog")])
    assert c["dog"] == {"tp": 1, "fp": 0, "fn": 0}


def test_outside_tolerance_is_fp_and_fn():
    c = match([Event(1.6, 2.0, "dog")], [Event(1.0, 2.0, "dog")])
    assert c["dog"] == {"tp": 0, "fp": 1, "fn": 1}


def test_wrong_label_does_not_match():
    c = match([Event(1.0, 2.0, "cat")], [Event(1.0, 2.0, "dog")])
    assert c["cat"]["fp"] == 1 and c["dog"]["fn"] == 1


def test_one_reference_matched_once():
    c = match([Event(1.0, 2.0, "cow"), Event(1.1, 2.1, "cow")], [Event(1.0, 2.0, "cow")])
    assert c["cow"] == {"tp": 1, "fp": 1, "fn": 0}
    assert scores(c)["overall"]["precision"] == 0.5
