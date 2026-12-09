from farmsed.soundscapes import combine_overlaps
from farmsed.postprocess import Event


def test_overlapping_same_species_is_one_continuous_reference():
    events = [Event(2, 4, "cow"), Event(1, 3, "cow"), Event(2, 5, "dog"), Event(4.5, 5, "cow")]
    assert combine_overlaps(events) == [Event(1, 4, "cow"), Event(2, 5, "dog"), Event(4.5, 5, "cow")]
