import random

from omnivla_training.modality_mix import pick_modality


def test_modes_follow_the_paper_mix():
    rng = random.Random(0)
    near = {pick_modality(rng, True, 10.0)[0] for _ in range(500)}
    far = {pick_modality(rng, True, 25.0)[0] for _ in range(500)}
    no_pose = {pick_modality(rng, False, 0.0)[0] for _ in range(500)}
    assert near == {4, 5, 6, 7, 8}
    assert far == {4, 5, 7, 8}
    assert no_pose == {6, 7}


def test_text_only_in_language_modes():
    rng = random.Random(1)
    for _ in range(200):
        mode, uses_text = pick_modality(rng, True, 5.0)
        assert uses_text == (mode in (7, 8))
