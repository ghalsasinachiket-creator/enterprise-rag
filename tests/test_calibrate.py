from scripts.calibrate_threshold import choose_threshold


def test_clean_separation():
    t, kept, rejected = choose_threshold([0.8, 0.9, 0.95], [0.05, 0.1, 0.2])
    assert 0.2 < t <= 0.8 and kept == 1.0 and rejected == 1.0


def test_overlap_still_returns_a_sensible_value():
    t, kept, rejected = choose_threshold([0.3, 0.9, 0.95], [0.1, 0.35, 0.2])
    assert 0.0 <= t <= 0.95 and kept >= 2 / 3 and rejected >= 2 / 3
