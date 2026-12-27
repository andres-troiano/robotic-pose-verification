from pose_verification.evaluation.labels import TOLERANCES, label_candidate


def test_inclusive_absolute_and_relative_bounds() -> None:
    tolerances = {tolerance.name: tolerance for tolerance in TOLERANCES}
    assert label_candidate(2.0, 24.5, tolerances["2mm"]) is True
    assert label_candidate(2.0001, 24.5, tolerances["2mm"]) is False
    assert label_candidate(1.225, 24.5, tolerances["5pct"]) is True
    assert label_candidate(2.45, 24.5, tolerances["10pct"]) is True
    assert label_candidate(2.4501, 24.5, tolerances["10pct"]) is False
    assert label_candidate(3.675, 24.5, tolerances["15pct"]) is True
