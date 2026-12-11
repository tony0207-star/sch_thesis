import numpy as np

from surge_crash_detection.research.deep_learning_extension import (
    _extract_sequence, _extract_indexed_sequence, _indexed_bars)


def _bar(minute, close=10.0):
    return {"t": 1_700_000_000_000 + minute * 60_000,
            "o": close, "h": close + 1, "l": close - 1,
            "c": close, "v": 100}


def test_sequence_uses_only_finished_bars_and_masks_gaps():
    bars = [_bar(0), _bar(2), _bar(3, close=1000)]
    # Prediction after minute 2 closed: minute 3 is future and must be ignored.
    values, mask = _extract_sequence(bars, 1_700_000_000_000 + 3 * 60_000, 3)
    assert mask.tolist() == [1, 0, 1]
    assert values[1].tolist() == [0.0] * values.shape[1]
    assert np.isclose(values[2, 3], 0)
    assert np.isclose(values[0, 3], 0)


def test_sequence_rejects_duplicate_source_timestamps():
    try:
        _extract_sequence([_bar(0), _bar(0)], 1_700_000_000_000 + 60_000, 1)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate raw timestamps were accepted")


def test_indexed_extraction_agrees_with_reference_on_observed_bars():
    bars=[_bar(0),_bar(1,11),_bar(3,12)]
    when=1_700_000_000_000+4*60_000
    a,am=_extract_sequence(bars,when,4)
    b,bm=_extract_indexed_sequence(_indexed_bars(bars),when,4)
    np.testing.assert_array_equal(am,bm)
    np.testing.assert_allclose(a[:,:7],b[:,:7])
    # Indexed path uses each historical minute's own running high, not a later high.
    assert b[0,7] < a[0,7]
