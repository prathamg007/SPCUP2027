"""Tests of the chrominance branch: region weighting, heart rate per window and gap filling."""

import numpy as np

from chromapulse.chrominance import fill_gaps, run_chrominance
from chromapulse.config import load_config
from helpers import REGIONS, region_traces


def test_clean_traces():
    """Clean traces of 30 s give 21 valid windows at the true heart rate."""
    result = run_chrominance(region_traces(78.0), load_config())
    hr = np.array([w.hr_bpm for w in result.windows if w.valid])
    assert len(hr) == 21
    assert np.max(np.abs(hr - 78.0)) < 1.5
    assert result.bvp.valid.mean() > 0.95


def test_masked_rois_get_zero_weight():
    """Regions covered by a mask receive zero weight and do not disturb the heart rate."""
    masked = ("right_lower_cheek", "left_lower_cheek", "right_malar", "left_malar")
    result = run_chrominance(region_traces(66.0, masked=masked), load_config())
    for window in result.windows:
        assert window.valid
        assert abs(window.hr_bpm - 66.0) < 1.5
        for r, name in enumerate(REGIONS):
            if name in masked:
                assert window.weights[r] == 0.0


def test_tiny_noisy_roi_cannot_dominate():
    """A noisy region of six pixels receives less than 5 % of the weight."""
    result = run_chrominance(region_traces(100.0, tiny=("glabella",)), load_config())
    glabella = REGIONS.index("glabella")
    for window in result.windows:
        assert window.weights[glabella] < 0.05
        assert abs(window.hr_bpm - 100.0) < 1.5


def test_gaps():
    """A gap of 0.2 s is interpolated; a gap of 0.8 s stays invalid."""
    x = np.arange(20.0)[:, None].repeat(3, 1)
    valid = np.ones(20, bool)
    valid[5:7] = False
    valid[10:18] = False
    y, filled = fill_gaps(x, valid, 10.0, 0.5)
    assert filled[5:7].all() and np.allclose(y[5:7, 0], [5, 6])
    assert not filled[10:18].any()
