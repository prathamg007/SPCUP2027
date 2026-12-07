"""Tests of the data containers: construction checks, sampling rate, slicing and shapes."""

import numpy as np
import pytest

from chromapulse.types import Signal, TraceSet, nominal_fs


def test_signal_invariants():
    """A signal reports its sampling rate and rejects malformed time stamps or lengths."""
    t = np.arange(10) / 10
    signal = Signal(t, np.zeros(10))
    assert signal.fs == pytest.approx(10.0)
    assert signal.valid.all()
    with pytest.raises(ValueError, match="strictly increasing"):
        Signal(np.array([0, 0.1, 0.1]), np.zeros(3))
    with pytest.raises(ValueError, match="samples"):
        Signal(t, np.zeros(9))
    with pytest.raises(ValueError, match="non-finite"):
        Signal(np.array([0, np.nan]), np.zeros(2))


def test_nominal_fs_robust_to_drop():
    """The nominal sampling rate is not changed by a few dropped frames."""
    t = np.arange(100) / 30.0
    t = np.delete(t, [10, 50])
    assert nominal_fs(t) == pytest.approx(30.0)


def test_slice_time():
    """A time slice keeps the samples of the half-open interval [t0, t1)."""
    t = np.arange(100) / 10
    sliced = Signal(t, t).slice_time(2.0, 3.0)
    assert len(sliced) == 10 and sliced.t[0] == pytest.approx(2.0)


def test_traceset_shapes():
    """One region of a trace set is returned as an (N, 3) signal."""
    n, names = 5, ("a", "b")
    traces = TraceSet(np.arange(n) / 10, np.ones((n, 2, 3)), np.ones((n, 2)) * 100,
                      np.ones((n, 2)), np.ones(n) * 80, names)
    region = traces.roi("b")
    assert region.x.shape == (n, 3)
    assert traces.valid.all()
