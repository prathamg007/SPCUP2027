"""Confidence gate applied to the tracked heart rate (HR): low-confidence windows are either
left without a value or filled with the last confident value. The gate is off by default
(``abstain.mode = off``).

For every window the gate scores the tracked HR with two quantities that are available at
run time, each of which is informative about the error of the window:

    score = conf x exp(-|HR_tracked - HR_network| / disagree_scale_bpm)

- ``conf`` is the confidence of the tracker, exp(-sd / 5 bpm) with sd the posterior
  standard deviation (``hr_tracker.py``);
- HR_network is the spectral peak of the network branch alone in the same window, before
  fusion and tracking. A tracked HR far from this value indicates that the tracker is
  following its prior or a peak of the chrominance branch that the network does not
  support. When the network branch gives no estimate for a window, the disagreement is
  taken as ``missing_disagree_bpm``. When the network branch is not used at all, every
  window receives this same term and the score is the tracker confidence times a constant.

On validation data the product of the two terms ranks the window error at least as well as
either term alone.

A window with score < ``min_score`` is flagged ``abstained``. Its output depends on the
mode:
- ``abstain``: no value (NaN). Coverage decreases; the error over the remaining windows
  decreases.
- ``hold``: the last confident value of the same recording, for at most ``max_hold_s``
  seconds (0 = no limit). Before the first confident window, and after the hold time has
  expired, the tracked value is passed through, so that every window has a value.

The gate is causal: it uses only the current and earlier windows, so the offline and the
streaming pipelines give the same result.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .config import AbstainConfig, Config
from .types import HREstimate

# accepted values of abstain.mode
MODES = ("off", "abstain", "hold")


def window_score(bpm: float, conf: float, hr_b: float, ac: AbstainConfig) -> float:
    """Score of one window: conf x exp(-d / ``disagree_scale_bpm``).

    Args:
        bpm: tracked HR in bpm.
        conf: tracker confidence in [0, 1].
        hr_b: HR of the network branch alone in this window (bpm); NaN when it gave none.
        ac: gate options.

    Returns:
        The score in [0, 1], with d = |bpm - hr_b|, or ``missing_disagree_bpm`` when
        ``hr_b`` is not finite. NaN when ``bpm`` or ``conf`` is not finite.
    """
    if not (np.isfinite(bpm) and np.isfinite(conf)):
        return float("nan")
    d = abs(bpm - hr_b) if np.isfinite(hr_b) else ac.missing_disagree_bpm
    return float(conf * np.exp(-d / ac.disagree_scale_bpm))


class ConfidenceGate:
    """Stateful confidence gate; one instance per recording or live stream.

    The state is the last confident HR value and its time, used by the ``hold`` mode.
    Raises ``ValueError`` for an unknown mode or a non-positive ``disagree_scale_bpm``.
    """

    def __init__(self, ac: AbstainConfig):
        if ac.mode not in MODES:
            raise ValueError(f"abstain.mode must be one of {MODES}, got {ac.mode!r}")
        if ac.disagree_scale_bpm <= 0:
            raise ValueError("abstain.disagree_scale_bpm must be > 0")
        self.ac = ac
        self.last_bpm = float("nan")       # last confident HR, bpm
        self.last_t = float("-inf")        # window centre of that value, s

    def step(self, est: HREstimate, hr_b: float = float("nan")) -> HREstimate:
        """Gate the estimate of one window; windows are given in time order.

        Args:
            est: tracked estimate of the window.
            hr_b: HR of the network branch alone in this window (bpm); NaN when absent.

        Returns:
            ``est`` unchanged when the gate is off or ``est.bpm`` is not finite. Otherwise
            a copy with ``score`` set; when the score is below ``min_score`` the copy has
            ``abstained`` = True and its bpm is NaN (mode ``abstain``) or, in mode
            ``hold``, the last confident value while that value exists and is not older
            than ``max_hold_s``, and the tracked value otherwise.
        """
        ac = self.ac
        if ac.mode == "off" or not np.isfinite(est.bpm):
            return est
        s = window_score(est.bpm, est.conf, hr_b, ac)
        if s >= ac.min_score:
            self.last_bpm, self.last_t = est.bpm, est.t
            return dataclasses.replace(est, score=s, abstained=False)
        if ac.mode == "abstain":
            return dataclasses.replace(est, bpm=float("nan"), score=s, abstained=True)
        # hold: the last confident value, unless there is none or it is older than max_hold_s
        fresh = ac.max_hold_s <= 0 or est.t - self.last_t <= ac.max_hold_s
        bpm = self.last_bpm if np.isfinite(self.last_bpm) and fresh else est.bpm
        return dataclasses.replace(est, bpm=bpm, score=s, abstained=True)


def gate_all(hr: list[HREstimate], fused, cfg: Config) -> list[HREstimate]:
    """Apply the gate to the tracked estimates of one recording.

    Args:
        hr: tracked estimates, one per window, in time order.
        fused: the matching list of ``FusedWindow``, which supplies the HR of the network
            branch in each window.
        cfg: configuration (section ``abstain``).

    Returns:
        The gated estimates; ``hr`` itself when the gate is off.
    """
    if cfg.abstain.mode == "off":
        return hr
    g = ConfidenceGate(cfg.abstain)
    return [g.step(h, network_hr(fw)) for h, fw in zip(hr, fused)]


def network_hr(fw) -> float:
    """HR (bpm) of the network branch alone in a fused window (entry ``"B"`` of
    ``hr_branches``); NaN when the window has no such entry."""
    hp = getattr(fw, "hr_branches", None) or {}
    v = hp.get("B", float("nan"))
    return float(v) if v is not None else float("nan")
