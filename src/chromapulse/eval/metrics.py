"""Agreement metrics between estimated and reference heart rate (HR).

The module computes the metrics that the competition document requires, over the pairs
(estimate, reference) in which both values are finite. With d = estimate - reference in
beats per minute (bpm):

- MAE = mean(|d|) and RMSE = sqrt(mean(d^2));
- MAPE = 100 x mean(|d| / |reference|) in per cent;
- Pearson correlation coefficient r with a 95 % confidence interval from the Fisher z
  transform: z = atanh(r), standard error 1 / sqrt(n - 3), interval tanh(z +- 1.96 se);
- Bland-Altman bias = mean(d) and limits of agreement bias +- 1.96 sd(d), where sd is the
  sample standard deviation; a positive bias means that the estimate reads high;
- the share of pairs with |d| <= 5 bpm.

``agreement`` is used by the evaluation runner (``eval/runner.py``) for every condition and
stratum and by the deliverables of the processing pipeline; ``bland_altman_plot`` draws the
corresponding figure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Agreement:
    """Agreement metrics of one set of (estimate, reference) pairs.

    ``n`` is the number of pairs with both values finite. ``mae``, ``rmse``, ``ba_bias``,
    ``ba_sd`` and the limits of agreement ``ba_loa_lo``/``ba_loa_hi`` are in bpm; ``mape`` is
    in per cent; ``r_ci_lo``/``r_ci_hi`` bound the 95 % interval of ``pearson_r``;
    ``within5`` is the fraction of pairs with an absolute error of at most 5 bpm. A metric
    that cannot be computed is nan.
    """

    n: int
    mae: float
    rmse: float
    mape: float
    pearson_r: float
    r_ci_lo: float
    r_ci_hi: float
    ba_bias: float
    ba_sd: float
    ba_loa_lo: float
    ba_loa_hi: float
    within5: float

    def as_dict(self) -> dict:
        """Return the metrics as a dictionary keyed by field name."""
        return asdict(self)


def pearson_ci(r: float, n: int, z_crit: float = 1.959964) -> tuple[float, float]:
    """Confidence interval of a Pearson correlation coefficient by the Fisher z transform.

    ``r`` is the sample correlation of ``n`` pairs and ``z_crit`` the normal quantile of the
    interval (1.959964 for 95 %). Returns (lower, upper); both are nan when ``n`` < 4 or
    ``r`` is not finite.
    """
    if n < 4 or not np.isfinite(r):
        return float("nan"), float("nan")
    # atanh diverges at |r| = 1; the clip keeps the transform finite.
    r = float(np.clip(r, -0.999999, 0.999999))
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se))


def agreement(est: np.ndarray, ref: np.ndarray) -> Agreement:
    """Compute the agreement metrics of estimates against references.

    ``est`` and ``ref`` are arrays of equal shape in bpm; pairs with a non-finite value are
    excluded. The Bland-Altman difference is estimate minus reference, and the limits of
    agreement are bias +- 1.96 standard deviations of that difference. MAPE is nan when a
    reference value is zero, Pearson r is nan for fewer than three pairs or a constant
    series, and the standard deviation is nan for a single pair.
    """
    est = np.asarray(est, np.float64)
    ref = np.asarray(ref, np.float64)
    m = np.isfinite(est) & np.isfinite(ref)
    e, r = est[m], ref[m]
    n = int(m.sum())
    nan = float("nan")
    if n == 0:
        return Agreement(0, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan, nan)
    d = e - r
    mae = float(np.mean(np.abs(d)))
    rmse = float(np.sqrt(np.mean(d ** 2)))
    mape = float(np.mean(np.abs(d) / np.abs(r)) * 100) if np.all(r != 0) else nan
    if n >= 3 and np.std(e) > 0 and np.std(r) > 0:
        pr = float(np.corrcoef(e, r)[0, 1])
    else:
        pr = nan
    lo, hi = pearson_ci(pr, n)
    bias = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else nan
    return Agreement(n, mae, rmse, mape, pr, lo, hi, bias, sd, bias - 1.96 * sd, bias + 1.96 * sd,
                     float(np.mean(np.abs(d) <= 5.0)))


def bland_altman_plot(est: np.ndarray, ref: np.ndarray, title: str, path: str) -> None:
    """Save a Bland-Altman plot of estimates against references to ``path``.

    Each finite pair is drawn at (mean of estimate and reference, estimate - reference);
    the solid line marks the bias and the dashed lines the limits of agreement. The
    non-interactive Agg backend is selected so that no display is required.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = np.isfinite(est) & np.isfinite(ref)
    a = agreement(est, ref)
    mean = (est[m] + ref[m]) / 2
    diff = est[m] - ref[m]
    fig, ax = plt.subplots(figsize=(5, 4), dpi=120)
    ax.scatter(mean, diff, s=6, alpha=0.5)
    for y, ls in ((a.ba_bias, "-"), (a.ba_loa_lo, "--"), (a.ba_loa_hi, "--")):
        if np.isfinite(y):
            ax.axhline(y, ls=ls, lw=1, color="k")
    ax.set_xlabel("mean of estimate and reference (bpm)")
    ax.set_ylabel("estimate - reference (bpm)")
    ax.set_title(f"{title}\nbias {a.ba_bias:.2f}, LoA [{a.ba_loa_lo:.1f}, {a.ba_loa_hi:.1f}], n={a.n}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
