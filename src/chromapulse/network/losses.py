"""Training losses of the network branch.

The loss of one batch is a weighted sum (``PulseLoss``):

    L = w_pearson x (1 - r) + w_freq x CE + w_bandwidth x B + w_sparsity x S

- ``neg_pearson``, 1 - r: one minus the Pearson correlation between the predicted and the
  reference blood volume pulse (BVP). It is insensitive to scale and offset, so the network
  only has to reproduce the timing of the waveform.
- ``freq_ce``, CE: cross-entropy between the normalised power spectrum of the prediction in
  the heart-rate (HR) band (0.7-3.0 Hz) and a Gaussian target, with a standard deviation of
  one frequency bin, centred on the bin of the reference HR. It rewards the quantity that is
  reported (the spectral peak) and does not depend on the waveform of the reference, which
  differs between a contact sensor at the finger and the face.
- ``bandwidth``, B: fraction of the power of the prediction outside the HR band.
- ``sparsity``, S: fraction of the in-band power further than 0.1 Hz from the in-band peak.

The last two terms follow the SiNC method (CVPR 2023). They need no reference signal and
act as regularisers with a small weight; ``PulseLoss`` also accepts a batch without labels,
for which only these terms are evaluated. An optional fifth term, the approximation error of
the attention factorisation of the network, has the weight ``w_nmf``; it is 0 by default and
the training program does not use it.

Every function takes predictions of shape (B, T) sampled at ``fs`` Hz. Spectra are computed
from the standardised signal with a Hann window and an FFT zero-padded to ``nfft`` points,
so the losses apply to any chunk length and sampling rate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _standardise(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Zero mean and unit (sample) standard deviation along the last axis."""
    x = x - x.mean(dim=-1, keepdim=True)
    return x / (x.std(dim=-1, keepdim=True) + eps)


def neg_pearson(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of 1 - r, with r the Pearson correlation of ``pred`` and ``label``.

    Both tensors have shape (B, T).
    """
    p, y = _standardise(pred), _standardise(label)
    # torch.std divides by T - 1, so the mean of the products is rescaled by T / (T - 1)
    r = (p * y).mean(dim=-1) * pred.shape[-1] / (pred.shape[-1] - 1)
    return (1 - r).mean()


def power_spectrum(x: torch.Tensor, fs: float, nfft: int = 1024):
    """Power spectrum of each row of ``x`` (B, T).

    The rows are standardised, multiplied by a Hann window and transformed with a real FFT
    of length max(``nfft``, T).

    Returns:
        ``f`` (F,) frequencies in Hz and ``P`` (B, F) power |X|^2 (not normalised).
    """
    x = _standardise(x)
    win = torch.hann_window(x.shape[-1], periodic=False, device=x.device, dtype=x.dtype)
    X = torch.fft.rfft(x * win, n=max(nfft, x.shape[-1]))
    P = X.real ** 2 + X.imag ** 2
    f = torch.fft.rfftfreq(max(nfft, x.shape[-1]), d=1.0 / fs).to(x.device)
    return f, P


def freq_ce(pred: torch.Tensor, label: torch.Tensor, fs: float, f_lo: float = 0.7,
            f_hi: float = 3.0, nfft: int = 1024, sigma_bins: float = 1.0) -> torch.Tensor:
    """Spectral cross-entropy between prediction and reference HR.

    The target distribution over the frequency bins in [``f_lo``, ``f_hi``] is a Gaussian
    with a standard deviation of ``sigma_bins`` bins, centred on the bin of the in-band
    spectral peak of ``label`` and normalised to sum to one. The predicted distribution is
    the in-band power spectrum of ``pred`` normalised to sum to one. One bin is ``fs`` /
    ``nfft`` Hz wide (0.59 bpm at 10 Hz and 1024 points).

    Returns:
        Mean cross-entropy over the batch.
    """
    f, Pp = power_spectrum(pred, fs, nfft)
    _, Py = power_spectrum(label, fs, nfft)
    band = (f >= f_lo) & (f <= f_hi)
    Pp, Py, fb = Pp[:, band], Py[:, band], f[band]
    tgt = Py.argmax(dim=-1)                                  # bin of the reference HR
    k = torch.arange(fb.numel(), device=pred.device)[None, :]
    soft = torch.exp(-0.5 * ((k - tgt[:, None]) / sigma_bins) ** 2)
    soft = soft / soft.sum(dim=-1, keepdim=True)
    logp = torch.log(Pp / (Pp.sum(dim=-1, keepdim=True) + 1e-12) + 1e-12)
    return -(soft * logp).sum(dim=-1).mean()


def bandwidth(pred: torch.Tensor, fs: float, f_lo: float = 0.7, f_hi: float = 3.0,
              nfft: int = 1024) -> torch.Tensor:
    """Fraction of the power of ``pred`` outside [``f_lo``, ``f_hi``], averaged over the batch."""
    f, P = power_spectrum(pred, fs, nfft)
    band = (f >= f_lo) & (f <= f_hi)
    return (P[:, ~band].sum(-1) / (P.sum(-1) + 1e-12)).mean()


def sparsity(pred: torch.Tensor, fs: float, f_lo: float = 0.7, f_hi: float = 3.0,
             nfft: int = 1024, width_hz: float = 0.1) -> torch.Tensor:
    """Fraction of the in-band power of ``pred`` further than ``width_hz`` from the in-band
    spectral peak, averaged over the batch."""
    f, P = power_spectrum(pred, fs, nfft)
    band = (f >= f_lo) & (f <= f_hi)
    Pb, fb = P[:, band], f[band]
    peak = fb[Pb.argmax(dim=-1)]
    near = (fb[None, :] - peak[:, None]).abs() <= width_hz
    return ((Pb * ~near).sum(-1) / (Pb.sum(-1) + 1e-12)).mean()


def hr_from_pred(pred: torch.Tensor, fs: float, f_lo: float = 0.7, f_hi: float = 3.0,
                 nfft: int = 2048) -> torch.Tensor:
    """HR in bpm of each prediction (B, T): the frequency of the largest spectral bin in
    [``f_lo``, ``f_hi``], times 60. Returns a tensor of shape (B,)."""
    f, P = power_spectrum(pred, fs, nfft)
    band = (f >= f_lo) & (f <= f_hi)
    return 60.0 * f[band][P[:, band].argmax(dim=-1)]


class PulseLoss:
    """Weighted sum of the loss terms of this module.

    Args:
        fs: sampling rate of predictions and labels in Hz.
        w_pearson, w_freq, w_bandwidth, w_sparsity: weights of ``neg_pearson``, ``freq_ce``,
            ``bandwidth`` and ``sparsity``. A term with weight 0 is not evaluated.
        w_nmf: weight of the approximation error of the attention factorisation, divided by
            the number of elements of the prediction.
        f_lo, f_hi: HR band in Hz.
    """

    def __init__(self, fs: float, w_pearson: float = 1.0, w_freq: float = 0.5,
                 w_bandwidth: float = 0.0, w_sparsity: float = 0.0, w_nmf: float = 0.0,
                 f_lo: float = 0.7, f_hi: float = 3.0):
        self.fs, self.f_lo, self.f_hi = fs, f_lo, f_hi
        self.w = dict(pearson=w_pearson, freq=w_freq, bandwidth=w_bandwidth,
                      sparsity=w_sparsity, nmf=w_nmf)

    def __call__(self, pred: torch.Tensor, label: torch.Tensor | None,
                 nmf_err: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """Evaluate the loss of one batch.

        Args:
            pred: (B, T) predicted BVP.
            label: (B, T) reference BVP, or ``None``; without a label the two supervised
                terms are omitted.
            nmf_err: approximation error returned by the network in training mode, or
                ``None``.

        Returns:
            ``(total, parts)``: the weighted sum (a tensor that carries the gradient) and
            the unweighted value of each evaluated term as a float.
        """
        parts = {}
        if label is not None and self.w["pearson"]:
            parts["pearson"] = neg_pearson(pred, label)
        if label is not None and self.w["freq"]:
            parts["freq"] = freq_ce(pred, label, self.fs, self.f_lo, self.f_hi)
        if self.w["bandwidth"]:
            parts["bandwidth"] = bandwidth(pred, self.fs, self.f_lo, self.f_hi)
        if self.w["sparsity"]:
            parts["sparsity"] = sparsity(pred, self.fs, self.f_lo, self.f_hi)
        if nmf_err is not None and self.w["nmf"]:
            parts["nmf"] = nmf_err / pred.numel()
        total = sum(self.w[k] * v for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
