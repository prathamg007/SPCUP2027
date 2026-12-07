"""Inference of the network branch: face crops on the 10 Hz grid -> continuous blood volume
pulse (BVP) -> one power spectrum per heart-rate (HR) window.

``NetworkRunner`` wraps a PyTorch checkpoint or an exported ONNX file behind one ``predict``
call. A comma-separated list of files forms an ensemble: the output of each member is
standardised per chunk and the outputs are averaged.

``run_bvp`` runs the network on chunks of ``chunk`` frames (100) that start every ``hop``
frames (50) and joins the standardised chunk outputs by Hann-weighted overlap-add. A chunk is
run only if at least ``min_valid_frac`` of its frames have a tracked face; an invalid frame
inside it repeats the previous valid crop, which gives a zero temporal difference, exactly
as in the training chunks. Output samples that no chunk covers are marked invalid. An
optional Gaussian blur of the crops suppresses sensor and codec noise; it can be skipped for
chunks in which the lower face is covered.

``window_spectra`` computes the spectrum of each window in the same way as the chrominance
branch (periodogram normalised to unit power in the HR band, with the same SNR measure), so
that the fusion stage can compare and combine the two branches directly.

``export_onnx`` writes the inference graph of a checkpoint to an ONNX file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import Config
from ..chrominance import WindowSpectrum
from ..signals.spectral import band_peak, periodogram
from ..signals.sqi import peak_sharpness, snr_db
from ..signals.windows import window_centers, window_mask
from ..types import Signal


class NetworkRunner:
    """One network, or an ensemble of networks, behind a single ``predict`` call.

    Args:
        weights: path of a checkpoint (``.pt`` written by ``chromapulse-train`` or a
            released ``.pth``) or of an ONNX file (``.onnx``). Several paths separated by
            commas form an ensemble; each member is loaded as its own ``NetworkRunner``.
        device: PyTorch device of a checkpoint. ONNX files run on the CPU execution
            provider.
        threads: CPU threads used for inference; ``None`` or 0 keeps the library default.
            For ONNX the limit applies to the session; for PyTorch it is set process-wide
            with ``torch.set_num_threads``. One thread per session avoids contention between
            ensemble members.
    """

    def __init__(self, weights: str, device: str = "cpu", threads: int | None = None):
        self.weights = str(weights)
        parts = [w.strip() for w in self.weights.split(",") if w.strip()]
        self.members = [NetworkRunner(w, device, threads) for w in parts] if len(parts) > 1 else []
        if self.members:
            self.sess = self.model = None
            return
        if parts:
            self.weights = parts[0]
        if self.weights.endswith(".onnx"):
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = so.inter_op_num_threads = int(threads)
            self.sess = ort.InferenceSession(self.weights, so, providers=["CPUExecutionProvider"])
            self.model = None
        else:
            import torch
            from .model import model_for_weights
            if threads:
                torch.set_num_threads(int(threads))
            self.torch = torch
            self.model = model_for_weights(self.weights)
            self.model.eval().to(device)
            self.device = device
            self.sess = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run the network on a batch of chunks.

        Args:
            x: (B, 3, T, S, S) float32 crops in 0-255.

        Returns:
            (B, T) BVP. For an ensemble, the mean over the members of their outputs, each
            standardised (zero mean, unit standard deviation) along time per chunk.
        """
        if self.members:
            ys = []
            for m in self.members:
                y = np.asarray(m.predict(x), dtype=np.float64)
                ys.append((y - y.mean(axis=-1, keepdims=True)) / (y.std(axis=-1, keepdims=True) + 1e-9))
            return np.mean(ys, axis=0).astype(np.float32)
        if self.sess is not None:
            return self.sess.run(None, {"frames": x.astype(np.float32)})[0]
        with self.torch.no_grad():
            return self.model(self.torch.from_numpy(x).to(self.device)).cpu().numpy()


def network_bvp(crops: np.ndarray, traces, runner: "NetworkRunner", cfg: Config, chunk: int | None = None,
                hop: int | None = None) -> Signal:
    """BVP of the network branch for a whole recording, with every option of ``cfg.network``.

    Calls ``run_bvp`` with the chunk length, hop, validity limit, mirrored-input averaging
    and crop blur of the configuration. ``chunk`` and ``hop`` override the configured chunk
    length and hop (frames).

    Args:
        crops: (N, S, S, 3) face crops on the analysis grid.
        traces: the ``TraceSet`` of the same frames (time stamps, validity, occlusion).
        runner: the network or ensemble.
    """
    pb = cfg.network
    no_blur = no_blur_frames(traces, cfg)
    return run_bvp(crops, traces.valid, traces.t, runner, chunk or pb.chunk_frames, hop or pb.hop_frames,
                   pb.min_valid_frac, pb.flip_tta, pb.crop_blur_sigma, no_blur, cfg.chrominance.mask_frac)


def no_blur_frames(traces, cfg: Config, last: int | None = None) -> np.ndarray | None:
    """Per-frame flags of frames whose crops are exempt from the blur (lower face covered).

    Returns ``None`` when the exemption does not apply, i.e. unless ``network.crop_blur_sigma``
    is positive and ``network.crop_blur_unmasked_only`` is set. Otherwise returns the boolean
    array (N,) of ``chrominance.lower_face_covered``; with ``last``, only its last ``last``
    entries (streaming use).
    """
    pb = cfg.network
    if not (pb.crop_blur_sigma > 0 and pb.crop_blur_unmasked_only):
        return None
    from ..chrominance import lower_face_covered
    c = lower_face_covered(traces, cfg)
    return c[-last:] if last else c


def blur_crops(crops: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of every crop.

    The pulse signal is spatially smooth, whereas sensor and codec noise is not, so a spatial
    low-pass raises the SNR of the input.

    Args:
        crops: (T, S, S, 3) crops.
        sigma: standard deviation of the Gaussian kernel in crop pixels.

    Returns:
        (T, S, S, 3) float32 blurred crops (reflected borders).
    """
    import cv2
    out = np.empty(crops.shape, np.float32)
    for i in range(len(crops)):
        out[i] = cv2.GaussianBlur(np.asarray(crops[i], np.float32), (0, 0), sigma,
                                  borderType=cv2.BORDER_REFLECT)
    return out


def run_bvp(crops: np.ndarray, valid: np.ndarray, t: np.ndarray, runner: NetworkRunner,
            chunk: int = 100, hop: int = 50, min_valid_frac: float = 0.9,
            flip_tta: bool = False, blur_sigma: float = 0.0,
            no_blur: np.ndarray | None = None, no_blur_frac: float = 0.5) -> Signal:
    """Chunked network inference with Hann-weighted overlap-add.

    Chunks start at 0, ``hop``, 2 x ``hop``, ...; a last chunk ending at the final frame is
    added when the regular chunks do not reach it. The output of each chunk is standardised
    before it is added, so that chunks contribute with equal amplitude.

    Args:
        crops: (N, S, S, 3) face crops, values in 0-255.
        valid: (N,) bool, a face was tracked in the frame.
        t: (N,) time stamps in seconds.
        runner: the network or ensemble.
        chunk, hop: chunk length and chunk spacing in frames.
        min_valid_frac: a chunk with a smaller fraction of valid frames is not run.
        flip_tta: also run each chunk mirrored left-right and average the two standardised
            outputs. Horizontal flips are a training augmentation, so the network is
            expected to give the same signal for both.
        blur_sigma: if positive, the crops are blurred with a Gaussian of this standard
            deviation (pixels) before inference.
        no_blur: optional (N,) bool flags (e.g. lower face covered). A chunk in which at
            least the fraction ``no_blur_frac`` of the valid frames is flagged uses the
            crops without blur.
        no_blur_frac: see ``no_blur``.

    Returns:
        ``Signal`` on ``t`` with the BVP. A sample is valid if a chunk that was run covers
        it and its frame is valid; samples without any chunk are zero. A recording shorter
        than one chunk yields no valid sample.
    """
    N = len(t)
    plain = crops
    if blur_sigma > 0 and N:
        crops = blur_crops(crops, blur_sigma)
    acc, wsum = np.zeros(N), np.zeros(N)
    starts = list(range(0, max(N - chunk, 0) + 1, hop))
    if N >= chunk and starts[-1] != N - chunk:
        starts.append(N - chunk)               # extra chunk that covers the end of the recording
    # Hann taper without its zero end points, so that every covered sample has a positive weight
    win = np.hanning(chunk + 2)[1:-1]
    for s in starts:
        sl = slice(s, s + chunk)
        v = valid[sl]
        if len(v) < chunk or v.mean() < min_valid_frac:
            continue
        # index of the latest valid frame at or before each frame (the first valid frame for
        # leading invalid frames): invalid frames repeat a valid crop
        idx = np.flatnonzero(v)
        fill = idx[np.clip(np.searchsorted(idx, np.arange(chunk), side="right") - 1, 0, None)]
        src = crops
        if no_blur is not None and src is not plain and v.any() and no_blur[sl][v].mean() >= no_blur_frac:
            src = plain
        x = src[sl][fill].transpose(3, 0, 1, 2)[None].astype(np.float32)   # (1, 3, chunk, S, S)
        y = runner.predict(x)[0].astype(np.float64)
        y = (y - y.mean()) / (y.std() + 1e-9)
        if flip_tta:
            y2 = runner.predict(np.ascontiguousarray(x[..., ::-1]))[0].astype(np.float64)
            y = y + (y2 - y2.mean()) / (y2.std() + 1e-9)
            y = (y - y.mean()) / (y.std() + 1e-9)
        acc[sl] += win * y
        wsum[sl] += win
    ok = wsum > 1e-6
    bvp = np.where(ok, acc / np.maximum(wsum, 1e-9), 0.0)
    return Signal(t, bvp, ok & valid)


def window_spectra(bvp: Signal, cfg: Config, centers: np.ndarray | None = None,
                   nfft: int = 4096) -> list[WindowSpectrum]:
    """Power spectrum, HR and SNR of the network BVP in each HR window.

    For each window the Hann-windowed periodogram is normalised to unit power in the HR band
    [``band.f_lo``, ``band.f_hi``]. The HR is the in-band spectral peak. The SNR is the SNR
    measure of the CHROM paper at that peak; its upper frequency limit is raised to
    2 x f_peak + 0.3 Hz where necessary, so that the second harmonic counts as signal.

    Args:
        bvp: BVP of the network branch on the analysis grid.
        cfg: configuration (band limits, window length and hop, validity limit).
        centers: window centres in seconds; by default all complete windows of the signal.
        nfft: minimum FFT length.

    Returns:
        One ``WindowSpectrum`` per centre. A window with fewer than 4 samples or with a
        fraction of valid samples below ``window.min_valid_frac`` is returned as invalid
        (empty spectrum, HR NaN, SNR -inf).
    """
    f_lo, f_hi = cfg.band.f_lo, cfg.band.f_hi
    win = cfg.window.win_s
    if centers is None:
        centers = window_centers(bvp.t[0], bvp.t[-1] + 1 / bvp.fs, win, cfg.window.hop_s)
    fs = bvp.fs
    out = []
    for c in centers:
        m = window_mask(bvp.t, c, win)
        if m.sum() < 4 or bvp.valid[m].mean() < cfg.window.min_valid_frac:
            out.append(WindowSpectrum(c, np.zeros(0), np.zeros(0), np.nan, -np.inf, 1.0, False))
            continue
        f, P = periodogram(bvp.x[m], fs, min_nfft=nfft)
        band = (f >= f_lo) & (f <= f_hi)
        P = P / max(P[band].sum(), 1e-12)
        hr_f, _ = band_peak(f, P, f_lo, f_hi)
        out.append(WindowSpectrum(c, f, P, 60 * hr_f, snr_db(f, P, hr_f, f_lo, max(f_hi, 2 * hr_f + 0.3)),
                                  peak_sharpness(f, P, f_lo, f_hi), True))
    return out


def export_onnx(weights: str, path: str | Path, chunk: int = 100, size: int = 72,
                opset: int = 17) -> Path:
    """Export the inference graph of a checkpoint to ONNX.

    The graph has the input ``frames`` (batch, 3, time, ``size``, ``size``) and the output
    ``bvp`` (batch, time), with dynamic batch and time axes. The attention module is not
    part of it, because the model is exported in evaluation mode.

    Args:
        weights: checkpoint accepted by ``model.model_for_weights``.
        path: output file; missing parent directories are created.
        chunk: number of frames of the example input used for tracing.
        size: crop size in pixels.
        opset: ONNX operator-set version.

    Returns:
        ``path`` as a ``Path``.
    """
    import torch
    from .model import model_for_weights
    model = model_for_weights(weights)
    model.eval()
    x = torch.rand(1, 3, chunk, size, size) * 255
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (x,), str(path), input_names=["frames"], output_names=["bvp"],
                      dynamic_axes={"frames": {0: "batch", 2: "time"}, "bvp": {0: "batch", 1: "time"}},
                      opset_version=opset, dynamo=False)
    return path
