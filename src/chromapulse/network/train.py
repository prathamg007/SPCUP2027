"""Command-line entry point ``chromapulse-train``: training of the network of the network
branch on chunk directories.

    chromapulse-train --config configs/train_network.yaml [--set epochs=2 device=cpu]

The options are the fields of ``TrainConfig``; ``--set key=value`` overrides single fields
of the configuration file.

Optimisation. AdamW with a one-cycle learning-rate schedule (maximum ``lr``, one scheduler
step per batch) and gradient-norm clipping at 5. The loss is ``losses.PulseLoss``:
``w_pearson`` x (1 - Pearson r) + ``w_freq`` x spectral cross-entropy + ``w_bandwidth`` x
out-of-band power fraction + ``w_sparsity`` x in-band power away from the peak.

Sampling. An epoch consists of ceil(number of training chunks / ``batch_size``) batches
(or ``max_steps_per_epoch``), drawn by weighted sampling with replacement. The weight of a
chunk is the product of the following factors:

- Severity curriculum: ``curriculum`` is a list of [first epoch, highest level admitted];
  chunks above the level admitted in the current epoch have weight 0.
- Level balance: every admitted level receives the same share of the epoch, multiplied by
  ``level_weights[level]`` (1 if not given), so that the levels with few variants are not
  outnumbered by the others.
- HR balance (``hr_balance``, off by default): the chunks are binned by reference HR in
  bins of ``hr_bin_bpm`` (10 bpm), and each chunk is weighted by the count of the most
  frequent bin divided by the count of its own bin, limited to ``hr_bin_cap``. The
  reference HR of the training set is concentrated at resting values; the factor raises the
  share of the rarer high and low rates.
- Label-quality filter (``label_qc``, off by default): chunks whose reference signal has an
  SNR below ``label_min_snr_db`` (2 dB) at the reference HR, or whose spectral HR and
  beat-count HR differ by more than ``label_max_disagree_bpm`` (no limit by default), have
  weight 0.
- ``low_light_share`` (0 = off): chunks of a low-light chunk set are rescaled to carry this
  share of the total weight.

Model selection. After every epoch the network is evaluated on the validation chunks up to
severity ``val_max_level``: the HR of each 10 s chunk is the spectral peak of the prediction
and is compared with the reference HR. ``best.pt`` is the epoch with the lowest validation
HR mean absolute error (MAE), not the lowest validation loss, because HR is the reported
quantity. ``last.pt`` holds the last epoch together with the optimiser and scheduler state,
so that an interrupted run can be continued with ``resume``. ``log.csv`` holds one row per
epoch.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import ChunkDataset, to_model_input
from .losses import PulseLoss, hr_from_pred
from .model import FactorizePhysNet, load_released, load_weights, n_params
from ..signals.spectral import periodogram
from ..signals.sqi import snr_db


@dataclass
class TrainConfig:
    """Options of a training run (the keys of the YAML configuration file)."""

    chunks: str | list = "cache/chunks"  # one chunk directory or a list (pooled), e.g. [mcd, mcd_masked]
    out: str = "runs/network"              # output directory: best.pt, last.pt, log.csv, train_config.json
    init: str = ""                       # initial weights: released .pth or chromapulse-train .pt ("" = random)
    resume: str = ""                     # last.pt of an interrupted run: continue after its epoch
    nmf_layout: str = ""                 # "" = "toolbox" when init is a released .pth, else "time"
    conv: str = "standard"               # standard | separable (depthwise-separable; the ChromaPulse network)
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-3                     # maximum learning rate of the one-cycle schedule
    weight_decay: float = 0.0
    dropout: float = 0.1
    length: int = 100                    # frames per training chunk
    fs: float = 10.0                     # sampling rate of the chunks (Hz)
    # severity curriculum: list of [first epoch, highest level admitted from that epoch on]
    curriculum: list = field(default_factory=lambda: [[0, 1], [5, 2], [10, 3], [12, 4]])
    level_weights: dict = field(default_factory=dict)   # relative sampling share per level, e.g. {4: 0.1}
    val_max_level: int = 4               # best.pt is selected on validation chunks up to this level
    w_pearson: float = 1.0               # loss weights (losses.PulseLoss)
    w_freq: float = 0.5
    w_bandwidth: float = 0.1
    w_sparsity: float = 0.0
    device: str = "cpu"
    num_workers: int = 2
    seed: int = 0
    max_steps_per_epoch: int = 0         # 0 = full epoch; a small number gives a short test run
    hr_balance: bool = False             # inverse-frequency sampling weights over bins of the reference HR
    hr_bin_bpm: float = 10.0
    hr_bin_cap: float = 3.0              # upper limit of the factor relative to the most frequent bin
    label_qc: bool = False               # exclude chunks whose reference signal is not a clean pulse
    label_min_snr_db: float = 2.0
    # The beat-count check is off by default: in reference signals sampled at 10 Hz a dicrotic
    # notch is often counted as a beat, so a tight limit rejects many clean chunks.
    label_max_disagree_bpm: float = float("inf")
    # Speed options, off by default: raw_input passes uint8 crops to the device and augments
    # there; amp runs the forward pass under bfloat16 or float16 autocast.
    raw_input: bool = False
    amp: bool = False
    # Low light (C1), off by default. low_light_p is the probability per chunk of a low-light
    # simulation on the crops on the device (requires raw_input; an approximation, see
    # dataset.low_light_augment). low_light_share gives the chunks of a low-light chunk set
    # (network/chunks.py, force_low_light) this share of each epoch (0 = their share by count
    # and weight).
    low_light_p: float = 0.0
    low_light_rules_p: float = 0.3
    low_light_share: float = 0.0
    cudnn_benchmark: bool = False


def load_train_config(path: str | None, overrides: list[str]) -> TrainConfig:
    """Read a training configuration.

    Args:
        path: YAML file with ``TrainConfig`` fields, or ``None`` for the defaults.
        overrides: strings ``key=value``; each value is parsed as YAML and replaces the
            field ``key``.

    Raises:
        ValueError: a key is not a field of ``TrainConfig``.
    """
    data = yaml.safe_load(Path(path).read_text()) if path else {}
    for o in overrides:
        k, v = o.split("=", 1)
        data[k] = yaml.safe_load(v)
    names = {f.name for f in fields(TrainConfig)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown training option(s): {sorted(unknown)}")
    return TrainConfig(**data)


def max_level(curriculum: list, epoch: int) -> int:
    """Highest severity level admitted in ``epoch`` (counted from 0).

    ``curriculum`` is a list of [first epoch, level]; the entry with the latest first epoch
    that has been reached applies. Before the first entry the level is 0.
    """
    lvl = 0
    for e, l in sorted(curriculum):
        if epoch >= e:
            lvl = l
    return lvl


def balanced_weights(sev: np.ndarray, allowed: int, level_weights: dict | None = None) -> np.ndarray:
    """Sampling weight of each chunk under the curriculum and the level balance.

    Each level that is present and not above ``allowed`` receives the total weight
    ``level_weights[level]`` (1 if not given), divided equally among its chunks. Chunks of
    higher levels have weight 0.

    Args:
        sev: (n,) severity level of each chunk.
        allowed: highest level admitted.
        level_weights: optional level -> relative share.

    Returns:
        (n,) weights (not normalised).
    """
    lw = {int(k): float(v) for k, v in (level_weights or {}).items()}
    w = np.zeros(len(sev))
    levels = [l for l in np.unique(sev) if l <= allowed]
    for l in levels:
        m = sev == l
        w[m] = lw.get(int(l), 1.0) / m.sum()
    return w


def share_weights(w: np.ndarray, group: np.ndarray, share: float) -> np.ndarray:
    """Rescale weights so that the chunks in ``group`` carry ``share`` of the total.

    The relative weights inside the group and outside it are kept; the result sums to one.
    ``w`` is returned unchanged if either side has no weight.

    Args:
        w: (n,) weights.
        group: (n,) bool membership.
        share: target share of the group, in [0, 1).
    """
    g, o = w * group, w * ~group
    if g.sum() <= 0 or o.sum() <= 0:
        return w
    return share * g / g.sum() + (1 - share) * o / o.sum()


def hr_weights(hr: np.ndarray, bin_bpm: float = 10.0, cap: float = 3.0) -> np.ndarray:
    """Sampling factor of each chunk that balances the reference HR.

    The chunks are binned by HR in bins of ``bin_bpm``. The factor of a chunk is the count of
    the most frequent bin divided by the count of its own bin, limited to ``cap``: 1 for the
    most frequent bin and at most ``cap`` for the rarest. A chunk without a finite HR gets 0.

    Args:
        hr: (n,) reference HR in bpm.
        bin_bpm: bin width in bpm.
        cap: upper limit of the factor.
    """
    ok = np.isfinite(hr)
    w = np.zeros(len(hr))
    if not ok.any():
        return w
    b = np.floor(hr[ok] / bin_bpm).astype(int)
    _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
    w[ok] = np.minimum(cnt.max() / cnt[inv], cap)
    return w


def label_quality(labels: np.ndarray, hr: np.ndarray, fs: float, f_lo: float = 0.7,
                  f_hi: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Two quality measures of the reference signal of each chunk.

    - SNR in dB (the SNR measure of the CHROM paper) of the periodogram of the label at the
      reference HR, evaluated in [``f_lo``, ``f_hi``].
    - Absolute difference in bpm between the reference HR and a beat-count HR. The latter is
      (number of peaks - 1) divided by the time from the first to the last peak, so that the
      time quantisation of one sample (0.1 s at 10 Hz) applies once to the whole chunk and
      not to every beat. Peaks are at least 0.8 of the shortest beat period apart and have a
      prominence of at least 0.3 standard deviations.

    Args:
        labels: reference BVP of each chunk, each of shape (L,).
        hr: (n,) reference HR in bpm (the spectral peak of the label).
        fs: sampling rate in Hz.
        f_lo, f_hi: HR band in Hz.

    Returns:
        ``(snr, dis)``, each (n,). A chunk without a finite HR or with a constant label has
        SNR -inf; the difference is +inf there and where fewer than three peaks are found.
    """
    from scipy.signal import find_peaks
    snr, dis = np.full(len(labels), -np.inf), np.full(len(labels), np.inf)
    for i, y in enumerate(labels):
        y = np.asarray(y, np.float64)
        if not np.isfinite(hr[i]) or y.std() < 1e-9:
            continue
        f, P = periodogram(y, fs)
        snr[i] = snr_db(f, P, hr[i] / 60, f_lo, f_hi)
        pk, _ = find_peaks(y, distance=max(1, int(fs / f_hi * 0.8)), prominence=0.3 * y.std())
        if pk.size >= 3:
            dis[i] = abs(60 * (pk.size - 1) * fs / (pk[-1] - pk[0]) - hr[i])
    return snr, dis


@torch.no_grad()
def evaluate(model, loader, fs: float, device) -> dict:
    """HR error of ``model`` on the chunks of ``loader``.

    The HR of a chunk is the spectral peak of the prediction (``losses.hr_from_pred``).

    Returns:
        ``val_mae``: mean absolute HR error in bpm; ``val_within5``: fraction of chunks with
        an error of at most 5 bpm; ``val_n``: number of chunks. The first two are NaN for
        an empty loader.
    """
    model.eval()
    errs = []
    for x, y, hr in loader:
        pred = model(x.to(device))
        est = hr_from_pred(pred, fs).cpu()
        errs.append((est - hr).abs())
    e = torch.cat(errs).numpy() if errs else np.zeros(0)
    return {"val_mae": float(e.mean()) if e.size else float("nan"),
            "val_within5": float((e <= 5).mean()) if e.size else float("nan"), "val_n": int(e.size)}


def build_model(tc: TrainConfig) -> FactorizePhysNet:
    """The network of a run, with the initial weights of ``tc.init`` if given.

    An ``init`` file with the extension ``.pth`` is a released FactorizePhys checkpoint; the
    factorisation layout then defaults to ``"toolbox"``, with which those weights were
    trained. Otherwise the layout defaults to ``"time"``.
    """
    # an empty YAML value (--set init=) is parsed as None
    released = (tc.init or "").endswith(".pth")
    layout = tc.nmf_layout or ("toolbox" if released else "time")
    model = FactorizePhysNet(dropout=tc.dropout, nmf_layout=layout, conv=tc.conv)
    if tc.init:
        load_released(model, tc.init) if released else load_weights(model, tc.init)
    return model


def train(tc: TrainConfig, log=print) -> dict:
    """Run a training (procedure in the module docstring).

    Writes into ``tc.out``: ``train_config.json``; after every epoch ``last.pt`` (weights,
    configuration, metrics, optimiser and scheduler state, history) and ``log.csv``; and
    ``best.pt`` (weights, configuration, metrics) in every epoch whose selection score is
    the best so far. The score is the validation HR MAE, or the training loss when there are
    no validation chunks.

    Args:
        tc: options of the run.
        log: receives the progress lines.

    Returns:
        ``{"best": best score, "history": list of per-epoch metric rows}``.
    """
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    out = Path(tc.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(asdict(tc), indent=1))
    device = torch.device(tc.device)
    if tc.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    model = build_model(tc).to(device)
    train_ds = ChunkDataset(tc.chunks, "train", tc.length, augment=True, seed=tc.seed, raw=tc.raw_input)
    val_ds = ChunkDataset(tc.chunks, "val", tc.length, augment=False, max_severity=tc.val_max_level)
    if len(train_ds) == 0:
        raise RuntimeError(f"no training chunks in {tc.chunks}")
    log(f"[train] model {n_params(model)} params; {len(train_ds)} train / {len(val_ds)} val chunks")
    sev = train_ds.severity()
    # per-chunk factors that do not change over the epochs (HR balance, label-quality filter)
    extra = np.ones(len(sev))
    if tc.hr_balance or tc.label_qc:
        hr = train_ds.label_hr()
    if tc.hr_balance:
        extra *= hr_weights(hr, tc.hr_bin_bpm, tc.hr_bin_cap)
    if tc.label_qc:
        snr, dis = label_quality(train_ds.label_waves(), hr, tc.fs)
        keep = (snr >= tc.label_min_snr_db) & (dis <= tc.label_max_disagree_bpm)
        extra *= keep
        log(f"[train] label check keeps {keep.mean():.1%} of train chunks")
    if tc.low_light_p > 0 and not tc.raw_input:
        raise ValueError("low_light_p needs raw_input: true (the augmentation runs on the device)")
    if not 0 <= tc.low_light_share < 1:
        raise ValueError("low_light_share must be in [0, 1)")
    is_ll = train_ds.low_light()
    if is_ll.any():
        log(f"[train] {is_ll.mean():.1%} of train chunks are from a low-light set")
    steps = tc.max_steps_per_epoch or int(np.ceil(len(train_ds) / tc.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, epochs=tc.epochs, steps_per_epoch=steps)
    loss_fn = PulseLoss(tc.fs, tc.w_pearson, tc.w_freq, tc.w_bandwidth, tc.w_sparsity)
    pin = device.type == "cuda"
    val_loader = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, num_workers=tc.num_workers,
                            pin_memory=pin)
    # Separate generators for the device-side augmentations. The flip and gain draws come
    # from a CPU generator, so their sequence does not depend on the training device.
    aug_gen = torch.Generator(device="cpu").manual_seed(tc.seed + 7919)
    ll_gen = (torch.Generator(device=device).manual_seed(tc.seed + 104729)
              if tc.low_light_p > 0 else None)
    # Mixed precision: bfloat16 on the CPU and on CUDA devices of compute capability 8 or
    # higher, float16 otherwise. Only float16 needs gradient scaling.
    amp_dtype = (torch.bfloat16 if device.type != "cuda" or torch.cuda.get_device_capability()[0] >= 8
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=tc.amp and amp_dtype == torch.float16)
    best, history, start = float("inf"), [], 0
    if tc.resume:
        best, history, start = resume_state(tc.resume, model, opt, sched, steps, device)
        log(f"[train] resuming from {tc.resume} at epoch {start} (best so far {best:.4g})")
    for epoch in range(start, tc.epochs):
        allowed = max_level(tc.curriculum, epoch)
        w = balanced_weights(sev, allowed, tc.level_weights) * extra
        if tc.low_light_share > 0:
            w = share_weights(w, is_ll, tc.low_light_share)
        if w.sum() == 0:                     # no chunk is admitted: fall back to uniform sampling
            w = np.ones(len(sev))
        # the sampler and the worker generators are seeded per epoch, so the chunks drawn in
        # an epoch do not depend on whether the run was resumed
        sampler = WeightedRandomSampler(torch.as_tensor(w), steps * tc.batch_size, replacement=True,
                                        generator=torch.Generator().manual_seed(tc.seed + epoch))
        loader = DataLoader(train_ds, batch_size=tc.batch_size, sampler=sampler,
                            num_workers=tc.num_workers, drop_last=True, pin_memory=pin,
                            worker_init_fn=_reseed_worker(tc.seed + 1000 * epoch))
        model.train()
        t0, parts_sum, n = time.time(), {}, 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            if tc.raw_input:
                x = to_model_input(x, augment=True, gen=aug_gen, low_light_p=tc.low_light_p,
                                   low_light_rules_p=tc.low_light_rules_p, low_light_gen=ll_gen)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=tc.amp):
                pred, nmf_err = model(x)
            # the loss (FFT, correlation) is always evaluated in float32
            loss, parts = loss_fn(pred.float(), y, None if nmf_err is None else nmf_err.float())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            # the one-cycle schedule accepts no step beyond its total number of steps
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + v
            n += 1
        row = {"epoch": epoch, "max_level": allowed, "seconds": time.time() - t0,
               **{k: v / max(n, 1) for k, v in parts_sum.items()}}
        if len(val_ds):
            row.update(evaluate(model, val_loader, tc.fs, device))
        history.append(row)
        log("[train] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in row.items()))
        # selection score: validation HR MAE, or the training loss without validation chunks
        score = row.get("val_mae", row["loss"])
        if np.isfinite(score) and score < best:
            best = score
        ckpt = {"model": model.state_dict(), "train_config": asdict(tc), "epoch": epoch, "metrics": row}
        if score == best:
            torch.save(ckpt, out / "best.pt")
        torch.save({**ckpt, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "best": best, "history": history}, out / "last.pt")
        write_log(out / "log.csv", history)
    return {"best": best, "history": history}


class _reseed_worker:
    """Worker initialisation function that gives every data-loader worker its own seed.

    Each worker receives a copy of the dataset and therefore of its random generator;
    without a new seed all workers would draw the same temporal offsets and flips. Worker
    ``i`` is seeded with ``base + i``.
    """

    def __init__(self, base: int):
        self.base = base

    def __call__(self, worker_id: int) -> None:
        info = torch.utils.data.get_worker_info()
        info.dataset.rng = np.random.default_rng(self.base + worker_id)


def resume_state(path: str, model, opt, sched, steps: int, device) -> tuple[float, list, int]:
    """Restore an interrupted run from its ``last.pt``.

    The weights, the optimiser state and the scheduler state are loaded into ``model``,
    ``opt`` and ``sched``. A checkpoint that holds only the weights is also accepted: the
    learning-rate schedule is then advanced to the resumed epoch (``steps`` scheduler steps
    per epoch), AdamW starts with new moment estimates, and the best score is read from
    ``best.pt`` in the same directory if that file exists.

    Returns:
        ``(best, history, start)``: best score so far, the metric rows of the finished
        epochs (only the last row for a weights-only checkpoint), and the index of the next
        epoch.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    start = int(ck["epoch"]) + 1
    if "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        return float(ck["best"]), list(ck["history"]), start
    for _ in range(min(start * steps, sched.total_steps - 1)):
        sched.step()
    best_pt = Path(path).with_name("best.pt")
    best = float(torch.load(best_pt, map_location="cpu", weights_only=False)["metrics"].get("val_mae", np.inf)) \
        if best_pt.exists() else float("inf")
    return best, [ck["metrics"]], start


def write_log(path: Path, history: list) -> None:
    """Write the per-epoch metric rows to a CSV file; the columns are the sorted union of
    the keys of all rows."""
    with open(path, "w", newline="") as fh:
        keys = sorted({k for r in history for k in r})
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(history)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the training and return the exit status (0)."""
    ap = argparse.ArgumentParser(prog="chromapulse-train")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args(argv)
    train(load_train_config(a.config, a.set))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
