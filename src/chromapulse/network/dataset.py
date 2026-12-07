"""PyTorch dataset over the chunk directories written by ``network/chunks.py``.

The arrays of every variant directory are memory-mapped, so that the memory use does not
grow with the size of the training set. One item is a chunk of face crops, its standardised
reference blood volume pulse (BVP) and its reference heart rate (HR).

Augmentations (training only), all of which preserve the label:

- horizontal flip with probability 0.5 (the pulse does not depend on the orientation);
- a global gain drawn from [0.8, 1.25] and a white-balance tilt of +-5 % per colour channel
  (camera exposure and white balance; the input normalisation of the network removes most
  of this variation);
- a random temporal offset when the stored chunk is longer than the training length;
- optionally (``low_light_augment``, raw input only, off by default) a low-light simulation
  on the crops, for chunk sets that contain no low-light variants. It acts after the codec
  and after the crop resize and is therefore an approximation; the faithful alternative is a
  low-light chunk set (``ChunkConfig.force_low_light`` in ``network/chunks.py``), in which
  the light loss precedes the encoding as in the test conditions.

Temporal reversal and speed changes are not used, because they alter the pulse waveform or
the HR label.

Two input paths exist. By default ``ChunkDataset`` returns float32 crops and augments on the
CPU. With ``raw=True`` it returns the stored uint8 crops, and ``to_model_input`` converts and
augments a whole batch on the training device.

``root`` may be one chunk directory or a list of them (e.g. an unmasked and a masked set);
their index entries are pooled.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch.utils.data import Dataset

from .chunks import read_index


def _mm_out(a):
    """Replace a memory map by a ("mmap", file name) tuple for pickling.

    A memory map is pickled by value, i.e. with the content of the whole file. Data-loader
    workers that are started by spawning (the default on Windows) receive a pickled copy of
    the dataset, so they are given the file name and reopen the map (``_mm_in``).
    """
    return ("mmap", a.filename) if isinstance(a, np.memmap) else a


def _mm_in(a):
    """Inverse of ``_mm_out``: reopen the memory map named by a ("mmap", file name) tuple."""
    return np.load(a[1], mmap_mode="r") if isinstance(a, tuple) and a[:1] == ("mmap",) else a


class PackedCrops:
    """Crops of a variant directory stored in packed form.

    Instead of ``crops.npy`` the directory holds ``frames.npy``, an array of frames, and
    ``fidx.npy``, the frame indices of every chunk: chunk ``j`` is ``frames[fidx[j]]``.
    ``ChunkDataset`` uses this class for a variant directory without ``crops.npy``.
    """

    def __init__(self, d: Path):
        self.frames = np.load(d / "frames.npy", mmap_mode="r")
        self.fidx = np.load(d / "fidx.npy")

    def __getstate__(self):
        return {"frames": _mm_out(self.frames), "fidx": self.fidx}

    def __setstate__(self, s):
        self.frames, self.fidx = _mm_in(s["frames"]), s["fidx"]

    def __len__(self) -> int:
        return len(self.fidx)

    def __getitem__(self, j: int) -> np.ndarray:
        return self.frames[self.fidx[j]]


class ChunkDataset(Dataset):
    """Chunks of one split from one or several chunk directories.

    Args:
        root: a chunk directory (it contains ``index*.jsonl``) or a sequence of distinct
            chunk directories.
        split: ``"train"`` or ``"val"``; only index entries of this split are used.
        length: frames per returned chunk; ``None`` returns the stored length. A longer
            stored chunk is cut to ``length`` frames (random offset when ``augment`` is set,
            otherwise from its start) and its label is standardised again.
        augment: apply the training augmentations.
        max_severity: variants with a higher severity level are excluded.
        seed: seed of the random generator of the augmentations.
        raw: return the stored uint8 crops in (L, S, S, 3) layout without flip and gain;
            these are then applied by ``to_model_input`` on the device.

    An item is the tuple ``(x, y, hr)``: ``x`` float32 (3, L, S, S) crops in 0-255 (uint8
    (L, S, S, 3) with ``raw``), ``y`` float32 (L,) reference BVP with zero mean and unit
    standard deviation, and ``hr`` the reference HR of the stored chunk in bpm (float32
    scalar).
    """

    def __init__(self, root: str | Path | Sequence[str | Path], split: str, length: int | None = None,
                 augment: bool = False, max_severity: int = 4, seed: int = 0,
                 raw: bool = False):
        roots = [Path(r) for r in ([root] if isinstance(root, (str, Path)) else root)]
        if not roots or len(set(roots)) != len(roots):
            raise ValueError(f"chunk directories must be given once each: {root}")
        self.roots = roots
        self.root = roots[0]
        self.entries, dirs = [], []
        for r in roots:
            for e in read_index(r):
                if e["split"] == split and e["n_chunks"] > 0 and e["severity"] <= max_severity:
                    self.entries.append(e)
                    # the index may hold Windows path separators; convert to the local form
                    dirs.append(r / PureWindowsPath(e["dir"]).as_posix())
        self.augment = augment
        self.raw = raw
        self.length = length
        self.rng = np.random.default_rng(seed)
        # (variant index, chunk index within the variant) of every item
        self._items: list[tuple[int, int]] = []
        self._crops, self._labels, self._info = [], [], []
        for i, (e, d) in enumerate(zip(self.entries, dirs)):
            self._crops.append(np.load(d / "crops.npy", mmap_mode="r") if (d / "crops.npy").exists()
                               else PackedCrops(d))
            self._labels.append(np.load(d / "labels.npy", mmap_mode="r"))
            self._info.append(np.load(d / "info.npy"))
            self._items += [(i, j) for j in range(e["n_chunks"])]

    def __len__(self) -> int:
        return len(self._items)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_crops"] = [_mm_out(c) for c in self._crops]
        s["_labels"] = [_mm_out(c) for c in self._labels]
        return s

    def __setstate__(self, s):
        s["_crops"] = [_mm_in(c) for c in s["_crops"]]
        s["_labels"] = [_mm_in(c) for c in s["_labels"]]
        self.__dict__.update(s)

    def severity(self) -> np.ndarray:
        """Severity level of the variant of each chunk, in item order."""
        return np.array([self.entries[i]["severity"] for i, _ in self._items])

    def low_light(self) -> np.ndarray:
        """Per chunk: True if it belongs to a low-light chunk set
        (``ChunkConfig.force_low_light`` in ``network/chunks.py``)."""
        return np.array([bool(self.entries[i].get("low_light", False)) for i, _ in self._items])

    def label_hr(self) -> np.ndarray:
        """Reference HR in bpm of each chunk (column 1 of ``info.npy``)."""
        return np.array([self._info[i][j, 1] for i, j in self._items], np.float64)

    def label_waves(self) -> list[np.ndarray]:
        """Stored reference BVP of each chunk, float32 (stored chunk length,)."""
        return [np.asarray(self._labels[i][j], np.float32) for i, j in self._items]

    def subjects(self) -> list[str]:
        """Subject identifier of each chunk."""
        return [self.entries[i]["subject"] for i, _ in self._items]

    def __getitem__(self, k: int):
        i, j = self._items[k]
        if self.raw:
            return self._raw_item(i, j)
        c = np.asarray(self._crops[i][j], np.float32)          # (L, S, S, 3)
        y = np.asarray(self._labels[i][j], np.float32)
        hr = float(self._info[i][j, 1])
        L = self.length or c.shape[0]
        if c.shape[0] > L:
            s = int(self.rng.integers(0, c.shape[0] - L + 1)) if self.augment else 0
            c, y = c[s:s + L], y[s:s + L]
            y = (y - y.mean()) / (y.std() + 1e-8)
        if self.augment:
            if self.rng.uniform() < 0.5:
                c = c[:, :, ::-1]                              # mirror along the width axis
            # global gain times a per-channel white-balance factor
            gain = self.rng.uniform(0.8, 1.25) * (1 + self.rng.uniform(-0.05, 0.05, 3))
            c = np.clip(c * gain.astype(np.float32), 0, 255)
        x = torch.from_numpy(np.ascontiguousarray(c.transpose(3, 0, 1, 2)))   # (3, L, S, S)
        return x, torch.from_numpy(np.ascontiguousarray(y)), torch.tensor(hr, dtype=torch.float32)

    def _raw_item(self, i: int, j: int):
        """Item for ``raw=True``: the crops as stored, uint8 (L, S, S, 3).

        uint8 crops take a quarter of the memory of float32 crops in the loader. The temporal
        offset is drawn here; flip and gain are applied by ``to_model_input`` on the device.
        """
        c = np.asarray(self._crops[i][j])
        y = np.asarray(self._labels[i][j], np.float32)
        hr = float(self._info[i][j, 1])
        L = self.length or c.shape[0]
        if c.shape[0] > L:
            s = int(self.rng.integers(0, c.shape[0] - L + 1)) if self.augment else 0
            c, y = c[s:s + L], y[s:s + L]
            y = (y - y.mean()) / (y.std() + 1e-8)
        return (torch.from_numpy(np.ascontiguousarray(c)), torch.from_numpy(np.ascontiguousarray(y)),
                torch.tensor(hr, dtype=torch.float32))


def to_model_input(c: torch.Tensor, augment: bool, gen: torch.Generator | None = None,
                   low_light_p: float = 0.0, low_light_rules_p: float = 0.3,
                   low_light_gen: torch.Generator | None = None) -> torch.Tensor:
    """Convert a batch of raw crops to the network input, with augmentation on the device.

    Args:
        c: (B, L, S, S, 3) uint8 crops on the training device.
        augment: apply the random horizontal flip and the gain / white-balance tilt, with
            the same distributions as ``ChunkDataset`` uses on the CPU.
        gen: generator of the flip and gain draws. The numbers are drawn on the device of
            the generator (the CPU without one) and then moved to the device of ``c``.
        low_light_p: probability per chunk of ``low_light_augment``, applied before flip and
            gain. At 0 the low-light generator is not used.
        low_light_rules_p: see ``low_light_augment``.
        low_light_gen: generator of the low-light draws; it must be on the device of ``c``.

    Returns:
        (B, 3, L, S, S) float32 in 0-255.
    """
    x = c.float()
    if augment and low_light_p > 0:
        x = low_light_augment(x, low_light_p, low_light_rules_p, low_light_gen)
    if augment:
        B, dev = x.shape[0], x.device
        u = torch.rand(B, generator=gen, device=gen.device if gen is not None else "cpu").to(dev)
        flip = u < 0.5
        if flip.any():
            x[flip] = x[flip].flip(3)                                   # axis 3 is the width
        g = torch.rand(B, 1, generator=gen, device=gen.device if gen is not None else "cpu").to(dev)
        tilt = torch.rand(B, 3, generator=gen, device=gen.device if gen is not None else "cpu").to(dev)
        # gain in [0.8, 1.25] times a per-channel factor in [0.95, 1.05]
        gain = (0.8 + 0.45 * g) * (1 + (tilt * 0.1 - 0.05))          # (B, 3)
        x = (x * gain[:, None, None, None, :]).clamp_(0, 255)
    return x.permute(0, 4, 1, 2, 3).contiguous()


# Parameters of the low-light augmentation.
LL_ATT = (0.06, 0.5)          # scene light factor, log-uniform (as chunks.LOW_LIGHT_ATT)
LL_AE = (0.4, 1.0)            # camera model: share of the light loss undone by gain
LL_SUB = (1, 9)               # source pixels averaged into one crop pixel (face 72-216 px wide)
LL_WELL_E = 4000.0            # electrons of a white pixel at normal light (as degrade.lowlight.low_light)
LL_READ_E = 4.0               # read noise in electrons (as degrade.lowlight.low_light)


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    """sRGB transfer function, encoded value in 0-1 -> linear light in 0-1."""
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    """Inverse sRGB transfer function, linear light in 0-1 -> encoded value in 0-1."""
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def low_light_augment(x: torch.Tensor, p: float, rules_p: float, gen: torch.Generator) -> torch.Tensor:
    """Simulate low light (constraint C1) on a batch of crops.

    Each chunk is processed with probability ``p`` and receives one light factor, drawn
    log-uniformly from ``LL_ATT``, for all of its frames, because the scene light does not
    change within a chunk of 10 s.

    A crop pixel is treated as the mean of n source pixels (n drawn per chunk from
    ``LL_SUB``, since the crop is a downscaled face). Every source pixel receives what
    ``degrade.lowlight`` applies to a frame pixel, and the n results are averaged:

    - camera model (probability 1 - ``rules_p``): conversion to linear light, Poisson shot
      noise on the electron count, Gaussian read noise, auto-exposure gain (the share of the
      light loss that it undoes is drawn from ``LL_AE``), sRGB encoding and rounding to 8
      bits;
    - recipe of the competition rules (probability ``rules_p``): the 8-bit value is scaled
      down and replaced by a Poisson draw with that mean, without gain.

    The noise is simulated on the source pixels because the sRGB curve is steep at low
    levels: noise of the averaged pixel alone would underestimate the noise there.

    Args:
        x: (B, L, S, S, 3) float crops in 0-255.
        p: probability per chunk of applying the simulation.
        rules_p: probability, per processed chunk, of the recipe of the competition rules.
        gen: random generator on the device of ``x``.

    Returns:
        A tensor like ``x``; the processed chunks are rounded to whole levels, like the
        stored uint8 crops. ``x`` itself is returned when no chunk is selected.
    """
    B, dev = x.shape[0], x.device
    # one row of uniform numbers per chunk: apply?, light factor, recipe, gain share, n
    u = torch.rand(B, 5, generator=gen, device=dev)
    on = u[:, 0] < p
    if not bool(on.any()):
        return x
    idx = torch.nonzero(on).flatten()
    xs, uu = x[idx], u[idx]
    shape = (-1,) + (1,) * (x.dim() - 1)
    lo, hi = np.log(LL_ATT[0]), np.log(LL_ATT[1])
    att = torch.exp(lo + (hi - lo) * uu[:, 1]).view(shape)
    rules = (uu[:, 2] < rules_p).view(shape)
    ae = (LL_AE[0] + (LL_AE[1] - LL_AE[0]) * uu[:, 3]).view(shape)
    # integer number of source pixels per crop pixel, uniform on LL_SUB[0] ... LL_SUB[1]
    n = torch.floor(LL_SUB[0] + (LL_SUB[1] - LL_SUB[0] + 1) * uu[:, 4]).clamp_(max=LL_SUB[1])
    gain = att ** (-ae)
    e_mean = _srgb_to_linear(xs / 255.0) * att * LL_WELL_E          # camera model: mean electrons
    dim = torch.round(xs * att)                                         # rules: mean 8-bit count
    acc = torch.zeros_like(xs)
    for k in range(int(n.max())):
        use = (n > k).view(shape).to(xs.dtype)                          # chunks with n > k
        shot = torch.poisson(torch.where(rules, dim, e_mean), generator=gen)
        read = torch.randn(xs.shape, generator=gen, device=dev) * LL_READ_E
        cam = torch.round(_linear_to_srgb((shot + read) / LL_WELL_E * gain) * 255.0)
        rul = shot.clamp(0, 255)
        acc += use * torch.where(rules, rul, cam)
    out = (acc / n.view(shape)).round_().clamp_(0, 255)
    x = x.clone()
    x[idx] = out
    return x
