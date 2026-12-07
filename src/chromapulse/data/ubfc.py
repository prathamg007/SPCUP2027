"""Loader for the UBFC-rPPG dataset (Pattern Recognition Letters, 2019), both releases.

DATASET_2 ("realistic", 42 subjects)::

    <root>/subject1/vid.avi
    <root>/subject1/ground_truth.txt     three whitespace-separated rows: PPG, HR (bpm,
                                         from the device), time (s); one value per video frame

DATASET_1 ("simple", 8 clips)::

    <root>/<name>/vid.avi
    <root>/<name>/gtdump.xmp             comma-separated columns: time (ms), HR (bpm),
                                         SpO2 (%), PPG

The PPG of the pulse oximeter is stamped at the instants of the video frames (about 30 Hz),
so the reference shares the time origin of the video: t_ref = time - time[0], which matches
video timestamps that start at 0. The reference time stamps are irregular: the intervals
vary and a stamp is occasionally repeated. The stamps of the file are therefore used as
they are, with repeated stamps replaced by interpolation, and a nominal 30 Hz grid is
assumed only when they are unusable.

``load`` accepts a ``<root>`` that points at either release or at a folder that contains
both (for example ``DATASET_1`` and ``DATASET_2`` subfolders), and returns one ``Record``
per recording.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from ..reference import Reference
from ..types import Signal
from .base import Record

VIDEO_NAMES = ("vid.avi", "vid.mp4")


def _times(t_raw: np.ndarray, n: int, fs: float = 30.0, where: str = "") -> np.ndarray:
    """Reference times in seconds from the first sample, shape (n,).

    ``t_raw`` are the time stamps of the file in seconds. If they are not finite,
    not increasing or not ``n`` in number, a warning naming ``where`` is issued and the
    nominal grid ``arange(n) / fs`` is returned.
    """
    t = np.asarray(t_raw, np.float64)
    if t.size == n and n > 1 and np.all(np.isfinite(t)) and np.all(np.diff(t) >= 0):
        # The files occasionally repeat a stamp. Each repeated stamp is replaced by linear
        # interpolation over the sample index between the neighbouring distinct stamps.
        first = np.r_[True, np.diff(t) > 0]
        t = np.interp(np.arange(n), np.flatnonzero(first), t[first])
    if t.size == n and n > 1 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0):
        return t - t[0]
    warnings.warn(f"{where}: reference time column unusable (non-increasing or wrong length); "
                  f"assuming {fs:g} Hz")
    return np.arange(n) / fs


def read_ground_truth_txt(path: str | Path) -> Reference:
    """Read a DATASET_2 ``ground_truth.txt`` (three rows: PPG, HR in bpm, time in seconds).

    Returns a ``Reference`` with the PPG as the BVP signal and the HR series of the device.
    HR samples that are not finite or lie outside 20-250 bpm are marked invalid. A file
    without the time row is timed on the nominal 30 Hz grid.
    """
    rows = [r.split() for r in Path(path).read_text().strip().splitlines() if r.strip()]
    if len(rows) < 2:
        raise ValueError(f"{path}: expected 3 rows (PPG, HR, time), found {len(rows)}")
    ppg = np.array(rows[0], np.float64)
    hr = np.array(rows[1], np.float64) if len(rows) > 1 else None
    t_raw = np.array(rows[2], np.float64) if len(rows) > 2 else np.zeros(0)
    t = _times(t_raw, ppg.size, where=str(path))
    hr_sig = None
    if hr is not None and hr.size == ppg.size:
        ok = np.isfinite(hr) & (hr > 20) & (hr < 250)          # the device reports 0 before it locks
        hr_sig = Signal(t, hr, ok)
    return Reference(Signal(t, ppg), hr_sig)


def read_gtdump(path: str | Path) -> Reference:
    """Read a DATASET_1 ``gtdump.xmp`` (columns: time in ms, HR in bpm, SpO2 in %, PPG).

    Returns a ``Reference`` with the PPG as the BVP signal and the HR series of the device,
    with the same validity rule as ``read_ground_truth_txt``. The SpO2 column is not used.
    """
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.shape[1] < 4:
        raise ValueError(f"{path}: expected >= 4 columns (time_ms, HR, SpO2, PPG), got {data.shape[1]}")
    t = _times(data[:, 0] / 1000.0, data.shape[0], where=str(path))
    hr = data[:, 1]
    return Reference(Signal(t, data[:, 3]), Signal(t, hr, np.isfinite(hr) & (hr > 20) & (hr < 250)))


def _video(d: Path) -> Path | None:
    """The video file of a recording folder, or None if there is none."""
    for n in VIDEO_NAMES:
        if (d / n).exists():
            return d / n
    return None


def _frames(path: str):
    """Yield ``(t, frame)`` from the video file."""
    from ..io.video import VideoFileSource
    yield from VideoFileSource(path)


def load(root: str, **_) -> list[Record]:
    """Records of all UBFC-rPPG recordings under ``root``, in natural order of their paths.

    A recording is a folder with a reference file (``ground_truth.txt`` or ``gtdump.xmp``)
    and a video; a folder without a video is skipped with a warning. The record identifier
    is the folder name for DATASET_2 and ``d1_<folder name>`` for DATASET_1. The subject
    identifier is ``s<N>`` for a folder named ``subject<N>`` and the record identifier
    otherwise. The nominal frame rate is 30 fps; ``meta`` holds the release (``'1'`` or
    ``'2'``) and the path of the reference file.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"UBFC-rPPG root {root} not found")
    dirs = sorted({p.parent for pat in ("ground_truth.txt", "gtdump.xmp") for p in root.rglob(pat)},
                  key=lambda p: _natural(str(p)))
    records = []
    for d in dirs:
        vid = _video(d)
        if vid is None:
            warnings.warn(f"{d}: ground truth without a video, skipped")
            continue
        # The reference file present in the folder identifies the release.
        if (d / "ground_truth.txt").exists():
            release, gt, reader = "2", d / "ground_truth.txt", read_ground_truth_txt
        else:
            release, gt, reader = "1", d / "gtdump.xmp", read_gtdump
        rid = d.name if release == "2" else f"d1_{d.name}"
        m = re.search(r"subject\s*(\d+)", d.name, re.I)
        subject = f"s{int(m.group(1))}" if m else rid
        # Default arguments bind the paths of this iteration to the deferred readers.
        records.append(Record("ubfc", rid, subject, (lambda v=str(vid): _frames(v)),
                              (lambda g=gt, r=reader: r(g)), str(vid), 30.0,
                              {"release": release, "gt": str(gt)}))
    if not records:
        raise FileNotFoundError(f"no UBFC-rPPG recordings under {root} (expected "
                                "subject*/vid.avi + ground_truth.txt)")
    return records


def _natural(s: str):
    """Sort key that orders embedded numbers numerically (subject2 before subject10)."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]
