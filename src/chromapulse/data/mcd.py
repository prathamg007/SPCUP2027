"""Loader for the MCD-rPPG dataset (2025; distributed on Hugging Face).

The dataset holds 600 subjects x 2 states (before and after exercise) x 3 cameras, about
3 min per recording, 640x480 at 24-30 fps. Layout of the release::

    <root>/video/<id>_<camera>_<state>.avi       camera: FullHDwebcam (front, 30 fps),
                                                 USBVideo (left, 30 fps), IriunWebcam
                                                 (right, phone, 24 fps); MPEG-4 Part 2
    <root>/ppg_sync/<id>_<camera>_<state>.txt    PPG resampled to the frames of that video:
                                                 one row per frame, PPG in the first column
    <root>/ppg/<id>_<state>.PW                   raw 100 Hz PPG with wall-clock stamps (not used)
    <root>/meta/<id>_<camera>_<state>.txt        one wall-clock stamp per video frame

Reference timing. The reference is taken from ``ppg_sync``: row i belongs to frame i, so
its time is i / fps (the videos have a constant frame rate).

Correction of the nominal frame rate. The frame rate used for this timing is the rate at
which the frames were recorded, which is not always the nominal rate of the container: part
of the FullHDwebcam files state 24 fps in the header although the per-frame stamps in
``meta`` show about 30 fps. Timing by the header would stretch the video and the labels by
a factor of 1.25 and lower the HR of these recordings by 20 %. ``real_fps`` measures the
recorded rate from ``meta``; when it differs from the header by more than 3 %, it replaces
the header rate for the reference times, and the timestamps of the decoder are rescaled by
header rate / recorded rate.

The dataset-specific conventions are confined to ``parse_name`` (file name -> subject,
state, camera) and ``match_ppg`` (video -> PPG file).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from ..reference import Reference
from ..types import Signal
from .base import Record

_CAMERAS = ("fullhdwebcam", "usbvideo", "iriunwebcam")
# Nominal frame rate (Hz) of the files of each camera, stored as Record.fps_nominal. With a
# known source rate, degrade selects frames while it reads the video.
_FPS = {"fullhdwebcam": 29.9, "usbvideo": 30.0, "iriunwebcam": 24.0}


def parse_name(stem: str) -> dict:
    """Subject, state and camera from a file name without extension.

    The subject is the first run of three or more digits (the whole stem if there is
    none), the state is ``'before'``, ``'after'`` or ``''``, and the camera is one of the
    known camera names in lower case or, failing that, the last token of the name.
    """
    s = stem.lower()
    m = re.search(r"(\d{3,})", s)
    state = "before" if "before" in s else ("after" if "after" in s else "")
    cam = next((c for c in _CAMERAS if c in s), re.split(r"[_\-. ]+", s)[-1])
    return {"subject": m.group(1) if m else stem, "state": state, "camera": cam}


def match_ppg(video: Path) -> Path | None:
    """PPG file of a video: ``<stem>.txt`` or ``<stem>.csv`` in the sibling folder
    ``ppg_sync`` or, failing that, next to the video; None if there is none."""
    for d in (video.parent.parent / "ppg_sync", video.parent):
        for ext in (".txt", ".csv"):
            p = d / (video.stem + ext)
            if p.exists():
                return p
    return None


def read_ppg(path: str | Path) -> np.ndarray:
    """PPG samples (one per video frame) from the first column of a text file.

    Columns may be separated by commas, semicolons or white space; lines whose first field
    is not a number, such as a header, are skipped.
    """
    vals = []
    for line in Path(path).read_text().splitlines():
        tok = re.split(r"[,\s;]+", line.strip())
        if tok and tok[0]:
            try:
                vals.append(float(tok[0]))
            except ValueError:
                continue                 # header line
    return np.array(vals, np.float64)


def real_fps(video: Path) -> float | None:
    """Recorded frame rate (Hz) from the per-frame wall-clock stamps in ``meta/<stem>.txt``.

    The rate is (number of stamps - 1) / (last stamp - first stamp). Returns None if the
    file is missing or holds fewer than two usable stamps.
    """
    p = video.parent.parent / "meta" / (video.stem + ".txt")
    if not p.exists():
        return None
    # The second and third fields of each row are the date and the time of day of the frame.
    ts = [np.datetime64(" ".join(r.split()[1:3]).replace(" ", "T"))
          for r in p.read_text().splitlines() if len(r.split()) >= 3]
    if len(ts) < 2:
        return None
    span = (ts[-1] - ts[0]) / np.timedelta64(1, "us") / 1e6
    return (len(ts) - 1) / span if span > 0 else None


def _clock(video: Path) -> tuple[float, float]:
    """Time base of a recording: ``(fps, scale)``.

    ``fps`` is the rate with which the frames and the PPG rows are timed, and ``scale``
    the factor applied to the timestamps of the decoder. The header rate is kept, with
    ``scale`` = 1, unless the recorded rate of ``real_fps`` differs from it by more than
    3 %; in that case the recorded rate is returned with ``scale`` = header / recorded.
    """
    from ..io.video import probe
    hdr = probe(video).fps_nominal
    fr = real_fps(video)
    if fr is None or not np.isfinite(hdr) or hdr <= 0 or abs(fr / hdr - 1) <= 0.03:
        return hdr, 1.0
    return fr, hdr / fr


def _frames(path: str, scale: float = 1.0):
    """Yield ``(t, frame)`` from the video file with the timestamps multiplied by ``scale``."""
    from ..io.video import VideoFileSource
    for t, f in VideoFileSource(path):
        yield t * scale, f


def load(root: str, cameras: tuple[str, ...] | None = None, **_) -> list[Record]:
    """Records of all MCD-rPPG videos under ``root`` that have a PPG file.

    Args:
        root: root directory of the dataset; searched recursively for ``.avi`` and
            ``.mp4`` files.
        cameras: camera names in lower case (``'fullhdwebcam'``, ``'usbvideo'``,
            ``'iriunwebcam'``) to keep; None keeps all cameras.

    The record identifier is the file name without extension, the subject identifier the
    number in it, and ``meta`` the result of ``parse_name``. The reference holds the PPG
    as the BVP signal, timed at row index / fps with the corrected frame rate. Videos
    without a PPG file are counted and reported in one warning.
    """
    root = Path(root)
    vids = sorted([*root.rglob("*.avi"), *root.rglob("*.mp4")])
    if not vids:
        raise FileNotFoundError(f"no MCD-rPPG videos under {root} (.avi or .mp4 files)")
    recs, unmatched = [], 0
    for v in vids:
        ppg = match_ppg(v)
        if ppg is None:
            unmatched += 1
            continue
        info = parse_name(v.stem)
        if cameras and info["camera"] not in cameras:
            continue

        # The time base is determined when the reference or the frames are first requested,
        # so that listing the records does not probe every video file.
        def reference(p=ppg, v=v):
            x = read_ppg(p)
            return Reference(Signal(np.arange(x.size) / _clock(v)[0], x))
        recs.append(Record("mcd", v.stem, info["subject"],
                           (lambda v=v: _frames(str(v), _clock(v)[1])),
                           reference, str(v), _FPS.get(info["camera"]), info))
    if unmatched:
        warnings.warn(f"MCD-rPPG: {unmatched} of {len(vids)} videos have no matching PPG file "
                      "(see match_ppg in data/mcd.py)")
    if not recs:
        raise FileNotFoundError(f"MCD-rPPG: found {len(vids)} videos under {root} but no PPG "
                                "files matched; the layout differs from the assumed one; "
                                "adjust match_ppg/parse_name in data/mcd.py")
    return recs
