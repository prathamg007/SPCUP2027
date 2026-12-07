"""Frozen evaluation test sets with a SHA-256 manifest.

All methods are compared on the same encoded files. A test set is generated once from a
list of recordings and a list of named conditions, and is then frozen: the manifest
records, for every (recording, condition) pair, the SHA-256 hash of the video file, the
degradation specification and its random seed, and ``build_testset`` refuses to overwrite
an existing manifest. Repeating a degradation does not give bit-identical files across
versions of the H.264 encoder, so identical conditions are guaranteed only by identical
files; ``verify`` re-computes the hashes.

Each condition name in ``CONDITIONS`` maps to a ``DegradeSpec`` (``degrade/apply.py``). The
labels C1 to C7 refer to the competition constraints: C1 low light, C4 low resolution,
C5 low bandwidth, C6 ageing skin, C7 masks. Unless the table states otherwise, a condition
keeps the frame rate and the frame size of the source and is encoded with H.264 at a
constant rate factor (CRF) of 18; "lossless" is H.264 with CRF 0. "320x240" scales the
frame to fit within 320x240 pixels with the aspect ratio kept, by area averaging unless
bicubic interpolation is stated. "Low light" attenuates the scene light by 50/300 (300 lux
reduced to 50 lux).

=============  ==========================================================================
Condition      Degradation
=============  ==========================================================================
``clean``      The original recording file, not re-encoded. A recording that is not
               stored as one video file is encoded at CRF 18.
``fps10``      10 fps. Frame-rate part of C5.
``c5_full``    10 fps with H.264 capped at 500 kbit/s. C5 as specified.
``c4``         320x240. C4 with CRF 18 compression.
``c7``         Drawn surgical mask. C7 with CRF 18 compression.
``combined``   Surgical mask, 10 fps, 500 kbit/s, 320x240. C4, C5 and C7 together.
``size_80``    10 fps, 500 kbit/s, 320x240, with the scene shrunk so that the face is 80
               pixels wide in the output frame (larger camera distance). A face that is
               already narrower is not enlarged.
``size_50``    As ``size_80`` with a face width of 50 pixels.
``size_32``    As ``size_80`` with a face width of 32 pixels.
``size_20``    As ``size_80`` with a face width of 20 pixels.
``c4_spec``    320x240 by bicubic interpolation, lossless. C4 without compression loss.
``c1``         Low light by the camera model (linear-light attenuation, shot and read
               noise, partial auto-exposure gain). C1 with CRF 18 compression.
``c1_c5``      Low light by the camera model, 10 fps, 500 kbit/s. C1 and C5 together.
``fps10_ll``   10 fps, lossless. Control for ``c7_ll``, ``c1_rules`` and ``c6_synth``.
``c7_ll``      Drawn surgical mask, 10 fps, lossless. C7 without compression loss.
``crf18``      Re-encoding at CRF 18 only. Control for ``c4``, ``c7`` and ``c1``.
``c1_rules``   Low-light simulation suggested in the competition document (pixel values
               scaled by 1/6, then Poisson noise), 10 fps, lossless. C1.
``c6_synth``   Synthetic ageing of the skin at full strength (wrinkles, texture,
               desaturation, spots), 10 fps, lossless. C6.
=============  ==========================================================================

The lossless conditions separate the effect of a constraint from the effect of the codec:
the error difference between ``c7`` and ``crf18``, or between ``c7_ll`` and ``fps10_ll``,
is the cost of the mask alone, and the difference between ``c6_synth`` and ``fps10_ll`` is
the cost of the synthetic ageing alone. ``CORE`` lists the conditions built by default.

Each entry also stores the reference (blood volume pulse (BVP) and/or the heart rate (HR)
reported by the device) in a ``.ref.npz`` file inside the set, so that a frozen set is
self-contained and the evaluation does not read the source dataset again.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Callable, Iterable

import numpy as np

from ..data.base import Record, file_sha256, stable_seed
from ..degrade.apply import DegradeSpec, degrade_to_file
from ..reference import Reference
from ..types import Signal

MANIFEST = "manifest.json"
FORMAT_VERSION = 1

# C4 and C5 together: 10 fps, 500 kbit/s and a frame of at most 320x240 pixels.
_DEPLOY = dict(fps=10.0, kbps=500.0, max_res=(320, 240))

# Condition name -> degradation specification; None stands for the original recording.
# The module docstring describes every condition.
CONDITIONS: dict[str, DegradeSpec | None] = {
    "clean": None,
    "fps10": DegradeSpec(fps=10.0),
    "c5_full": DegradeSpec(fps=10.0, kbps=500.0),
    "c4": DegradeSpec(max_res=(320, 240)),
    "c7": DegradeSpec(mask="surgical"),
    "combined": DegradeSpec(mask="surgical", **_DEPLOY),
    **{f"size_{n}": DegradeSpec(face_px=float(n), **_DEPLOY) for n in (80, 50, 32, 20)},
    "c4_spec": DegradeSpec(max_res=(320, 240), res_method="bicubic", crf=0.0),
    "c1": DegradeSpec(lux_factor=50.0 / 300.0),
    "c1_c5": DegradeSpec(lux_factor=50.0 / 300.0, fps=10.0, kbps=500.0),
    "fps10_ll": DegradeSpec(fps=10.0, crf=0.0),
    "c7_ll": DegradeSpec(mask="surgical", fps=10.0, crf=0.0),
    "crf18": DegradeSpec(),
    "c1_rules": DegradeSpec(lux_factor=50.0 / 300.0, lux_model="rules_poisson", fps=10.0, crf=0.0),
    "c6_synth": DegradeSpec(aging=1.0, fps=10.0, crf=0.0),
}
# Conditions built when none are named.
CORE = ("clean", "fps10", "c5_full", "c4", "c7", "combined")


@dataclass
class Entry:
    """One (recording, condition) pair of a frozen test set, as stored in the manifest."""

    key: str                 # "<dataset>/<record_id>"
    dataset: str
    record_id: str
    subject_id: str
    condition: str           # name in CONDITIONS
    video: str               # path relative to the test-set root (absolute for an original
                             # recording that lies outside the set)
    sha256: str              # SHA-256 hash of the video file
    reference: str           # relative path of the .ref.npz
    t0: float                # source-clock time of the first frame of the video (s)
    seed: int                # seed of the random parts of the degradation
    spec: dict | None        # fields of the DegradeSpec; None for an original recording
    meta: dict = field(default_factory=dict)   # summary of the degradation (see _summary)


def save_reference(ref: Reference, path: Path) -> None:
    """Write a reference to a compressed ``.npz`` file.

    The BVP and the device HR series are each stored as time stamps, values and validity
    flags. Raises ValueError when the reference holds neither.
    """
    arrays = {}
    if ref.bvp is not None:
        arrays.update(bvp_t=ref.bvp.t, bvp_x=ref.bvp.x, bvp_valid=ref.bvp.valid)
    if ref.hr is not None:
        arrays.update(hr_t=ref.hr.t, hr_x=ref.hr.x, hr_valid=ref.hr.valid)
    if not arrays:
        raise ValueError("reference has neither BVP nor HR")
    np.savez_compressed(path, **arrays)


def load_reference(path: str | Path) -> Reference:
    """Read a reference written by ``save_reference``."""
    z = np.load(path, allow_pickle=False)
    bvp = Signal(z["bvp_t"], z["bvp_x"], z["bvp_valid"]) if "bvp_t" in z else None
    hr = Signal(z["hr_t"], z["hr_x"], z["hr_valid"]) if "hr_t" in z else None
    return Reference(bvp, hr)


def _rel(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root``, or its absolute form when it lies outside."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def build_testset(records: Iterable[Record], root: str | Path,
                  conditions: Iterable[str] = CORE,
                  landmarker_factory: Callable[[], object] | None = None,
                  overwrite: bool = False, log: Callable[[str], None] = print,
                  copy_originals: bool = False) -> list[Entry]:
    """Generate every (record, condition) file under ``root`` and write the manifest.

    Args:
        records: recordings to include.
        root: directory of the test set. Videos are written to
            ``<root>/<condition>/<dataset>/`` and references to ``<root>/references/<dataset>/``.
        conditions: names in ``CONDITIONS``.
        landmarker_factory: returns a new ``FaceLandmarker`` in video mode. One is created
            per clip, because video mode requires monotonically increasing time stamps.
            It is required for the conditions that need face landmarks (mask, face size,
            ageing).
        overwrite: allow an existing manifest to be replaced.
        log: receives one line per generated entry.
        copy_originals: copy the original recording of ``clean`` into
            ``<root>/clean/<dataset>/`` instead of referring to it by its absolute path,
            so that the set is self-contained.

    Returns:
        The manifest entries, in order of record and condition.

    The seed of each degradation is derived from the record key and the condition name, so
    it does not depend on the order or the number of records.
    """
    root = Path(root)
    man = root / MANIFEST
    if man.exists() and not overwrite:
        raise FileExistsError(f"{man} exists; the test set is frozen (pass overwrite=True "
                              "only if you mean to invalidate every earlier result)")
    conditions = list(conditions)
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown condition(s) {sorted(unknown)}")
    root.mkdir(parents=True, exist_ok=True)
    entries: list[Entry] = []
    for rec in records:
        ref_dir = root / "references" / rec.dataset
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_path = ref_dir / f"{rec.record_id}.ref.npz"
        save_reference(rec.reference(), ref_path)
        for cond in conditions:
            seed = stable_seed(rec.key, cond)
            spec = CONDITIONS[cond]
            if spec is None and rec.video_path is not None:
                # Original recording: the file is used as it is, without re-encoding.
                video = Path(rec.video_path)
                if copy_originals:
                    dest = root / cond / rec.dataset / video.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(video, dest)
                    video = dest
                meta, t0, spec_d = {"original": True}, 0.0, None
                scale = _clock_scale(rec, video)
                if scale != 1.0:
                    meta["time_scale"] = scale
            else:
                # A clean recording without a single video file is encoded with the default
                # specification (source frame rate and size, CRF 18).
                spec = spec or DegradeSpec()
                spec = DegradeSpec(**{**asdict(spec), "seed": seed})
                out = root / cond / rec.dataset / f"{rec.record_id}.mp4"
                out.parent.mkdir(parents=True, exist_ok=True)
                lm = None
                if spec.needs_landmarks():
                    if landmarker_factory is None:
                        raise ValueError(f"condition {cond} needs a landmarker_factory")
                    lm = landmarker_factory()
                try:
                    meta = degrade_to_file(rec.frames(), spec, out, landmarker=lm,
                                           src_fps=rec.fps_nominal)
                finally:
                    if lm is not None and hasattr(lm, "close"):
                        lm.close()
                video, t0, spec_d = out, float(meta["t0"]), asdict(spec)
            e = Entry(rec.key, rec.dataset, rec.record_id, rec.subject_id, cond,
                      _rel(video, root), file_sha256(video), _rel(ref_path, root), t0, seed,
                      spec_d, _summary(meta))
            entries.append(e)
            log(f"[testset] {cond:10s} {rec.key}  {e.meta}")
    write_manifest(root, entries)
    return entries


def merge_testsets(parts: Iterable[str | Path], root: str | Path,
                   log: Callable[[str], None] = print) -> list[Entry]:
    """Merge several part sets, built in parallel on disjoint records, into one frozen set.

    The files of ``parts`` are moved under ``root`` and one manifest is written. Each file
    keeps its path relative to the root of its part, so a part must not refer to files
    outside itself by absolute path (build the parts with ``copy_originals``). The hashes
    are verified after the move. Raises FileExistsError when ``root`` already holds a
    manifest or two parts hold the same file, and ValueError when two parts hold the same
    (recording, condition) pair.
    """
    root = Path(root)
    if (root / MANIFEST).exists():
        raise FileExistsError(f"{root / MANIFEST} exists; the test set is frozen")
    entries: list[Entry] = []
    seen: set[tuple[str, str]] = set()
    for part in map(Path, parts):
        part_entries = load_manifest(part)
        for e in part_entries:
            if (e.key, e.condition) in seen:
                raise ValueError(f"{e.key} {e.condition} is in more than one part")
            seen.add((e.key, e.condition))
            for rel in (e.video, e.reference):
                if Path(rel).is_absolute():
                    raise ValueError(f"{part}: {rel} lies outside the part; build with copy_originals")
        for f in sorted(part.rglob("*")):
            if f.is_file() and f.name != MANIFEST:
                d = root / f.relative_to(part)
                if d.exists():
                    raise FileExistsError(f"{d} is in more than one part")
                d.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), d)
        entries += part_entries
        log(f"[testset] merged {part}: {len(part_entries)} entries")
    entries.sort(key=lambda e: e.key)              # stable sort: conditions keep their build order
    write_manifest(root, entries)
    bad = verify(root)
    if bad:
        raise RuntimeError(f"merged set fails verification: {bad[:5]}")
    return entries


def _clock_scale(rec: Record, video: Path, n: int = 30) -> float:
    """Return the factor from the frame times of the file to the source clock of the record.

    The factor is the ratio of the time spans of the first ``n`` frames as given by the
    dataset loader and as read from the file. It is 1.0 unless the loader re-times the
    frames, as the MCD loader does for files whose container header states a wrong frame
    rate. The evaluation runner applies the factor when it reads the original file.
    """
    from ..io.video import VideoFileSource
    t_rec = [t for _, (t, _f) in zip(range(n), rec.frames())]
    t_raw = [t for _, (t, _f) in zip(range(n), VideoFileSource(str(video)))]
    if len(t_rec) < 2 or len(t_raw) != len(t_rec) or t_raw[-1] <= t_raw[0]:
        return 1.0
    k = (t_rec[-1] - t_rec[0]) / (t_raw[-1] - t_raw[0])
    return 1.0 if abs(k - 1.0) < 1e-6 else float(k)


def _summary(meta: dict) -> dict:
    """Select the degradation metadata that is stored in the manifest entry, with the
    achieved bit rate of the encoder under ``kbps``."""
    keep = ("original", "time_scale", "n_frames", "fps_effective", "out_size", "face_px_out", "face_px_warning",
            "mask_coverage", "landmark_misses")
    out = {k: meta[k] for k in keep if k in meta}
    if "encode" in meta:
        out["kbps"] = meta["encode"].get("achieved_kbps")
    return out


def write_manifest(root: Path, entries: list[Entry]) -> None:
    """Write the manifest of ``entries`` under ``root``. The file is written under a
    temporary name and renamed, so that an interrupted write leaves no partial manifest."""
    doc ={"format_version": FORMAT_VERSION, "entries": [asdict(e) for e in entries]}
    tmp = root / (MANIFEST + ".part")
    tmp.write_text(json.dumps(doc, indent=1, default=_json_default))
    os.replace(tmp, root / MANIFEST)


def _json_default(x):
    """Convert NumPy scalars, arrays and tuples to JSON-serialisable Python values."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (tuple, np.ndarray)):
        return list(x)
    raise TypeError(type(x))


def load_manifest(root: str | Path) -> list[Entry]:
    """Read the manifest under ``root``; raises ValueError for an unsupported format version."""
    doc = json.loads((Path(root) / MANIFEST).read_text())
    if doc.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported test-set format {doc.get('format_version')}")
    return [Entry(**e) for e in doc["entries"]]


def resolve(root: str | Path, rel: str) -> Path:
    """Return the path of a manifest entry ``rel``: itself when absolute, otherwise under
    ``root``. Backslash separators of a manifest written on Windows are converted."""
    p = Path(PureWindowsPath(rel).as_posix()) if "\\" in rel else Path(rel)   # Windows path on a POSIX system
    return p if p.is_absolute() else Path(root) / p


def verify(root: str | Path) -> list[str]:
    """Check a frozen test set against its manifest.

    The hash of every video file is re-computed and the presence of every reference file
    is checked. Returns a list of problem descriptions, empty when the set is intact.
    """
    problems = []
    for e in load_manifest(root):
        p = resolve(root, e.video)
        if not p.exists():
            problems.append(f"missing {p}")
        elif file_sha256(p) != e.sha256:
            problems.append(f"hash mismatch {p}")
        if not resolve(root, e.reference).exists():
            problems.append(f"missing reference {e.reference}")
    return problems
