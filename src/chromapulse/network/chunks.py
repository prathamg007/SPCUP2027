"""Training chunks of the network branch.

The network is trained on the input that it receives at test time. The chunks are therefore
produced by the code path of the deployed system and not by a separate preprocessing
program:

    record -> degrade (frame rate, bitrate, resolution, mask, distance; H.264 encode) -> decode
           -> front end (10 Hz resampler, face tracker, 72x72 crops) -> crops + validity
    reference BVP -> anti-aliased resampling onto the crop time stamps -> labels

Each record is rendered in several *variants* with different degradations, seeded by record
and variant. A variant carries a severity level, which the curriculum sampler of the
training program uses:

    0  10 fps, CRF 18                       (frame rate only)
    1  10 fps, 700-1500 kbps                (mild compression)
    2  10 fps, 500 kbps, 320x240            (limits of C5 low bandwidth and C4 low resolution)
    3  level 2 + surgical or cloth mask (probability 0.5) + face shrunk to 24-80 px
    4  always masked (surgical, cloth or N95), 100-500 kbps, 320x240, face 24-80 px

Three options of ``ChunkConfig`` build further chunk sets on top of these levels. Each set is
written to its own chunk directory. The options draw their random values after the draws of
the level, and their variants have their own directory names and seeds, so the
specifications and seeds of the other sets do not depend on them.

Masked set (``force_mask``, C7 masks): a mask (surgical, cloth or N95; the height of its top
edge is varied per clip) is added to the degradation of every level, so that masks occur at
every level and not only at levels 3 and 4. Variant directories are named ``v<k>m`` and
seeded from ``"<k>m"``.

Low-light set (``force_low_light``, C1 low light): low light is applied in the scene before
the encoding, at the position where the degradation pipeline applies it for the test
conditions (after the resolution limit, before H.264), so that the codec receives the
sensor noise as it does at test time. The light factor is log-uniform in ``LOW_LIGHT_ATT``
(about 20-150 lux for a scene at 300 lux). 70 % of the variants use the camera model
(linear light, shot and read noise, auto-exposure compensation drawn from
``LOW_LIGHT_AE``) and 30 % the low-light simulation suggested in the competition document
(attenuation and Poisson noise without gain, so that the image stays dark). Directories
``v<k>l`` (``v<k>ml`` together with a mask).

Full-rate set (``full_rate``): every level above encodes at 10 fps, so that a
bitrate-limited stream has 10-150 kbit per frame (10-50 kbit at 320x240). A camera that
delivers 320x240 at its own frame rate (about 30 fps) at CRF 18 spends far fewer bits per
frame, a condition that the levels above do not contain. This set keeps the mask and
face-size draws of each level but encodes at the source frame rate with few bits per frame;
the front end resamples to 10 Hz as at test time:

    0  source fps, CRF 18, source resolution
    1  source fps, CRF 18, 320x240
    2  source fps, 100-300 kbps, 320x240
    3  mask and face-size draws of level 3, source fps, 100-300 kbps, 320x240
    4  mask and face-size draws of level 4, source fps, 60-200 kbps, 320x240

Directories ``v<k>r`` (``v<k>mlr`` etc. in combination).

``ChunkConfig.per_record`` limits the number of variants per record: each record takes only
some of the listed variants, rotating through the list by the position of the record in its
split. This spreads a small budget evenly over the levels.

Storage: one directory per record and variant, with arrays that can be memory-mapped:

    crops.npy   uint8 (n_chunks, L, 72, 72, 3)
    labels.npy  float32 (n_chunks, L), standardised per chunk
    info.npy    float32 (n_chunks, 4): start time (s), reference HR (bpm), valid fraction,
                face width (px)
    meta.json   record key, subject, split, variant, severity, specification, counts

``index.jsonl`` at the root lists every directory. It is appended to as records finish, so
that an interrupted run can resume; finished directories are skipped.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import Config
from ..data.base import Record, stable_seed
from ..degrade.apply import DegradeSpec, degrade_to_file
from ..resample import resample_signal
from ..signals.filters import bandpass
from ..signals.spectral import hr_from_signal

LEVELS = (0, 1, 2, 3, 4)
MASK_STYLES = ("surgical", "cloth", "n95")
# Lowering of the top edge of the mask (inter-ocular distances) per style: the ranges from
# which MaskStyle.sample draws and for which the lower-face coverage of at least 40 %
# required by C7 is tested. The value is drawn here so that it is recorded in the meta.json
# of each variant.
MASK_DROP = {"surgical": (0.05, 0.35), "cloth": (0.05, 0.4), "n95": (0.0, 0.15)}
LOW_LIGHT_ATT = (0.06, 0.5)        # scene light factor, drawn log-uniformly
LOW_LIGHT_AE = (0.4, 1.0)          # camera model: share of the light loss undone by gain
LOW_LIGHT_RULES_P = 0.3            # share that uses the simulation of the competition document


def sample_spec(level: int, rng: np.random.Generator, force_mask: bool = False,
                force_low_light: bool = False, full_rate: bool = False) -> DegradeSpec:
    """Draw the degradation of one variant at severity ``level``.

    The level is drawn first (``_level_spec``); the options then modify the result in a
    fixed order, each with draws that follow all earlier ones. A specification without an
    option is therefore the same whether or not other sets are built.

    Args:
        level: severity level, one of ``LEVELS``.
        rng: random generator of the variant.
        force_mask: add a mask (style from ``MASK_STYLES``, top-edge lowering from
            ``MASK_DROP``) to the degradation of the level.
        force_low_light: add low light (drawn after the mask).
        full_rate: encode at the source frame rate with few bits per frame (drawn last;
            see the module docstring).
    """
    spec = _level_spec(level, rng)
    if force_mask:
        kind = str(rng.choice(MASK_STYLES))
        drop = float(rng.uniform(*MASK_DROP[kind]))
        spec = replace(spec, mask=kind, mask_drop=drop)
    if force_low_light:
        lo, hi = np.log(LOW_LIGHT_ATT[0]), np.log(LOW_LIGHT_ATT[1])
        att = float(np.exp(rng.uniform(lo, hi)))
        if rng.uniform() < LOW_LIGHT_RULES_P:
            spec = replace(spec, lux_factor=att, lux_model="rules_poisson")
        else:
            spec = replace(spec, lux_factor=att, lux_model="camera",
                           ae_compensation=float(rng.uniform(*LOW_LIGHT_AE)))
    if full_rate:
        spec = _full_rate(spec, level, rng)
    return spec


def _full_rate(spec: DegradeSpec, level: int, rng: np.random.Generator) -> DegradeSpec:
    """Full-rate version of a level specification (table in the module docstring).

    The frame-rate reduction is removed. Level 0 keeps the source resolution and constant
    quality; levels 1-4 are limited to 320x240, level 1 at constant quality and levels 2-4
    at a bitrate drawn from 100-300 kbps (60-200 kbps at level 4).
    """
    if level == 0:
        return replace(spec, fps=None, fps_phase=0.0)
    kbps = None
    if level >= 2:
        kbps = float(rng.uniform(60, 200) if level == 4 else rng.uniform(100, 300))
    return replace(spec, fps=None, fps_phase=0.0, max_res=(320, 240), kbps=kbps)


def _level_spec(level: int, rng: np.random.Generator) -> DegradeSpec:
    """Degradation of a severity level (table in the module docstring).

    Every level reduces the frame rate to 10 fps with a random phase of the camera clock.
    """
    phase = float(rng.uniform(0, 1))
    if level == 0:
        return DegradeSpec(fps=10.0, fps_phase=phase)
    if level == 1:
        return DegradeSpec(fps=10.0, fps_phase=phase, kbps=float(rng.uniform(700, 1500)))
    if level == 2:
        return DegradeSpec(fps=10.0, fps_phase=phase, kbps=500.0, max_res=(320, 240))
    if level == 3:
        mask = str(rng.choice(["surgical", "cloth"])) if rng.uniform() < 0.5 else None
        return DegradeSpec(fps=10.0, fps_phase=phase, kbps=500.0, max_res=(320, 240), mask=mask,
                           face_px=float(rng.uniform(24, 80)))
    if level == 4:
        return DegradeSpec(fps=10.0, fps_phase=phase, kbps=float(rng.uniform(100, 500)),
                           max_res=(320, 240), mask=str(rng.choice(["surgical", "cloth", "n95"])),
                           face_px=float(rng.uniform(24, 80)))
    raise ValueError(f"unknown severity level {level}")


@dataclass
class ChunkConfig:
    """Options of chunk generation."""

    length: int = 100                  # frames per chunk (10 s at 10 Hz)
    hop: int = 50                      # frames between the starts of consecutive chunks
    min_valid_frac: float = 0.95       # minimum fraction of frames with a tracked face
    variants: tuple[int, ...] = (0, 1, 2, 3, 3, 4)    # severity level of each variant made per record
    force_mask: bool = False           # masked set: every variant gets a mask on top of its level
    force_low_light: bool = False      # low-light set: every variant gets low light on top (C1)
    full_rate: bool = False            # full-rate set: source frame rate, few bits per frame
    per_record: int = 0                # variants made per record, rotating over the list (0 = all)
    spill: bool = True                 # the degradation keeps its frames in a temporary file on disk

    def variant_ids(self, pos: int) -> list[int]:
        """Indices into ``variants`` made for the record at position ``pos`` of its split."""
        K, n = len(self.variants), self.per_record
        if n <= 0 or n >= K:
            return list(range(K))
        return [(pos * n + j) % K for j in range(n)]

    def variant_name(self, k: int) -> str:
        """Name of variant ``k``: its index followed by ``m`` (masked set), ``l`` (low-light
        set) and ``r`` (full-rate set) as applicable. The variant directory is ``v<name>``
        and the name enters the seed of the variant."""
        return (f"{k}{'m' if self.force_mask else ''}{'l' if self.force_low_light else ''}"
                f"{'r' if self.full_rate else ''}")


def make_chunks(crops: np.ndarray, valid: np.ndarray, t: np.ndarray, label: np.ndarray,
                label_ok: np.ndarray, face_px: np.ndarray, fs: float, ccfg: ChunkConfig,
                f_lo: float = 0.7, f_hi: float = 3.0):
    """Cut aligned crops and labels into chunks.

    A chunk starts every ``ccfg.hop`` frames. It is kept if at least ``ccfg.min_valid_frac``
    of its frames are valid, every label sample is usable and the filtered label is not
    constant. The label of a chunk is band-pass filtered (from max(0.5, ``f_lo`` - 0.2) Hz
    to min(0.45 x ``fs``, ``f_hi`` + 0.5) Hz) and standardised; its HR is the spectral peak
    of the filtered label in [``f_lo``, ``f_hi``].

    Args:
        crops: (N, S, S, 3) face crops on the analysis grid.
        valid: (N,) bool, a face was tracked in the frame.
        t: (N,) time stamps in seconds.
        label: (N,) reference BVP on the same grid.
        label_ok: (N,) bool, the label sample is usable.
        face_px: (N,) face width in pixels.
        fs: sampling rate of the grid in Hz.
        ccfg: chunk length, hop and validity limit.
        f_lo, f_hi: HR band in Hz.

    Returns:
        ``(crops, labels, info)``: uint8 (n, L, S, S, 3), float32 (n, L) and float32 (n, 4)
        with the columns start time, reference HR (bpm), valid fraction and median face
        width (px).
    """
    L, hop = ccfg.length, ccfg.hop
    out_c, out_l, out_i = [], [], []
    for s in range(0, len(t) - L + 1, hop):
        sl = slice(s, s + L)
        v = valid[sl]
        if v.mean() < ccfg.min_valid_frac or not label_ok[sl].all():
            continue
        c = crops[sl].copy()
        # An invalid frame (brief loss of the face) repeats the previous valid crop, which
        # gives a zero temporal difference at the input of the network.
        idx = np.flatnonzero(v)
        fill = idx[np.clip(np.searchsorted(idx, np.arange(L), side="right") - 1, 0, None)]
        c = c[fill]
        y = label[sl].astype(np.float64)
        y = bandpass(y - y.mean(), fs, max(0.5, f_lo - 0.2), min(0.45 * fs, f_hi + 0.5))
        sd = y.std()
        if not np.isfinite(sd) or sd < 1e-9:
            continue
        hr = hr_from_signal(y, fs, f_lo, f_hi)
        out_c.append(np.clip(np.round(c), 0, 255).astype(np.uint8))
        out_l.append(((y - y.mean()) / sd).astype(np.float32))
        out_i.append([t[s], hr, v.mean(), float(np.nanmedian(face_px[sl]))])
    if not out_c:
        S = crops.shape[1]
        return (np.zeros((0, L, S, S, 3), np.uint8), np.zeros((0, L), np.float32),
                np.zeros((0, 4), np.float32))
    return np.stack(out_c), np.stack(out_l), np.asarray(out_i, np.float32)


def labels_on_grid(rec_ref, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample the reference BVP of a record onto the time stamps ``t`` with anti-aliasing.

    Returns:
        ``(x, ok)``: the resampled BVP (0 where undefined) and a bool array that is False
        where the reference has a gap, is not finite or is flagged invalid.
    """
    if rec_ref.bvp is None:
        raise ValueError("network branch training needs a reference BVP")
    x, ok = resample_signal(rec_ref.bvp.t, rec_ref.bvp.x, t)
    ok &= np.isfinite(x)
    if not rec_ref.bvp.valid.all():
        # The low-pass filter of the resampling spreads an invalid stretch over its
        # neighbours; every sample that it reaches is excluded.
        vm, _ = resample_signal(rec_ref.bvp.t, rec_ref.bvp.valid.astype(float), t)
        ok &= np.nan_to_num(vm) > 0.99
    return np.nan_to_num(x), ok


def process_record(rec: Record, split: str, root: Path, cfg: Config, ccfg: ChunkConfig,
                   landmarker_video: Callable, landmarker_image: Callable,
                   detector: Callable | None = None, log: Callable[[str], None] = print,
                   pos: int = 0) -> list[dict]:
    """Make the chunk variants of one record.

    For each variant the record is degraded and encoded to a temporary file, decoded, passed
    through the front end and cut into chunks, which are written to
    ``root/<dataset>/<record>/v<name>``. A variant whose ``meta.json`` exists is not
    processed again. The seed of a variant is derived from the record key and the variant
    name.

    Args:
        rec: the record (frames and reference).
        split: name of the split, stored with the variant.
        root: chunk directory.
        cfg: configuration of the front end and the HR band.
        ccfg: chunk options.
        landmarker_video, landmarker_image: factories of the face landmarker for the
            degradation (video mode) and for the front end (image mode); each instance is
            closed after use.
        detector: optional factory of the face detector of the front end.
        log: receives one progress line per variant.
        pos: position of the record in its split (selects its variants, see
            ``ChunkConfig.variant_ids``).

    Returns:
        The ``meta.json`` content of every variant of the record that was made or was
        already present; a variant that could not be rendered is omitted.
    """
    from ..io.video import VideoFileSource
    from ..pipeline.frontend import run_frontend
    entries = []
    ref = rec.reference()
    for k in ccfg.variant_ids(pos):
        level, name = ccfg.variants[k], ccfg.variant_name(k)
        out = root / rec.dataset / rec.record_id / f"v{name}"
        if (out / "meta.json").exists():
            entries.append(json.loads((out / "meta.json").read_text()))
            continue
        seed = stable_seed(rec.key, "chunks", name)
        spec = sample_spec(level, np.random.default_rng(seed), ccfg.force_mask, ccfg.force_low_light,
                           ccfg.full_rate)
        spec = DegradeSpec(**{**asdict(spec), "seed": seed})
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "v.mp4"
            lm = landmarker_video() if spec.needs_landmarks() else None
            try:
                meta = degrade_to_file(rec.frames(), spec, vid, landmarker=lm, src_fps=rec.fps_nominal,
                                       spill_dir=td if ccfg.spill else None)
            except ValueError as e:              # e.g. no face found for a specification with a mask
                log(f"[chunks] {rec.key} v{name}: skipped ({e})")
                continue
            finally:
                if lm is not None:
                    lm.close()
            # capture time of the first encoded frame: restores the time base of the record,
            # on which the reference is defined
            t0 = float(meta["t0"])
            lmi = landmarker_image()
            det = detector() if detector else None
            try:
                fe = run_frontend(((t + t0, f) for t, f in VideoFileSource(vid)), cfg, lmi,
                                  with_crops=True, detector=det)
            finally:
                lmi.close()
                if det is not None:
                    det.close()
        tr = fe.traces
        y, ok = labels_on_grid(ref, tr.t)
        fs = cfg.sampling.target_fps
        c, l, info = make_chunks(fe.crops, tr.valid, tr.t, y, ok, tr.face_px, fs, ccfg,
                                 cfg.band.f_lo, cfg.band.f_hi)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "crops.npy", c)
        np.save(out / "labels.npy", l)
        np.save(out / "info.npy", info)
        m = {"dir": str(out.relative_to(root)), "key": rec.key, "subject": rec.subject_id,
             "split": split, "variant": k, "severity": level, "n_chunks": int(len(c)),
             "spec": asdict(spec), "tracked_frac": float(tr.valid.mean()),
             "face_px_out": meta.get("face_px_out"), "kbps": meta["encode"].get("achieved_kbps")}
        if ccfg.force_mask:
            m["masked"] = True
        if ccfg.force_low_light:
            m["low_light"] = True
        if ccfg.full_rate:
            m["full_rate"] = True
        # meta.json is written last and marks the variant as finished
        (out / "meta.json").write_text(json.dumps(m, default=float))
        entries.append(m)
        log(f"[chunks] {rec.key} v{name} (severity {level}): {len(c)} chunks, "
            f"tracked {tr.valid.mean():.0%}")
    return entries


def build_chunks(splits: dict[str, list[Record]], root: str | Path, cfg: Config,
                 ccfg: ChunkConfig, landmarker_video, landmarker_image, detector=None,
                 log: Callable[[str], None] = print, index_name: str = "index.jsonl",
                 shard: tuple[int, int] = (0, 1)) -> Path:
    """Make the chunks of every record of the given splits and maintain the index.

    ``ccfg`` is saved as ``chunk_config.json``. Each finished variant is appended to the
    index file unless an index file under ``root`` already lists it.

    Args:
        splits: split name -> records in build order. An entry may be ``None`` for a record
            that is listed but not available; it keeps its position and is skipped.
        root: chunk directory (created if missing).
        cfg, ccfg, landmarker_video, landmarker_image, detector, log: as in
            ``process_record``.
        index_name: name of the index file that this call appends to.
        shard: (i, n) processes every n-th record of each split, starting at i. Positions
            are counted in the whole split, so the variant rotation of
            ``ChunkConfig.per_record`` does not depend on n.

    Returns:
        Path of the index file.
    """
    root = Path(root)
    i, n = shard
    root.mkdir(parents=True, exist_ok=True)
    (root / "chunk_config.json").write_text(json.dumps(asdict(ccfg)))
    index = root / index_name
    done = {e["dir"] for e in read_index(root)} if any(root.glob("index*.jsonl")) else set()
    for split, recs in splits.items():
        for pos, rec in enumerate(recs):
            if pos % n != i:
                continue
            if rec is None:                  # listed in the --records file but absent from the data root
                log(f"[chunks] {split} position {pos}: record not available here, skipped")
                continue
            for e in process_record(rec, split, root, cfg, ccfg, landmarker_video,
                                    landmarker_image, detector, log, pos=pos):
                if e["dir"] not in done:
                    with open(index, "a") as fh:
                        fh.write(json.dumps(e, default=float) + "\n")
                    done.add(e["dir"])
    return index


def read_index(root: str | Path) -> list[dict]:
    """All entries of the index files (``index*.jsonl``) of a chunk directory.

    Each parallel shard appends to its own file ``index.<i>of<n>.jsonl``, because concurrent
    appends to one file are not atomic on every platform; the files are read together here.
    """
    files = sorted(Path(root).glob("index*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no index*.jsonl under {root}")
    return [json.loads(line) for p in files for line in p.read_text().splitlines() if line.strip()]
