"""Command-line entry point ``chromapulse-chunks``: training chunks of the network branch
from a dataset.

    chromapulse-chunks --dataset mcd --data-root data/MCD-rPPG --out cache/chunks/mcd [--limit N] [--shard i/n]

The program renders every record of the training and validation splits in several degraded
variants, runs the face front end on each and stores the 72x72 crops with the resampled
reference signal (``network/chunks.py``). The splits are the subject-wise splits of the
dataset; the test subjects are never used.

A run can be repeated: finished record variants are skipped. ``--shard i/n`` takes every
n-th record starting at i, so that n processes can fill the same ``--out`` directory in
parallel. ``--records`` builds the records and splits listed in a JSON file instead of the
splits of the dataset.

Masked set: ``--force-mask`` adds a mask to every variant on top of the degradation of its
level; the set is written to its own ``--out`` directory. ``--per-record N`` makes N of the
listed variants per record, rotating through the list, and ``--splits`` limits the splits
that are built, so that the training and validation splits can use different variant lists:

    chromapulse-chunks --dataset mcd --data-root data/MCD-rPPG --out cache/chunks/mcd_masked \\
        --force-mask --splits train --variants 0,1,2,3,4,0,1,2 --per-record 2

Low-light set (constraint C1, low light): ``--force-low-light`` adds low light to every
variant in the same way:

    chromapulse-chunks --dataset mcd --data-root data/MCD-rPPG --out cache/chunks/mcd_lowlight \\
        --force-low-light --splits train --variants 0,1,2,3,0,1,2,2 --per-record 2

Full-rate set: ``--full-rate`` encodes every variant at the source frame rate with few bits
per frame; it is also written to its own ``--out`` directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config
from ..data import load_dataset
from .chunks import LEVELS, ChunkConfig, build_chunks


def split_keys(path: str, split_names: list[str]) -> dict[str, list[str]]:
    """Record keys of each split listed in a ``--records`` file, in build order (sorted).

    The file is a JSON list of objects with the fields ``split`` and ``key`` (the entries of
    a chunk index have these fields); other fields are ignored and repeated keys count once.
    """
    items = json.loads(Path(path).read_text())
    return {s: sorted({e["key"] for e in items if e["split"] == s}) for s in split_names}


def records_from_file(path: str, records: list, split_names: list[str]) -> dict[str, list]:
    """Records of each split listed in the file ``path``.

    The position of a record is its rank among the sorted keys of its split. It equals the
    position in a build from the whole dataset only if the file lists exactly the records
    of that build.

    Args:
        path: ``--records`` file (see ``split_keys``).
        records: all records found under ``--data-root``.
        split_names: splits to return.

    Returns:
        Split name -> list of records. A listed record that is not among ``records`` is
        ``None``: it keeps its position, so that sharding and the per-record variant
        rotation are the same when only part of the dataset is present.
    """
    by_key = {r.key: r for r in records}
    out = {}
    for s, keys in split_keys(path, split_names).items():
        out[s] = [by_key.get(k) for k in keys]
    return out


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, build the chunks and return the exit status (0)."""
    ap = argparse.ArgumentParser(prog="chromapulse-chunks")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="cache/chunks")
    ap.add_argument("--limit", type=int, default=0, help="records per split (0 = all)")
    ap.add_argument("--variants", default="0,1,2,3,3,4", help="severity level of each variant")
    ap.add_argument("--length", type=int, default=100)
    ap.add_argument("--hop", type=int, default=50)
    ap.add_argument("--shard", default="0/1", help="i/n: this process's share of the records")
    ap.add_argument("--force-mask", action="store_true",
                    help="mask every variant on top of its level (masked set; use its own --out)")
    ap.add_argument("--force-low-light", action="store_true",
                    help="low light on every variant on top of its level (C1 set; use its own --out)")
    ap.add_argument("--full-rate", action="store_true",
                    help="encode at the source frame rate with few bits per frame (full-rate set; "
                         "use its own --out)")
    ap.add_argument("--per-record", type=int, default=0,
                    help="variants made per record, rotating over --variants (0 = all)")
    ap.add_argument("--splits", default="train,val", help="splits to build")
    ap.add_argument("--records", default=None,
                    help="JSON list of {split, key}: build these records with these splits")
    ap.add_argument("--no-spill", action="store_true",
                    help="hold the frames of each clip in memory instead of a temporary file (more RAM)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    variants = tuple(int(v) for v in a.variants.split(","))
    if any(v not in LEVELS for v in variants):
        ap.error(f"--variants {a.variants}: levels must be in {LEVELS}")
    split_names = [s for s in a.splits.split(",") if s]
    if not split_names or any(s not in ("train", "val") for s in split_names):
        ap.error(f"--splits {a.splits}: choose from train,val")
    cfg = load_config(a.config)
    from ..face.landmarker import FaceBoxDetector, FaceLandmarker

    # factory of a face landmarker in the given mode; a new instance is opened per variant
    def lm(mode):
        return lambda: FaceLandmarker(cfg.face.model_path, max_faces=cfg.face.max_faces, mode=mode,
                           blendshapes=cfg.face.blendshapes)
    if a.records:
        splits = records_from_file(a.records, load_dataset(a.dataset, a.data_root), split_names)
    else:
        splits = {s: load_dataset(a.dataset, a.data_root, split=s) for s in split_names}
    if a.limit:
        splits = {k: v[:a.limit] for k, v in splits.items()}
    i, n = (int(x) for x in a.shard.split("/"))
    if not 0 <= i < n:
        ap.error(f"--shard {a.shard}: need 0 <= i < n")
    ccfg = ChunkConfig(a.length, a.hop, variants=variants, force_mask=a.force_mask,
                       force_low_light=a.force_low_light, full_rate=a.full_rate,
                       per_record=a.per_record, spill=not a.no_spill)
    # a shard of a parallel build appends to its own index file
    build_chunks(splits, a.out, cfg, ccfg, lm("video"), lm("image"), FaceBoxDetector,
                 index_name="index.jsonl" if n == 1 else f"index.{i}of{n}.jsonl", shard=(i, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
