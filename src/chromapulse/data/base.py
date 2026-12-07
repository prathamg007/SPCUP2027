"""Common record interface of the datasets and subject-wise splitting.

A ``Record`` is one recording: a frame source (a video file, an image folder or an array in
memory) together with its reference signals, all on the clock of the source in seconds.
The loaders parse the layout of each dataset into records, so that no other part of the
system depends on dataset specifics.

``subject_split`` divides records into training, validation and test parts by subject, so
that all recordings of a person fall into the same part; ``check_no_leak`` verifies this
property. ``stable_seed`` and ``file_sha256`` provide reproducible seeds and file
fingerprints for the generation of derived data.
"""

from __future__ import annotations

import hashlib
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

from ..reference import Reference


@dataclass
class Record:
    """One recording of a dataset.

    ``frames()`` returns a new iterator over ``(t, frame)`` with ``t`` in seconds and
    ``frame`` an RGB uint8 array; ``reference()`` loads the reference signals on the same
    clock. Both are callables, so that nothing is read before it is needed.
    """

    dataset: str
    record_id: str                    # unique within the dataset
    subject_id: str                   # identifies the person; the unit of the split
    frames: Callable[[], Iterable[tuple[float, np.ndarray]]]   # new iterator per call
    reference: Callable[[], Reference]                        # loaded on demand
    video_path: str | None = None     # set when the source is a single video file
    fps_nominal: float | None = None  # nominal frame rate (Hz), if known
    meta: dict = field(default_factory=dict)   # dataset-specific attributes

    @property
    def key(self) -> str:
        """Identifier that is unique across datasets: ``<dataset>/<record_id>``."""
        return f"{self.dataset}/{self.record_id}"


def stable_seed(*parts: str) -> int:
    """Deterministic 31-bit seed derived from strings (CRC-32 of the joined parts).

    The built-in ``hash()`` is not suitable, because it is salted per process.
    """
    return zlib.crc32("|".join(parts).encode()) & 0x7FFFFFFF


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file as a hexadecimal string, read in blocks of ``chunk`` bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def subject_split(records: list[Record], fractions: dict[str, float], seed: int = 0
                  ) -> dict[str, list[Record]]:
    """Split records by subject, never by clip, into named parts.

    Args:
        records: the records to split.
        fractions: part name -> fraction of the subjects; the fractions must sum to 1.
        seed: seed of the shuffle of the (sorted) subject identifiers.

    Returns:
        Part name -> list of records, in the order of ``fractions``.

    The shuffled subjects are cut into consecutive groups. The size of each group is its
    fraction of the number of subjects, rounded; the last part takes the remainder. All
    clips of a subject fall into one part, so a model is never evaluated on a face that it
    was trained on.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError("fractions must sum to 1")
    subjects = sorted({r.subject_id for r in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    names = list(fractions)
    counts = [int(round(fractions[k] * n)) for k in names]
    counts[-1] = n - sum(counts[:-1])
    assign, i = {}, 0
    for name, c in zip(names, counts):
        for s in subjects[i:i + c]:
            assign[s] = name
        i += c
    out = {k: [] for k in names}
    for r in records:
        out[assign[r.subject_id]].append(r)
    return out


def check_no_leak(*parts: list[Record]) -> None:
    """Raise ``AssertionError`` if a subject occurs in more than one of the given parts."""
    seen: dict[str, int] = {}
    for i, part in enumerate(parts):
        for r in part:
            j = seen.setdefault(r.subject_id, i)
            if j != i:
                raise AssertionError(f"subject {r.subject_id} appears in parts {j} and {i}")


def iter_records(records: Iterable[Record], ids: set[str] | None = None) -> Iterator[Record]:
    """Yield the records whose ``record_id`` is in ``ids``, or all records if ``ids`` is None."""
    for r in records:
        if ids is None or r.record_id in ids:
            yield r
