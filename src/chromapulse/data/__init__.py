"""Dataset loaders.

The package exposes two loaders: ``ubfc`` (UBFC-rPPG) and ``mcd`` (MCD-rPPG). Each parses
the layout of one dataset into ``Record`` objects (``data/base.py``), which give the rest
of the system a common view of a recording and its reference signals. ``load_dataset``
selects a loader by name and, on request, returns one part of the subject-wise split
``SPLIT`` (70 % training, 10 % validation, 20 % test).
"""

from __future__ import annotations

from .base import Record, check_no_leak, stable_seed, subject_split

# Fractions of the subjects assigned to each part of the split.
SPLIT = {"train": 0.7, "val": 0.1, "test": 0.2}


def _loaders():
    """Loader functions by dataset name; the loader modules are imported on first use."""
    from . import mcd, ubfc
    return {"ubfc": ubfc.load, "mcd": mcd.load}


def load_dataset(name: str, root: str, split: str | None = None, seed: int = 0, **kw) -> list[Record]:
    """Records of a dataset, or of one part of its subject-wise split.

    Args:
        name: ``'ubfc'`` or ``'mcd'``.
        root: root directory of the dataset.
        split: ``None`` or ``'all'`` for every record; ``'train'``, ``'val'`` or ``'test'``
            for one part of the split defined by ``SPLIT``.
        seed: seed of the subject shuffle; a fixed seed gives a fixed split.
        **kw: passed to the loader (for example ``cameras`` for ``mcd``).

    The parts of the split are checked to share no subject before one is returned.
    """
    loaders = _loaders()
    if name not in loaders:
        raise ValueError(f"unknown dataset {name}; known: {sorted(loaders)}")
    records = loaders[name](root, **kw)
    if split is None or split == "all":
        return records
    parts = subject_split(records, SPLIT, seed)
    check_no_leak(*parts.values())
    return parts[split]


__all__ = ["Record", "load_dataset", "subject_split", "check_no_leak", "stable_seed", "SPLIT"]
