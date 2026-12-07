"""Disk-backed frame sequence for ``degrade``.

``DiskFrames`` stores the RGB frames of a clip in a raw file and accesses them through a
memory map, so that memory use stays bounded: the frames reside in the file cache of the
operating system, which is released under memory pressure, and not in the private memory
of the process. A 3 min clip at 640x480 and 10 fps holds about 1.7 GB of RGB frames, and
several clips may be processed in parallel.

The class offers the operations that ``degrade`` and ``encode_h264`` apply to a list of
frames: ``append`` while the source is read and, after ``finalize``, ``len``, indexed
reading, indexed assignment of a frame of the same shape, and iteration. ``close`` removes
the mapping and deletes the file.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class DiskFrames:
    """Sequence of uint8 frames of equal shape, kept in the file ``<directory>/<name>.rgb``.

    The store has two phases. While it is open for writing, frames are added with
    ``append``. ``finalize`` closes the file and maps it; from then on the frames are read
    and replaced by index, and reads return views into the map.
    """

    def __init__(self, directory: str | Path, name: str = "frames"):
        """Create the file in ``directory``, which must exist."""
        self.path = Path(directory) / f"{name}.rgb"
        self._fh = open(self.path, "wb")
        self._shape: tuple[int, ...] | None = None
        self._n = 0
        self._mm: np.memmap | None = None

    def append(self, frame: np.ndarray) -> None:
        """Write one frame; all frames must have the shape of the first."""
        if self._fh is None:
            raise RuntimeError("DiskFrames is finalized")
        f = np.ascontiguousarray(frame, dtype=np.uint8)
        if self._shape is None:
            self._shape = f.shape
        elif f.shape != self._shape:
            raise ValueError(f"frame shape {f.shape} differs from {self._shape}")
        self._fh.write(f.tobytes())
        self._n += 1

    def finalize(self) -> "DiskFrames":
        """End the writing phase and map the file for reading and writing; returns ``self``.

        An empty store is not mapped.
        """
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._n and self._mm is None:
            self._mm = np.memmap(self.path, np.uint8, "r+", shape=(self._n, *self._shape))
        return self

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i):
        return self._mm[i]

    def __setitem__(self, i, frame: np.ndarray) -> None:
        self._mm[i] = frame

    def __iter__(self):
        for i in range(self._n):
            yield self._mm[i]

    def close(self) -> None:
        """Remove the mapping and delete the file.

        The mapping is closed explicitly first, because Windows does not delete a file
        that is still mapped.
        """
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            mm._mmap.close()
            del mm
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass
