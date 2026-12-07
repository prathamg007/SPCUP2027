"""Export trained network checkpoints to ONNX for inference with ONNX Runtime.

    python scripts/export_onnx.py runs/seed0/last.pt runs/seed1/last.pt --out weights \
        --prefix chromapulse_seed

Each checkpoint is exported as ``<out>/<prefix><k>.onnx`` in the order given. The exported
graph takes ``frames`` (batch, 3, time, 72, 72), float32 in the 0-255 range, and returns
``bvp`` (batch, time); the batch and time axes are dynamic. The factorisation attention of the
network runs only during training and is not part of the exported graph. After each export the
ONNX output is compared with the PyTorch output on a random input.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chromapulse.network.inference import NetworkRunner, export_onnx  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoints", nargs="+", help="PyTorch checkpoints written by chromapulse-train")
    ap.add_argument("--out", default=str(ROOT / "weights"), help="output folder")
    ap.add_argument("--prefix", default="chromapulse_seed", help="file-name prefix")
    ap.add_argument("--chunk", type=int, default=100, help="chunk length used for tracing")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    x = (rng.random((1, 3, a.chunk, 72, 72)) * 255).astype(np.float32)
    for k, checkpoint in enumerate(a.checkpoints):
        target = export_onnx(checkpoint, Path(a.out) / f"{a.prefix}{k}.onnx", chunk=a.chunk)
        difference = np.abs(NetworkRunner(str(target)).predict(x)
                            - NetworkRunner(checkpoint).predict(x)).max()
        print(f"{checkpoint} -> {target}  (max |ONNX - PyTorch| = {difference:.2e})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
