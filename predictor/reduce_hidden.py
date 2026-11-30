"""Project completed engine snapshots before the runner syncs them."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .model import HIDDEN_DIM

PROJECTION_SEED = 5940


def projection(width):
    rng = np.random.default_rng(PROJECTION_SEED)
    weights = rng.standard_normal((width, HIDDEN_DIM), dtype=np.float32)
    return weights / np.sqrt(np.float32(width))


def reduce_file(path):
    if not (path.parent / "DONE").is_file():
        raise ValueError(f"Run is incomplete: {path.parent}")
    with np.load(path, allow_pickle=False) as source:
        hidden = source["h"]
        fields = {key: source[key] for key in source.files if key != "h"}
    if hidden.ndim != 2 or hidden.shape[1] < HIDDEN_DIM:
        raise ValueError(f"Invalid hidden shape {hidden.shape} in {path}")
    if hidden.shape[1] == HIDDEN_DIM:
        return False
    weights = projection(hidden.shape[1])
    reduced = np.empty((len(hidden), HIDDEN_DIM), dtype=np.float16)
    for start in range(0, len(hidden), 4096):
        rows = slice(start, start + 4096)
        reduced[rows] = hidden[rows].astype(np.float32) @ weights
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        np.savez_compressed(temporary, h=reduced, **fields)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path, help="Completed run hidden.npz files")
    args = parser.parse_args()
    for path in args.snapshots:
        print(f"{path}: {'projected' if reduce_file(path) else 'already 256-dimensional'}")


if __name__ == "__main__":
    main()
