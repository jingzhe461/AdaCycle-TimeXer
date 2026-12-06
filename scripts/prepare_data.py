#!/usr/bin/env python3
"""Rebuild BDG2 cleaning, training-only K-means and origin-safe revisions."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    raw = args.raw_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    required = ["electricity_cleaned.csv", "metadata.csv", "weather.csv"]
    missing = [n for n in required if not (raw / n).is_file()]
    if missing:
        parser.error(f"Missing raw files: {missing}")
    if output.exists():
        parser.error("--output must be a new directory; existing inputs are preserved")
    os.environ["ADACYCLE_RAW_ROOT"] = str(raw)
    sys.path.insert(0, str(ROOT))
    from adacycle.data.preprocess import rebuild

    rebuild(output, workers=args.workers)


if __name__ == "__main__":
    main()
