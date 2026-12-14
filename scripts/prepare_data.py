"""Check the dataset layout and make the saree- and source-disjoint split.

    uv run scripts/prepare_data.py                 # uses ./data
    uv run scripts/prepare_data.py --data data_dummy

Writes <data>/photos.csv (one row per photo) and <data>/splits.csv (same + split column) by calling
labeling/make_splits.py. Every photo of a saree, and every saree of a source, lands in one split.
"""
import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

from textile_id.data import load_sarees, load_split_assignment, validate, write_photos_csv

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sarees = load_sarees(a.data)
    errors, warnings = validate(sarees, a.data)
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    if errors:
        sys.exit(f"{len(errors)} errors; fix metadata.csv or the folders first.")

    print("sarees per style:", dict(Counter(s.style for s in sarees)))
    photos = a.data / "photos.csv"
    n = write_photos_csv(sarees, photos, a.data)
    print(f"wrote {n} photo rows to {photos}")

    splits = a.data / "splits.csv"
    subprocess.run([sys.executable, str(REPO / "labeling" / "make_splits.py"), str(photos), str(splits),
                    "--val", str(a.val), "--test", str(a.test), "--seed", str(a.seed)], check=True)
    load_split_assignment(splits)  # re-checks no saree spans two splits
    print(f"wrote {splits}")


if __name__ == "__main__":
    main()
