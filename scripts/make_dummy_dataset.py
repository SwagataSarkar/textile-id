"""Generate a tiny synthetic dataset in the real layout, for testing the pipeline end to end.

    uv run scripts/make_dummy_dataset.py data_dummy --per-class 12 --sources 8

Images are coloured stripes/checks, one colour scheme per class, so a working pipeline should
score well above chance on them. They say nothing about real sarees.
"""
import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

from textile_id.schema import METADATA_COLUMNS, STYLE_REGIONS, STYLES, VIEWS

PALETTES = {
    "Kanjivaram": [(170, 20, 90), (20, 120, 60), (212, 175, 55)],
    "Banarasi": [(120, 10, 30), (212, 175, 55), (90, 0, 20)],
    "Paithani": [(110, 40, 160), (30, 140, 120), (212, 175, 55)],
    "Patola": [(200, 30, 30), (20, 20, 20), (240, 230, 210)],
    "Pochampally ikat": [(20, 60, 150), (230, 230, 230), (200, 80, 30)],
    "Other handloom / other ikat": [(90, 90, 90), (160, 140, 100), (60, 100, 60)],
}


def draw(style: str, view: str, rng: random.Random, size=(320, 240)) -> Image.Image:
    a, b, c = PALETTES[style]
    jitter = lambda col: tuple(max(0, min(255, x + rng.randint(-25, 25))) for x in col)
    im = Image.new("RGB", size, jitter(a))
    d = ImageDraw.Draw(im)
    step = {"drape": 40, "pallu": 24, "closeup": 10, "reverse": 10}[view]
    for x in range(0, size[0], step):
        d.rectangle([x, 0, x + step // 3, size[1]], fill=jitter(b))
    if view in ("closeup", "reverse"):
        for y in range(0, size[1], step):
            d.rectangle([0, y, size[0], y + step // 4], fill=jitter(c))
    else:
        d.rectangle([0, size[1] - 30, size[0], size[1]], fill=jitter(c))  # border
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--sources", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    (a.out / "sarees").mkdir(parents=True, exist_ok=True)
    rows = []
    for style in STYLES:
        for i in range(a.per_class):
            sid = f"{style.split()[0].lower()}_{i:03d}"
            folder = a.out / "sarees" / sid
            folder.mkdir(exist_ok=True)
            for view in VIEWS:
                draw(style, view, rng).save(folder / f"{view}.jpg", quality=90)
            rows.append({
                "saree_id": sid,
                "source_id": f"src{rng.randrange(a.sources):02d}",
                "style": style,
                "technique": "Zari extra-weft" if style != "Pochampally ikat" else "Single ikat (weft)",
                "motifs": "stripes;border",
                "region": STYLE_REGIONS[style],
                "loom": "Handloom",
                "fibre": "Mulberry silk",
                "zari": "Unsure",
                "provenance_tier": rng.choice("ABCD"),
                "licence": "synthetic",
                "labeler_confidence": str(rng.randint(1, 3)),
                "visual_evidence": "drape: contrasting border band;closeup: regular grid of colour blocks",
                "notes": "dummy",
            })
    with open(a.out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} dummy sarees x {len(VIEWS)} views to {a.out}")


if __name__ == "__main__":
    main()
