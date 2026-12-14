"""Dataset layout helpers.

Layout (all paths relative to the data root, default ./data):

    data/
      metadata.csv                 one row per saree (columns: schema.METADATA_COLUMNS)
      sarees/<saree_id>/drape.jpg
                        pallu.jpg
                        closeup.jpg    weave close-up, front
                        reverse.jpg    same weave area, back
      photos.csv                   generated: one row per photo, input to labeling/make_splits.py
      splits.csv                   generated: photos.csv + split column (train/val/test)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .schema import IMAGE_EXTS, LIST_COLUMNS, METADATA_COLUMNS, STYLES, UNSURE, VIEWS

REQUIRED_COLUMNS = ["saree_id", "source_id", "style"]


@dataclass
class Saree:
    saree_id: str
    source_id: str
    style: str
    meta: dict[str, str]
    photos: dict[str, Path] = field(default_factory=dict)  # view -> absolute path

    def get_list(self, column: str) -> list[str]:
        return split_list(self.meta.get(column, ""))


def split_list(value: str | None) -> list[str]:
    return [v.strip() for v in (value or "").split(";") if v.strip()]


def find_photo(folder: Path, view: str) -> Path | None:
    for ext in IMAGE_EXTS:
        for cand in (folder / f"{view}{ext}", folder / f"{view}{ext.upper()}"):
            if cand.exists():
                return cand
    return None


def load_sarees(data_root: str | Path) -> list[Saree]:
    root = Path(data_root)
    meta_path = root / "metadata.csv"
    with open(meta_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{meta_path} is missing columns {missing}")
        rows = list(reader)
    sarees = []
    for r in rows:
        sid = r["saree_id"].strip()
        s = Saree(sid, r["source_id"].strip(), r["style"].strip(), {k: (v or "").strip() for k, v in r.items()})
        folder = root / "sarees" / sid
        for view in VIEWS:
            p = find_photo(folder, view)
            if p is not None:
                s.photos[view] = p.resolve()
        sarees.append(s)
    return sarees


def validate(sarees: list[Saree], data_root: str | Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block training; warnings are worth a look."""
    errors, warnings = [], []
    seen = set()
    for s in sarees:
        if s.saree_id in seen:
            errors.append(f"duplicate saree_id {s.saree_id}")
        seen.add(s.saree_id)
        if not s.source_id:
            errors.append(f"{s.saree_id}: empty source_id (splits are by source, so this is required)")
        if s.style not in STYLES + [UNSURE]:
            errors.append(f"{s.saree_id}: unknown style {s.style!r}; expected one of {STYLES + [UNSURE]}")
        if not (Path(data_root) / "sarees" / s.saree_id).is_dir():
            errors.append(f"{s.saree_id}: folder sarees/{s.saree_id}/ not found")
            continue
        missing = [v for v in VIEWS if v not in s.photos]
        if missing:
            warnings.append(f"{s.saree_id}: missing views {missing}")
    folders = {p.name for p in (Path(data_root) / "sarees").glob("*") if p.is_dir()}
    for orphan in sorted(folders - seen):
        warnings.append(f"sarees/{orphan}/ has no row in metadata.csv")
    return errors, warnings


def write_photos_csv(sarees: list[Saree], out_path: str | Path, data_root: str | Path) -> int:
    """One row per photo, the input format of labeling/make_splits.py. Extra metadata columns ride along."""
    root = Path(data_root).resolve()
    extra = [c for c in METADATA_COLUMNS if c not in ("saree_id", "source_id", "style")]
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["saree_id", "source_id", "style", "view", "path"] + extra)
        w.writeheader()
        for s in sarees:
            for view, p in s.photos.items():
                row = {"saree_id": s.saree_id, "source_id": s.source_id, "style": s.style,
                       "view": view, "path": str(p.relative_to(root))}
                row.update({c: s.meta.get(c, "") for c in extra})
                w.writerow(row)
                n += 1
    return n


def load_split_assignment(splits_csv: str | Path) -> dict[str, str]:
    """saree_id -> split, from the output of make_splits.py. Checks a saree never spans two splits."""
    out: dict[str, str] = {}
    with open(splits_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prev = out.setdefault(r["saree_id"], r["split"])
            if prev != r["split"]:
                raise ValueError(f"saree {r['saree_id']} appears in both {prev} and {r['split']}")
    return out


def filter_for_training(sarees: list[Saree], looms: set[str] | None = None,
                        tiers: set[str] | None = None) -> list[Saree]:
    """Drop Unsure labels; optionally keep only some looms / provenance tiers."""
    out = []
    for s in sarees:
        if s.style not in STYLES:
            continue
        if looms and s.meta.get("loom", "") not in looms:
            continue
        if tiers and s.meta.get("provenance_tier", "") not in tiers:
            continue
        out.append(s)
    return out


__all__ = ["Saree", "load_sarees", "validate", "write_photos_csv", "load_split_assignment",
           "filter_for_training", "split_list", "LIST_COLUMNS"]
