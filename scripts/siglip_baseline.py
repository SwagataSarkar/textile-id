"""SigLIP + logistic regression baseline with a confusion matrix.

    uv run scripts/prepare_data.py                 # once, writes data/splits.csv
    uv run scripts/siglip_baseline.py              # SigLIP on ./data, evaluates on test
    uv run scripts/siglip_baseline.py --eval-split val
    uv run scripts/siglip_baseline.py --data data_dummy --embedder color-histogram   # pipeline check

Outputs in runs/baseline/<timestamp>/: metrics.json, confusion_matrix.csv, confusion_matrix.png,
classifier.joblib. By default only handloom sarees with a definite style are used; powerloom and
printed imitations can be added with --looms.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from textile_id import models
from textile_id.baseline import embed_with_cache, fit_and_evaluate, get_embedder, saree_features
from textile_id.data import filter_for_training, load_sarees, load_split_assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--embedder", default="siglip", choices=["siglip", "color-histogram"])
    ap.add_argument("--model", default=models.SIGLIP)
    ap.add_argument("--eval-split", default="test", choices=["val", "test"])
    ap.add_argument("--looms", default="Handloom", help="comma list; empty = all")
    ap.add_argument("--tiers", default="", help="provenance tiers to keep, e.g. A,B; empty = all")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    split_of = load_split_assignment(a.data / "splits.csv")
    sarees = filter_for_training(load_sarees(a.data),
                                 looms=set(filter(None, a.looms.split(","))) or None,
                                 tiers=set(filter(None, a.tiers.split(","))) or None)
    sarees = [s for s in sarees if s.saree_id in split_of]
    if not sarees:
        raise SystemExit("no sarees left after filtering; check --looms/--tiers and splits.csv")

    embedder = get_embedder(a.embedder, a.model)
    paths = sorted({p for s in sarees for p in s.photos.values()})
    t0 = time.time()
    vecs = embed_with_cache(paths, embedder, a.data / "cache" / f"emb_{embedder.name.replace('/', '__')}.npz")
    print(f"embedded {len(paths)} photos in {time.time() - t0:.1f}s ({embedder.name})")

    by = {sp: [s for s in sarees if split_of[s.saree_id] == sp] for sp in ("train", "val", "test")}
    for sp, ss in by.items():
        print(f"{sp:5s}: {len(ss):4d} sarees  {dict(Counter(s.style for s in ss))}")
    XY = {sp: (saree_features(ss, vecs, embedder.dim), np.array([s.style for s in ss])) for sp, ss in by.items()}

    val = XY["val"] if a.eval_split == "test" else (None, None)
    out = a.out or Path("runs/baseline") / time.strftime("%Y%m%d-%H%M%S")
    m = fit_and_evaluate(*XY["train"], *XY[a.eval_split], out, X_val=val[0], y_val=val[1], eval_name=a.eval_split,
                         model_name=embedder.name)
    print(f"\n{a.eval_split}: accuracy {m['accuracy']:.3f}, balanced accuracy {m['balanced_accuracy']:.3f} (alpha={m['alpha']})")
    print("confusion matrix (rows = true):")
    w = max(len(l) for l in m["labels"])
    for lab, row in zip(m["labels"], m["confusion_matrix"]):
        print(f"  {lab:>{w}s} " + " ".join(f"{v:4d}" for v in row))
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
