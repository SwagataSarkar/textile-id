"""Turn the labeled dataset into mlx_vlm.train JSONL files for LoRA.

    uv run scripts/prepare_data.py           # once, writes data/splits.csv
    uv run scripts/build_lora_dataset.py     # writes data/lora/{train,valid,test}.jsonl

Each row holds the saree's photos (resized so the longest side is 768 px, cached under
data/cache/768/) in the fixed order drape, pallu, closeup, reverse, the identification prompt, and
the target JSON {style, technique, motifs, region, confidence, visual_evidence}.
Then train with:  uv run python -m mlx_vlm.train -c configs/lora_qwen3vl_4b.yaml
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from textile_id.data import filter_for_training, load_sarees, load_split_assignment
from textile_id.images import MAX_SIDE, resized_copy
from textile_id.prompting import chat_example
from textile_id.schema import VIEWS

SPLIT_FILES = {"train": "train", "val": "valid", "test": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--out", default=None, type=Path, help="default: <data>/lora")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--looms", default="Handloom", help="comma list; empty = all")
    a = ap.parse_args()
    out = a.out or a.data / "lora"
    out.mkdir(parents=True, exist_ok=True)
    root = a.data.resolve()

    split_of = load_split_assignment(a.data / "splits.csv")
    sarees = filter_for_training(load_sarees(a.data), looms=set(filter(None, a.looms.split(","))) or None)
    rows = {sp: [] for sp in SPLIT_FILES}
    no_evidence = 0
    for s in sarees:
        sp = split_of.get(s.saree_id)
        if sp is None:
            continue
        views = [v for v in VIEWS if v in s.photos]
        imgs = []
        for v in views:
            rel = s.photos[v].relative_to(root)
            dst = root / "cache" / str(a.max_side) / rel.with_suffix(".jpg")
            imgs.append(str(resized_copy(s.photos[v], dst, a.max_side)))
        ex = chat_example(s, imgs, views)
        if not json.loads(ex["messages"][1]["content"])["visual_evidence"]:
            no_evidence += 1
        rows[sp].append(ex)

    for sp, name in SPLIT_FILES.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows[sp]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name:5s}: {len(rows[sp]):4d} examples {dict(Counter(json.loads(r['messages'][1]['content'])['style'] for r in rows[sp]))}")
    if no_evidence:
        print(f"warning: {no_evidence} sarees have no visual_evidence in metadata.csv; "
              "their targets teach the model to cite nothing.")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
