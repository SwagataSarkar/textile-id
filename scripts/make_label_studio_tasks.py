"""Write a Label Studio import file with one task per saree (four image slots).

    uv run scripts/make_label_studio_tasks.py --data data > data/label_studio_tasks.json

Label Studio must serve local files from the data folder. Start it with:

    LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
    LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data" label-studio start

then add a "Local files" source storage pointing at $PWD/data/sarees (Settings > Cloud Storage),
paste labeling/label_studio_config.xml as the labeling interface, and import the JSON.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

from textile_id.data import load_sarees
from textile_id.schema import VIEWS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    a = ap.parse_args()
    root = a.data.resolve()
    tasks = []
    for s in load_sarees(a.data):
        data = {"saree_id": s.saree_id, "source_id": s.source_id,
                "provenance_note": s.meta.get("notes", "")}
        for view in VIEWS:
            p = s.photos.get(view)
            data[view] = f"/data/local-files/?d={quote(str(p.relative_to(root)))}" if p else ""
        tasks.append({"data": data})
    json.dump(tasks, sys.stdout, indent=1)
    print(f"{len(tasks)} tasks", file=sys.stderr)


if __name__ == "__main__":
    main()
