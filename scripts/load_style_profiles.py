"""Load the style profiles into a local Chroma database and optionally query it.

    uv run scripts/load_style_profiles.py                       # style_profiles/v1 -> data/chroma
    uv run scripts/load_style_profiles.py --query "zigzag join between border and body"
    uv run scripts/load_style_profiles.py --query "warp and weft both change colour" --style patola

Chroma's default embedding model (all-MiniLM-L6-v2, ONNX) downloads on first use.
The profiles' master copy is the "Saree style profiles v1" Claude Doc; re-export the Markdown
into style_profiles/v1/ when it changes, then rerun this script.
"""
import argparse
from pathlib import Path

import chromadb

from textile_id.knowledge import chunk_folder, load_into_chroma

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", type=Path, default=REPO / "style_profiles" / "v1")
    ap.add_argument("--db", type=Path, default=Path("data/chroma"))
    ap.add_argument("--query")
    ap.add_argument("--style", help="restrict the query to one style id, e.g. kanjivaram")
    ap.add_argument("-n", type=int, default=4)
    a = ap.parse_args()

    chunks = chunk_folder(a.profiles)
    client = chromadb.PersistentClient(path=str(a.db))
    col = load_into_chroma(chunks, client)
    styles = sorted({c.metadata["style"] for c in chunks})
    print(f"loaded {col.count()} chunks from {len(styles)} files into {a.db} ({', '.join(styles)})")

    if a.query:
        res = col.query(query_texts=[a.query], n_results=a.n,
                        where={"style": a.style} if a.style else None)
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            print(f"\n--- {meta['style']} / {meta['section']}  (distance {dist:.3f})")
            print(doc[:600] + ("..." if len(doc) > 600 else ""))


if __name__ == "__main__":
    main()
