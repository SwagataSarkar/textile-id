"""Chroma knowledge base built from the one-page style profiles (style_profiles/v1/*.md).

Each profile has YAML front matter (style, title, version, ...) and a body whose sections start
with a bold label at the start of a line ("**Technique.**", "**Cues by photo type**") or a
Markdown heading. Each section becomes one chunk, tagged with its style and section name, so
explanations can be grounded in exactly the profile text for the predicted style.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

COLLECTION = "style_profiles"
_SECTION = re.compile(r"^(?:#{1,6}\s+(?P<h>.+?)\s*$|\*\*(?P<b>[^*]+?)\.?\*\*)", re.M)


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def parse_profile(path: Path) -> tuple[dict, str]:
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("---"):
        _, fm, body = raw.split("---", 2)
        return yaml.safe_load(fm) or {}, body.strip()
    return {}, raw.strip()


def chunk_profile(path: Path) -> list[Chunk]:
    front, body = parse_profile(path)
    style = str(front.get("style", path.stem))
    title = str(front.get("title", style))
    starts = [(m.start(), (m.group("h") or m.group("b")).strip().rstrip(".")) for m in _SECTION.finditer(body)]
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, "summary"))
    chunks = []
    for i, (pos, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(body)
        text = body[pos:end].strip()
        if not text or text == f"## {name}":
            continue
        section = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        if name == title:
            section = "summary"
        chunks.append(Chunk(
            id=f"{front.get('version', 'v1')}:{style}:{i:02d}:{section}",
            text=f"[{title} | {name}]\n{text}",
            metadata={
                "style": style,
                "title": title,
                "section": section,
                "version": str(front.get("version", "")),
                "as_of": str(front.get("as_of", "")),
                "source_file": path.name,
                "has_guess": "[guess" in text.lower(),
            },
        ))
    return chunks


def chunk_folder(folder: Path) -> list[Chunk]:
    out = []
    for p in sorted(Path(folder).glob("*.md")):
        out.extend(chunk_profile(p))
    return out


def load_into_chroma(chunks: list[Chunk], client, embedding_function=None, reset: bool = True):
    """Upsert chunks into the collection. Pass embedding_function=None to use Chroma's default."""
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    kwargs = {"metadata": {"hnsw:space": "cosine"}}
    if embedding_function is not None:
        kwargs["embedding_function"] = embedding_function
    col = client.get_or_create_collection(COLLECTION, **kwargs)
    col.upsert(ids=[c.id for c in chunks], documents=[c.text for c in chunks],
               metadatas=[c.metadata for c in chunks])
    return col


def style_context(col, style: str, query: str | None = None, n: int = 6) -> list[str]:
    """Profile chunks for one style (plus the Patola/Pochampally guide when relevant)."""
    styles = [style]
    if style in ("patola", "pochampally_ikat"):
        styles.append("patola_vs_pochampally")
    where = {"style": {"$in": styles}}
    if query:
        res = col.query(query_texts=[query], n_results=n, where=where)
        return res["documents"][0]
    return col.get(where=where)["documents"]
