"""Shared vocabulary: classes, photo views, metadata columns and the model's output format.

Names here match labeling/label_studio_config.xml so a Label Studio export maps onto them directly.
"""
from __future__ import annotations

import json
from typing import Any

# v1 classes. "Other handloom / other ikat" is the reject class (Odisha ikat, Arani, Dharmavaram,
# Mysore silk, Rajkot single-ikat patola). "Unsure" is a labeling state, never a training class.
STYLES = [
    "Kanjivaram",
    "Banarasi",
    "Paithani",
    "Patola",
    "Pochampally ikat",
    "Other handloom / other ikat",
]
UNSURE = "Unsure"

# One folder per saree, one file per view. Names follow the Label Studio image slots.
#   closeup = weave close-up, front of the fabric
#   reverse = the same area of the weave from the back
VIEWS = ["drape", "pallu", "closeup", "reverse"]
VIEW_DESCRIPTIONS = {
    "drape": "the whole saree draped or spread out",
    "pallu": "the pallu (decorated end piece)",
    "closeup": "a close-up of the weave, front side",
    "reverse": "the same weave area from the back side",
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".heic")

LOOMS = ["Handloom", "Powerloom", "Printed imitation", "Unsure"]
PROVENANCE_TIERS = ["A", "B", "C", "D"]

# Canonical production region per style, used when a saree's own region is unknown.
STYLE_REGIONS = {
    "Kanjivaram": "Kanchipuram, Tamil Nadu",
    "Banarasi": "Varanasi, Uttar Pradesh",
    "Paithani": "Paithan / Yeola, Maharashtra",
    "Patola": "Patan, Gujarat",
    "Pochampally ikat": "Pochampally / Nalgonda, Telangana",
    "Other handloom / other ikat": "varies",
}

# data/metadata.csv: one row per saree. List-valued columns use ";" between items.
METADATA_COLUMNS = [
    "saree_id",          # folder name under data/sarees/
    "source_id",         # who/where the photos came from (shop, museum, own photos...). Splits are by source.
    "style",             # one of STYLES, or "Unsure"
    "technique",         # e.g. "Korvai (interlocked border);Zari extra-weft"
    "motifs",            # e.g. "temple border (gopuram);rudraksham"
    "region",            # from provenance, not from the image
    "loom",              # one of LOOMS
    "fibre",
    "zari",
    "provenance_tier",   # A-D, see the labeling guide
    "licence",           # per-image licence tag, e.g. own, cc-by, research-only
    "labeler_confidence",  # 1-3
    "visual_evidence",   # "view: what is visible" items, e.g. "closeup: zigzag korvai join line"
    "notes",
]
LIST_COLUMNS = {"technique", "motifs", "visual_evidence"}

CONFIDENCE_LEVELS = ["low", "medium", "high"]

# The model's answer. Every identification must come with evidence that is visible in the photos.
OUTPUT_KEYS = ["style", "technique", "motifs", "region", "confidence", "visual_evidence"]
OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": OUTPUT_KEYS,
    "additionalProperties": False,
    "properties": {
        "style": {"type": "string", "enum": STYLES},
        "technique": {"type": "array", "items": {"type": "string"}},
        "motifs": {"type": "array", "items": {"type": "string"}},
        "region": {"type": "string"},
        "confidence": {"type": "string", "enum": CONFIDENCE_LEVELS},
        "visual_evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["view", "observation"],
                "properties": {
                    "view": {"type": "string", "enum": VIEWS},
                    "observation": {"type": "string"},
                },
            },
        },
    },
}


def validate_output(obj: dict[str, Any]) -> list[str]:
    """Return a list of problems with a model answer (empty list = valid). No jsonschema dependency."""
    errs = []
    if not isinstance(obj, dict):
        return ["answer is not a JSON object"]
    missing = [k for k in OUTPUT_KEYS if k not in obj]
    extra = [k for k in obj if k not in OUTPUT_KEYS]
    if missing:
        errs.append(f"missing keys: {missing}")
    if extra:
        errs.append(f"unexpected keys: {extra}")
    if "style" in obj and obj["style"] not in STYLES:
        errs.append(f"unknown style: {obj['style']!r}")
    if "confidence" in obj and obj["confidence"] not in CONFIDENCE_LEVELS:
        errs.append(f"confidence must be one of {CONFIDENCE_LEVELS}")
    for k in ("technique", "motifs"):
        if k in obj and not (isinstance(obj[k], list) and all(isinstance(x, str) for x in obj[k])):
            errs.append(f"{k} must be a list of strings")
    if "region" in obj and not isinstance(obj["region"], str):
        errs.append("region must be a string")
    ev = obj.get("visual_evidence")
    if ev is not None:
        if not isinstance(ev, list):
            errs.append("visual_evidence must be a list")
        else:
            for i, item in enumerate(ev):
                if not (isinstance(item, dict) and item.get("view") in VIEWS and isinstance(item.get("observation"), str)):
                    errs.append(f"visual_evidence[{i}] must be {{view: one of {VIEWS}, observation: str}}")
    return errs


def parse_model_answer(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response (tolerates ```json fences and chatter)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj
