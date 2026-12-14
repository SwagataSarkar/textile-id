"""The identification prompt and the training target built from a labeled saree."""
from __future__ import annotations

import json

from .data import Saree
from .schema import OUTPUT_KEYS, STYLE_REGIONS, STYLES, VIEW_DESCRIPTIONS, VIEWS


def identification_prompt(views: list[str]) -> str:
    photo_lines = "\n".join(f"- Photo {i + 1} ({v}): {VIEW_DESCRIPTIONS[v]}" for i, v in enumerate(views))
    return (
        "You are identifying an Indian handloom saree from photos.\n"
        f"{photo_lines}\n\n"
        f"Choose style from: {', '.join(STYLES)}.\n"
        "Answer with one JSON object and nothing else, with keys "
        f"{', '.join(OUTPUT_KEYS)}.\n"
        "- technique and motifs: lists of short names, only what is visible.\n"
        "- confidence: low, medium or high.\n"
        "- visual_evidence: list of {\"view\": one of "
        f"{', '.join(VIEWS)}, \"observation\": what you can see}}. Cite only things visible in the "
        "photos, never facts that need a burn test, a receipt or a lab."
    )


def target_confidence(s: Saree) -> str:
    """Stub mapping from label quality to the confidence the model should learn to state."""
    tier, conf = s.meta.get("provenance_tier", ""), s.meta.get("labeler_confidence", "")
    if tier in ("A", "B") and conf == "3":
        return "high"
    if conf == "1" or tier == "D":
        return "low"
    return "medium"


def target_answer(s: Saree) -> dict:
    evidence = []
    for item in s.get_list("visual_evidence"):
        view, _, obs = item.partition(":")
        view = view.strip()
        if view in VIEWS and obs.strip() and view in s.photos:
            evidence.append({"view": view, "observation": obs.strip()})
    region = s.meta.get("region", "")
    if not region or region in ("Unknown", "Other region"):
        region = STYLE_REGIONS.get(s.style, "unknown")
    return {
        "style": s.style,
        "technique": s.get_list("technique"),
        "motifs": s.get_list("motifs"),
        "region": region,
        "confidence": target_confidence(s),
        "visual_evidence": evidence,
    }


def chat_example(s: Saree, image_paths: list[str], views: list[str]) -> dict:
    """One JSONL row in the mlx_vlm.train format: images + messages."""
    return {
        "images": image_paths,
        "messages": [
            {"role": "user", "content": identification_prompt(views)},
            {"role": "assistant", "content": json.dumps(target_answer(s), ensure_ascii=False)},
        ],
    }
