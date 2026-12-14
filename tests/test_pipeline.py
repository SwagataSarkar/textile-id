"""End-to-end checks on a tiny synthetic dataset. No model downloads, no GPU, runs on Linux or macOS."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from textile_id.baseline import ColorHistogramEmbedder, embed_with_cache, fit_and_evaluate, saree_features
from textile_id.data import load_sarees, load_split_assignment, validate
from textile_id.images import load_rgb
from textile_id.knowledge import chunk_folder, load_into_chroma, style_context
from textile_id.prompting import chat_example, target_answer
from textile_id.schema import OUTPUT_KEYS, STYLES, VIEWS, parse_model_answer, validate_output

REPO = Path(__file__).resolve().parents[1]


def run(script, *args):
    subprocess.run([sys.executable, str(REPO / "scripts" / script), *map(str, args)], check=True, cwd=REPO)


@pytest.fixture(scope="module")
def dummy(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    run("make_dummy_dataset.py", root, "--per-class", 14, "--sources", 10)
    run("prepare_data.py", "--data", root)
    return root


def test_layout_and_validation(dummy):
    sarees = load_sarees(dummy)
    assert len(sarees) == 14 * len(STYLES)
    assert all(set(s.photos) == set(VIEWS) for s in sarees)
    errors, warnings = validate(sarees, dummy)
    assert errors == [] and warnings == []


def test_validation_catches_problems(dummy, tmp_path):
    import shutil
    root = tmp_path / "d"
    shutil.copytree(dummy, root)
    (root / "sarees" / "kanjivaram_000" / "reverse.jpg").unlink()
    rows = list(csv.DictReader(open(root / "metadata.csv")))
    rows[1]["style"] = "Kanchi"
    with open(root / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    errors, warnings = validate(load_sarees(root), root)
    assert any("unknown style" in e for e in errors)
    assert any("missing views ['reverse']" in w for w in warnings)


def test_splits_are_saree_and_source_disjoint(dummy):
    rows = list(csv.DictReader(open(dummy / "splits.csv")))
    assert len(rows) == 14 * len(STYLES) * len(VIEWS)
    split_of_saree = load_split_assignment(dummy / "splits.csv")
    split_of_source = {}
    for r in rows:
        assert split_of_source.setdefault(r["source_id"], r["split"]) == r["split"]
    assert set(split_of_saree.values()) <= {"train", "val", "test"}
    assert "train" in split_of_saree.values()


def test_baseline_beats_chance_and_writes_confusion_matrix(dummy, tmp_path):
    sarees = load_sarees(dummy)
    split_of = load_split_assignment(dummy / "splits.csv")
    emb = ColorHistogramEmbedder()
    paths = sorted({p for s in sarees for p in s.photos.values()})
    vecs = embed_with_cache(paths, emb, tmp_path / "emb.npz")
    assert (tmp_path / "emb.npz").exists()
    by = {sp: [s for s in sarees if split_of[s.saree_id] == sp] for sp in ("train", "val", "test")}
    import numpy as np
    XY = {sp: (saree_features(ss, vecs, emb.dim), np.array([s.style for s in ss])) for sp, ss in by.items()}
    ev = "test" if len(by["test"]) else "val"
    m = fit_and_evaluate(*XY["train"], *XY[ev], tmp_path / "run")
    assert m["balanced_accuracy"] > 2 / len(STYLES)  # synthetic classes are easy; chance is 1/6
    for f in ("metrics.json", "confusion_matrix.csv", "confusion_matrix.png", "classifier.joblib"):
        assert (tmp_path / "run" / f).exists()
    assert sum(map(sum, m["confusion_matrix"])) == len(XY[ev][1])


def test_baseline_script(dummy, tmp_path):
    run("siglip_baseline.py", "--data", dummy, "--embedder", "color-histogram", "--out", tmp_path / "b")
    assert json.loads((tmp_path / "b" / "metrics.json").read_text())["labels"]


def test_lora_dataset(dummy):
    run("build_lora_dataset.py", "--data", dummy)
    rows = [json.loads(l) for l in open(dummy / "lora" / "train.jsonl")]
    assert rows
    r = rows[0]
    assert len(r["images"]) == 4 and all(Path(p).exists() for p in r["images"])
    assert max(load_rgb(r["images"][0], None).size) <= 768
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"]
    answer = parse_model_answer(r["messages"][1]["content"])
    assert list(answer) == OUTPUT_KEYS
    assert validate_output(answer) == []
    assert (dummy / "lora" / "valid.jsonl").exists()


def test_output_validation():
    good = {"style": "Patola", "technique": ["Double ikat"], "motifs": ["narikunj"], "region": "Patan, Gujarat",
            "confidence": "high", "visual_evidence": [{"view": "closeup", "observation": "warp and weft both stepped"}]}
    assert validate_output(good) == []
    assert parse_model_answer("```json\n" + json.dumps(good) + "\n```") == good
    bad = dict(good, style="Kanchi", confidence="0.9", visual_evidence=[{"view": "label", "observation": "x"}])
    errs = validate_output(bad)
    assert len(errs) == 3


def test_target_answer_drops_evidence_for_missing_views(dummy):
    s = load_sarees(dummy)[0]
    del s.photos["closeup"]
    ans = target_answer(s)
    assert all(e["view"] != "closeup" for e in ans["visual_evidence"])
    assert chat_example(s, ["a.jpg"], ["drape"])["images"] == ["a.jpg"]


def test_style_profiles_into_chroma():
    import chromadb
    from chromadb.api.types import EmbeddingFunction

    class FakeEF(EmbeddingFunction):
        def __init__(self):
            pass

        def __call__(self, input):
            import numpy as np
            return [np.array([t.lower().count(w) for w in ("zari", "ikat", "border", "warp", "weft", "pallu", "motif", "silk")],
                             dtype=np.float32) + 0.01 for t in input]

        @staticmethod
        def name():
            return "fake-test"

    chunks = chunk_folder(REPO / "style_profiles" / "v1")
    styles = {c.metadata["style"] for c in chunks}
    assert {"kanjivaram", "banarasi", "paithani", "patola", "pochampally_ikat", "patola_vs_pochampally"} <= styles
    sections = {c.metadata["section"] for c in chunks if c.metadata["style"] == "kanjivaram"}
    assert {"technique", "cues_by_photo_type", "common_confusions"} <= sections
    assert len({c.id for c in chunks}) == len(chunks)

    col = load_into_chroma(chunks, chromadb.EphemeralClient(), embedding_function=FakeEF())
    assert col.count() == len(chunks)
    docs = style_context(col, "patola")
    assert any("Telling Patola from Pochampally" in d for d in docs)
    hits = style_context(col, "kanjivaram", query="border join", n=2)
    assert len(hits) == 2 and all("Kanjivaram" in h for h in hits)
