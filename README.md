# textile-id

Identify Indian handloom sarees from photos and explain the identification (technique, motifs,
region, visual evidence), not just give a label.

v1 classes: Kanjivaram, Banarasi, Paithani, Patola (Patan double ikat only), Pochampally ikat, and
a reject class "Other handloom / other ikat". Patola vs. Pochampally is the deliberately hard pair.

The model answers in this JSON format:

```json
{"style": "Patola", "technique": ["Double ikat"], "motifs": ["narikunj"],
 "region": "Patan, Gujarat", "confidence": "high",
 "visual_evidence": [{"view": "closeup", "observation": "both warp and weft step in colour at motif edges"}]}
```

Build order: SigLIP baseline → LoRA identification → explanations grounded in the style
profiles → evaluation (confusion matrix plus a blind check that cited evidence is in the image).

## Setup on the Mac (M4 Pro, 24 GB)

1. Install [uv](https://docs.astral.sh/uv/) and clone the repo:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   git clone https://github.com/SwagataSarkar/textile-id.git && cd textile-id
   ```

2. Create the environment. uv reads `.python-version` (3.12), downloads Python if needed and
   installs everything from `uv.lock`, including MLX and mlx-vlm on macOS:

   ```bash
   uv sync
   ```

3. Install Label Studio as its own tool, so its many pinned dependencies stay out of the
   project environment:

   ```bash
   uv tool install label-studio
   ```

4. Download the models (about 3 GB for the 4B VLM and 1–2 GB for SigLIP, into
   `~/.cache/huggingface`). Add `--8b` when you are ready for final runs.

   ```bash
   uv run scripts/download_models.py
   ```

   Repo ids are in `src/textile_id/models.py`: `mlx-community/Qwen3-VL-4B-Instruct-4bit`,
   `mlx-community/Qwen3-VL-8B-Instruct-4bit` and `google/siglip2-so400m-patch16-384`. If one has
   moved, override it with `TEXTILE_VLM_4B`, `TEXTILE_VLM_8B` or `TEXTILE_SIGLIP`.

5. Smoke-test the VLM on any photo:

   ```bash
   uv run scripts/vlm_smoke_test.py ~/Pictures/some_saree.jpg
   ```

   It prints a description, the time taken and peak memory (expect roughly 4–6 GB for the 4B
   model).

6. Run the tests. They build a tiny synthetic dataset and run the whole pipeline without models:

   ```bash
   uv run pytest
   ```

## Data

One folder per saree with four photos (drape, pallu, weave close-up front, weave close-up back)
and one `data/metadata.csv` row per saree. See [data/README.md](data/README.md) for the columns and
[data/metadata_template.csv](data/metadata_template.csv) for an example row.

```bash
uv run scripts/prepare_data.py          # checks layout, writes data/photos.csv and data/splits.csv
```

Splits are made by `labeling/make_splits.py`: every photo of a saree, and every saree from one
source, stays in one split. Never split by individual photo.

### Labeling in Label Studio

```bash
uv run scripts/make_label_studio_tasks.py > data/label_studio_tasks.json
LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data" label-studio start
```

In the browser: create a project, paste `labeling/label_studio_config.xml` under Labeling
Interface, add a Local files source storage with path `$PWD/data/sarees` (Settings → Cloud
Storage), then import `data/label_studio_tasks.json`. One task is one saree with its four photos.

There is no converter from the Label Studio export back to `metadata.csv` yet; that is the next
piece of glue once a few sarees are labeled.

## Pipeline

| Step | Command | Output |
| --- | --- | --- |
| Baseline | `uv run scripts/siglip_baseline.py` | `runs/baseline/<time>/` metrics.json, confusion_matrix.png/.csv, classifier.joblib |
| LoRA data | `uv run scripts/build_lora_dataset.py` | `data/lora/{train,valid,test}.jsonl`, photos capped at 768 px |
| LoRA training | `uv run python -m mlx_vlm.train -c configs/lora_qwen3vl_4b.yaml` | `adapters/qwen3vl-4b-sft/` |
| Style knowledge base | `uv run scripts/load_style_profiles.py --query "zigzag border join"` | `data/chroma/` |

Notes:

- **Baseline.** Each photo is embedded with SigLIP (on the Mac's GPU through PyTorch MPS) and the
  four view embeddings are concatenated per saree. Logistic regression picks its regularisation on
  val and reports on test. By default only handloom sarees with a definite style are used; add
  `--looms Handloom,Powerloom,"Printed imitation"` to include imitations. Embeddings are cached
  in `data/cache/`, so reruns are fast.
- **LoRA.** The config is a stub to start from: batch size 1, gradient accumulation 8, gradient
  checkpointing, loss on the answer only, and `max_memory_gb: 20` so a run saves and stops rather
  than swapping. Check it without training with `--dry-run`. For final runs, copy the config and
  point `model` at the 8B checkpoint.
- **Style profiles.** `style_profiles/v1/` is a copy of the Markdown export of the "Saree style
  profiles v1" doc. Each profile section becomes one Chroma chunk tagged with its style and
  section; `textile_id.knowledge.style_context()` returns the chunks for a predicted style (and
  the Patola vs. Pochampally guide for those two). Chroma downloads its small default embedding
  model on first use.

## Layout

```
configs/            LoRA training config
data/               photos and generated files (git-ignored, see data/README.md)
labeling/           Label Studio config and the saree/source-disjoint split script
scripts/            command-line entry points (above)
src/textile_id/     schema (classes, views, output format), data loading, baseline, prompts, Chroma
style_profiles/v1/  one-page profile per style, used as grounding text
tests/              synthetic-data tests for the whole pipeline
```
