"""Download model checkpoints into the Hugging Face cache (~/.cache/huggingface/hub).

    uv run scripts/download_models.py            # 4B VLM + SigLIP (what you need to start)
    uv run scripts/download_models.py --8b       # also the 8B VLM for final runs
    uv run scripts/download_models.py --only siglip

Repo ids live in src/textile_id/models.py and can be overridden with env vars
(TEXTILE_VLM_4B, TEXTILE_VLM_8B, TEXTILE_SIGLIP).
"""
import argparse
import sys

from huggingface_hub import snapshot_download

from textile_id import models

# Skip framework duplicates we never load (e.g. TF/Flax weights on the SigLIP repo).
IGNORE = ["*.msgpack", "*.h5", "*.ot", "tf_model*", "flax_model*", "*.onnx"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--8b", dest="with_8b", action="store_true", help="also download the 8B VLM")
    ap.add_argument("--only", choices=sorted(models.ALL), action="append", help="download only these")
    a = ap.parse_args()

    wanted = a.only or ["vlm-4b", "siglip"] + (["vlm-8b"] if a.with_8b else [])
    failed = []
    for key in wanted:
        repo = models.ALL[key]
        print(f"==> {key}: {repo}", flush=True)
        try:
            path = snapshot_download(repo, ignore_patterns=IGNORE)
            print(f"    cached at {path}")
        except Exception as e:  # keep going so one bad id doesn't block the rest
            print(f"    FAILED: {e}", file=sys.stderr)
            failed.append(key)
    if failed:
        sys.exit(f"failed: {failed}. Check the repo id on huggingface.co and override it with the env var.")


if __name__ == "__main__":
    main()
