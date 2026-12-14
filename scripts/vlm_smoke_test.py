"""Smoke test: load the VLM with MLX and describe one image. macOS / Apple silicon only.

    uv run scripts/vlm_smoke_test.py path/to/photo.jpg
    uv run scripts/vlm_smoke_test.py photo.jpg --model mlx-community/Qwen3-VL-8B-Instruct-4bit
    uv run scripts/vlm_smoke_test.py photo.jpg --prompt "Is this handloom or powerloom? Why?"

Success = it prints a sensible description, the time taken and peak memory.
"""
import argparse
import sys
import time

from textile_id import models
from textile_id.images import MAX_SIDE, load_rgb

DEFAULT_PROMPT = (
    "Describe this textile in detail: colours, motifs, border and pallu, and anything you can see "
    "about how it was woven. If it looks like an Indian saree, say which style you think it is and why."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=models.VLM_DEFAULT)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    a = ap.parse_args()

    try:
        import mlx.core as mx
        from mlx_vlm import generate, load
        from mlx_vlm.prompt_utils import apply_chat_template
    except ImportError:
        sys.exit("mlx / mlx-vlm are not installed. They only install on macOS with Apple silicon.")

    t0 = time.time()
    model, processor = load(a.model)
    print(f"loaded {a.model} in {time.time() - t0:.1f}s", flush=True)

    image = load_rgb(a.image, a.max_side)
    prompt = apply_chat_template(processor, model.config, a.prompt, num_images=1)
    t0 = time.time()
    out = generate(model, processor, prompt, [image], max_tokens=a.max_tokens, temperature=0.0, verbose=False)
    text = getattr(out, "text", out)
    dt = time.time() - t0

    print("\n" + text.strip() + "\n")
    print(f"generation: {dt:.1f}s for image {image.size[0]}x{image.size[1]}")
    peak = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory", None)
    if peak:
        print(f"peak memory: {peak() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
