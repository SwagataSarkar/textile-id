"""Model checkpoints used by the project. Override any of them with the env vars shown."""
import os

# Iterate on 4B 4-bit (about 3 GB); final runs on 8B (about 5 GB in 4-bit, 9 GB in 8-bit).
VLM_4B = os.environ.get("TEXTILE_VLM_4B", "mlx-community/Qwen3-VL-4B-Instruct-4bit")
VLM_8B = os.environ.get("TEXTILE_VLM_8B", "mlx-community/Qwen3-VL-8B-Instruct-4bit")
VLM_DEFAULT = os.environ.get("TEXTILE_VLM", VLM_4B)

# Baseline image encoder. Fallback if this repo id ever moves: google/siglip-so400m-patch14-384
SIGLIP = os.environ.get("TEXTILE_SIGLIP", "google/siglip2-so400m-patch16-384")

ALL = {"vlm-4b": VLM_4B, "vlm-8b": VLM_8B, "siglip": SIGLIP}
