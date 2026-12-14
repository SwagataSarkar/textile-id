"""Image loading with the project-wide size cap (longest side 768 px, aspect ratio kept)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 768


def load_rgb(path: str | Path, max_side: int | None = MAX_SIDE) -> Image.Image:
    """Open an image, apply EXIF rotation (phone photos), convert to RGB and cap its longest side."""
    path = Path(path)
    if path.suffix.lower() == ".heic":
        try:
            from pillow_heif import register_heif_opener  # optional: uv add pillow-heif
            register_heif_opener()
        except ImportError as e:
            raise RuntimeError(f"{path} is HEIC; run `uv add pillow-heif` or export as JPEG") from e
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def resized_copy(src: str | Path, dst: str | Path, max_side: int = MAX_SIDE) -> Path:
    """Write a capped JPEG copy of src to dst (skipped if dst is newer than src)."""
    src, dst = Path(src), Path(dst)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    load_rgb(src, max_side).save(dst, "JPEG", quality=92)
    return dst
