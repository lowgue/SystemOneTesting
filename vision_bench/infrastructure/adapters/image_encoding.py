"""Shared image encoding for HTTP-based model adapters."""

from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image


def encode_image(image: Image.Image, quality: int | None = None) -> tuple[str, str]:
    """Return a base64 image and its MIME subtype.

    With ``quality=None`` the image is stored as lossless PNG. Otherwise it is
    stored as JPEG using ``quality`` in the inclusive range 1..95. The MIME
    subtype is returned so callers can build data URLs correctly.
    """
    buffer = BytesIO()
    if quality is None:
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii"), "png"
    if isinstance(quality, bool) or not 1 <= quality <= 95:
        raise ValueError("image quality must be between 1 and 95")
    jpeg_image = image if image.mode in {"RGB", "L"} else image.convert("RGB")
    jpeg_image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii"), "jpeg"
