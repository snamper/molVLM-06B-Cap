import base64
import json
from io import BytesIO
from typing import Any, Dict, Optional

from PIL import Image


def load_image_from_bytes(raw: bytes) -> Image.Image:
    """Load an RGB PIL image from raw bytes."""

    image = Image.open(BytesIO(raw))
    return image.convert("RGB")


def load_image_from_base64(data: str) -> Image.Image:
    """Load an RGB PIL image from a base64-encoded string."""

    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return load_image_from_bytes(raw)


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from a text blob."""

    if not text:
        return None

    s = text.strip()
    start = s.find("{")
    if start < 0:
        return None

    depth = 0
    end = -1
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end < 0:
        return None

    candidate = s[start : end + 1]
    try:
        obj = json.loads(candidate)
    except Exception:
        return None

    if isinstance(obj, dict):
        return obj
    return None


def maybe_resize_image(image: Image.Image, max_side: Optional[int]) -> tuple[Image.Image, Dict[str, Any]]:
    if max_side is None:
        return image, {"enabled": False}

    try:
        max_side_int = int(max_side)
    except Exception:
        return image, {"enabled": False}

    if max_side_int <= 0:
        return image, {"enabled": False}

    w, h = image.size
    if max(w, h) <= max_side_int:
        return image, {"enabled": True, "original": [w, h], "resized": [w, h], "scale": 1.0}

    scale = max_side_int / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), resample=Image.LANCZOS)
    return resized, {"enabled": True, "original": [w, h], "resized": [new_w, new_h], "scale": round(scale, 4)}
