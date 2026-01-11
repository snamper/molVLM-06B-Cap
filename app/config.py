import os
from typing import Optional


def get_env_str(name: str, default: str) -> str:
    """Read a string environment variable with a fallback default."""

    value = os.getenv(name)
    return value if value is not None and value != "" else default


def get_env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a fallback default."""

    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_dtype(name: str = "DTYPE") -> Optional[str]:
    """Read model dtype from env; returns 'bf16'/'fp16'/'fp32' or None."""

    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip().lower()
    return value if value in {"bf16", "fp16", "fp32"} else None


def load_settings() -> dict:
    """Load all service settings from environment variables."""

    return {
        "model_id": get_env_str("MODEL_ID", "Jax-dan/SmolVLM-0.6B-Cap"),
        "max_new_tokens": get_env_int("MAX_NEW_TOKENS", 128),
        "default_prompt": get_env_str("DEFAULT_PROMPT", "请用中文描述这张图片，只输出中文。"),
        "concurrency": get_env_int("CONCURRENCY", 1),
        "dtype": get_env_dtype(),
    }
