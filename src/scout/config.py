"""Read settings from a predictable location regardless of the working directory."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or "gemini-3.5-flash-lite"
# Use one documented nationwide market if clarification leaves the location blank.
DEFAULT_COUNTRY = "us"


def get_required_setting(name: str) -> str:
    """Validate credentials only when their integration is used."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required setting {name}. Add it to .env.")
    return value
