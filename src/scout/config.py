"""Read settings from a predictable location regardless of the working directory."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Hosting platforms inject real environment variables, which must win over .env.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

LLM_MODEL = os.getenv("LLM_MODEL", "").strip() or "gemini-3.5-flash-lite"
# Optional second model, used only after the primary model keeps hitting rate limits.
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "").strip()
REQUIRED_SETTINGS = ("GEMINI_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
# Use one documented nationwide market if clarification leaves the location blank.
DEFAULT_COUNTRY = "us"


def get_required_setting(name: str) -> str:
    """Validate credentials only when their integration is used."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required setting {name}. Add it to .env.")
    return value


def missing_settings() -> list[str]:
    """Report only the names of unset credentials so values are never exposed."""
    return [name for name in REQUIRED_SETTINGS if not os.getenv(name, "").strip()]
