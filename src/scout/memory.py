"""Remember each user's last search location and reporting currency."""

import os
import sqlite3
from functools import lru_cache

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

try:
    from langgraph.store.sqlite import SqliteStore
except ImportError:
    SqliteStore = None


@lru_cache(maxsize=1)
def get_store() -> BaseStore:
    """Keep preferences across processes when the SQLite adapter is installed."""
    if SqliteStore is None:
        return InMemoryStore()
    connection = sqlite3.connect(
        os.getenv("SCOUT_MEMORY_DB", "scout_memory.db"), check_same_thread=False, isolation_level=None
    )
    try:
        store = SqliteStore(connection)
        store.setup()
    except Exception:
        connection.close()
        raise
    return store


def _namespace(user_id: str) -> tuple[str, str]:
    return ("preferences", user_id)


def load_location(store: BaseStore | None, user_id: str | None) -> str:
    """Return the saved location, or an empty string when none exists."""
    if store is None or not user_id:
        return ""
    item = store.get(_namespace(user_id), "profile")
    return (item.value.get("location", "") if item else "").strip()


def save_location(store: BaseStore | None, user_id: str | None, location: str) -> None:
    """Save the location a user actually searched."""
    if store is not None and user_id and location.strip():
        store.put(_namespace(user_id), "profile", {"location": location.strip()})


def load_currency(store: BaseStore | None, user_id: str | None) -> str:
    """Retrieve only the reporting currency for the requested user."""
    if store is None or not user_id:
        return ""
    item = store.get(_namespace(user_id), "currency")
    return item.value["currency"] if item else ""


def save_currency(store: BaseStore | None, user_id: str | None, currency: str) -> None:
    """Remember explicitly chosen currencies without overwriting location memory."""
    currency = currency.strip().upper()
    if store is not None and user_id and currency:
        store.put(_namespace(user_id), "currency", {"currency": currency})


def clear_currency(store: BaseStore, user_id: str) -> None:
    """Remove the reporting preference while preserving the saved location."""
    store.delete(_namespace(user_id), "currency")


def clear_preferences(store: BaseStore, user_id: str) -> None:
    """Forget everything saved for this user."""
    store.delete(_namespace(user_id), "profile")
    clear_currency(store, user_id)


def resolve_report_currency(
    stated: str | None, saved: str | None, local: str | None
) -> tuple[str | None, str | None]:
    """Keep the current request authoritative and use local pay as the final default."""
    stated, saved, local = ((value or "").strip().upper() for value in (stated, saved, local))
    if stated:
        return stated, f"Saved your currency preference: {stated}"
    if saved:
        return saved, f"Currency taken from your saved preference: {saved}."
    if local:
        return local, f"Currency assumed to be {local} based on location"
    return None, None
