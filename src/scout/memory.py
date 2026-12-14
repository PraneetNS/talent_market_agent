"""Remember each user's last search location between runs."""

from functools import lru_cache

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore


@lru_cache(maxsize=1)
def get_store() -> InMemoryStore:
    """Share one in-process store so every session sees the same saved preferences."""
    return InMemoryStore()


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


def clear_preferences(store: BaseStore, user_id: str) -> None:
    """Forget everything saved for this user."""
    store.delete(_namespace(user_id), "profile")
