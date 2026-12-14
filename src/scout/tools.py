"""Translate job-search responses into evidence the graph can use directly."""

from time import sleep

import httpx
from langchain_core.tools import tool

from .config import get_required_setting
from .schemas import Posting


@tool
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> list[dict] | dict:
    """Find recent Adzuna job postings to support a hiring market brief.

    Args:
        what: Job title or search keywords.
        where: City, region, or other location to search.
        country: Adzuna country code, such as in, us, or gb.
        max_days_old: Maximum posting age in days.
        results_per_page: Number of postings to request on this page.
        page: One-based page number.

    Returns:
        Normalized postings, or an error and empty results if the search fails.
    """
    country = country.strip().lower()
    if len(country) != 2 or not country.isascii() or not country.isalpha():
        return {"error": "Use a two-letter Adzuna country code.", "results": []}

    try:
        app_id = get_required_setting("ADZUNA_APP_ID")
        app_key = get_required_setting("ADZUNA_APP_KEY")
    except RuntimeError as error:
        return {"error": str(error), "results": []}

    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": what,
        "where": where,
        "results_per_page": results_per_page,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }

    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            response = httpx.get(url, params=params, timeout=15)
        except httpx.TimeoutException:
            message = "Adzuna job search timed out."
        except httpx.RequestError:
            return {"error": "Could not connect to the Adzuna job search API.", "results": []}
        else:
            status = response.status_code
            if response.is_success:
                try:
                    results = response.json()["results"]
                    if not isinstance(results, list):
                        raise ValueError("Expected a results list.")
                    return [_normalize_posting(posting) for posting in results]
                except (AttributeError, KeyError, TypeError, ValueError):
                    return {"error": "Adzuna returned an invalid job search response.", "results": []}

            # HTTP statuses explain the failure without exposing the credential-bearing URL.
            if status == 400:
                return {"error": "[fatal] Adzuna rejected the search parameters (HTTP 400).", "results": []}
            if status in (401, 403):
                return {
                    "error": f"[fatal] Adzuna rejected the credentials or access (HTTP {status}).",
                    "results": [],
                }
            message = f"Adzuna job search failed with HTTP {status}."
            if status != 429 and not 500 <= status <= 599:
                return {"error": message, "results": []}

        if attempt < max_retries:
            sleep(2**attempt)

    return {"error": message, "results": []}


def _normalize_posting(posting: dict) -> dict:
    """Keep salary units and provenance explicit when flattening an Adzuna result."""
    salary_min = posting.get("salary_min")
    salary_max = posting.get("salary_max")
    has_salary = salary_min is not None or salary_max is not None

    return Posting(
        id=str(posting["id"]),
        title=posting["title"],
        company=(posting.get("company") or {}).get("display_name") or "",
        location=(posting.get("location") or {}).get("display_name") or "",
        location_area=(posting.get("location") or {}).get("area") or [],
        description=posting.get("description") or "",
        salary_min=salary_min,
        salary_max=salary_max,
        currency=posting.get("currency"),
        salary_period="year" if has_salary else None,
        salary_is_predicted=posting.get("salary_is_predicted") or False,
        created=posting.get("created"),
        url=posting.get("redirect_url"),
    ).model_dump()


def dedupe_postings(postings: list[dict]) -> list[dict]:
    """Keep overlapping searches from counting the same role more than once."""
    seen = set()
    unique_postings = []
    for posting in postings:
        key = (
            posting["title"].lower(),
            posting["company"].lower(),
            posting["location"].lower(),
        )
        if key not in seen:
            seen.add(key)
            unique_postings.append(posting)
    return unique_postings
