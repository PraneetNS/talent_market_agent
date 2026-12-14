"""Inspect a small sample of live results before using the tool in a graph."""

import sys
from pathlib import Path

# Make the source package available when running the script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scout.tools import dedupe_postings, search_jobs


def main() -> int:
    """Show whether the search returned usable job and salary evidence."""
    results = search_jobs.invoke(
        {"what": "Data Analyst", "where": "Bangalore", "country": "in"}
    )
    if isinstance(results, dict):
        print(results["error"], file=sys.stderr)
        return 1

    print(f"Results: {len(results)}")
    for posting in results[:3]:
        print(
            f'{posting["title"]} | {posting["company"]} | '
            f'salary_min={posting["salary_min"]}, salary_max={posting["salary_max"]}, '
            f'currency={posting["currency"]}, salary_period={posting["salary_period"]}, '
            f'salary_is_predicted={posting["salary_is_predicted"]}'
        )
    print(f"After deduplication: {len(dedupe_postings(results))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
