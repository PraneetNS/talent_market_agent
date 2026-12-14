# Talent Market Scout Agent — Technical Write-Up

## Architecture

The CLI and Streamlit app share a LangGraph state machine. Gemini parses hiring requests, proposes searches, classifies postings, and drafts prose. Python filters titles and locations, deduplicates Adzuna results, and calculates evidence counts, salaries, and outlook labels. US county matching is a disclosed metro heuristic. Thin searches can widen the posting window and then widen the location to its parent region. JSON and Markdown come from the same validated brief.

SQLite saves only each user ID's last search location and explicitly chosen reporting currency. Set `SCOUT_MEMORY_DB` to choose the file, which defaults to `scout_memory.db`. If the adapter is unavailable, preferences are in memory. The CLI uses `--user-id` (default `default`) and clears both values with `--forget-preferences`. The web sidebar offers the same clearing operation. Paused graph state still uses an in-memory checkpointer.

## Human-in-the-loop

The Bangalore sample goes straight to search. The Texas sample first asks for the engineering discipline and city, then resumes on the same thread. Plan review is a separate opt-in pause through `--review-plan` or the sidebar checkbox. It lets users approve or edit title variants, location, date window, and posting target before fetching. Approval and edits are recorded in the brief.

## Failure modes

The current reporting-currency request takes precedence over a saved preference, then the search-country default. Adzuna's currency, or the search-country currency when absent, identifies the salary data. Plausibility is checked in that data currency. The brief gives the dated Frankfurter/ECB rate for conversions. If lookup fails, it keeps the original currency and discloses the failure.

Posting data measures demand. Python applies unvalidated outlook heuristics in order. With no relevant postings, the neutral label is Competitive and the reason is unassessed. Hard to fill applies at a median age of 21 days or more, or to thin evidence with fewer than 15 postings. Favourable requires fewer than 60 postings and 30 employers, at least 70% of dated postings from the last 14 days, and median age at most 10 days. Otherwise the label is Competitive. Gemini explains the given rule using measured signals.

Descriptions are truncated, location hierarchies can miss nearby places, and county scope can cover more territory than a city's labour market. Reaching the fetch cap makes counts a lower bound. SQLite preferences last as long as the underlying file, while an application restart loses paused threads.

## What's next

Use labelled relevance and original salary data to evaluate the filters and pay adjustments. Evaluate outlook rules against hiring outcomes before treating them as predictions.
