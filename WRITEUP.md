# Talent Market Scout Agent

## Architecture

A LangGraph run starts from a role and location, either from the CLI or from the Streamlit page in `app.py`. The graph deduplicates Adzuna results and requires both a title match and a location match. An exact alias in the area hierarchy can identify a county, which the filter uses as a disclosed metro heuristic. When fewer than 30 results match, the window grows from 30 to 60 days, then to 90 days with the containing region. Gemini checks occupational fit in batches, while Python calculates counts, salary, recency, and confidence. A small in-process store remembers each user's last location, and an optional fallback model takes over if the primary one stays rate limited.

The Bangalore sample retrieved 130 postings. Of those, 61 matched the title and location, and analysis confirmed 60. Only four confirmed postings disclosed salary, so the brief withheld the band. An earlier Austin run counted Oracle and Oracle Corporation separately, so employer grouping now strips legal suffixes.

## Human-in-the-loop

Both pauses work in the CLI and in the web page, using the same graph. The clarification pause asks about an ambiguous role or location. The Texas sample paused, resumed with the same thread ID, and confirmed 101 postings with a medium-confidence pay band from 15 disclosed salaries. The plan pause is opt-in (`--review-plan` or the sidebar checkbox) so clear requests go straight through. It lets the reviewer approve or edit title variants, location, date window, and posting target before the first fetch. Approving unchanged confirmed 145 of 183 postings. Removing one variant and setting 14 days confirmed 132 of 180, and the brief recorded the edit. Invalid edits keep the old value and are noted. Both interrupting nodes defer work until resume, so replay has no duplicate effects. Headless UI tests drove a clear run, a clarification run, and a plan approval run against the live APIs.

## Failure modes

Unusual titles can be missed before analysis, and short Adzuna descriptions hide skills, so skill shares are lower bounds. Geographic matching depends on area data and Gemini's aliases. A county can exceed a city's labor market. When the fetch cap is reached, counts are a lower bound. The outlook uses posting demand alone. A public deployment spends the owner's API keys, so the app caps runs per session and can require an access code, but these are soft limits, not per-user billing. The checkpointer and store are in memory, so a hosting restart loses any paused run and saved locations.

The Belagavi diagnosis showed narrow title variants missing titles such as Embedded Engr II and Embedded Developer. The filter now normalizes synonyms and plurals on both sides, and the planner must include a broad variant. The rerun planned Embedded Engineer, Rust Embedded Engineer, and Firmware Engineer, and 87 of 149 postings passed against 25 before. That is not like-for-like, because the rerun fell back to Karnataka and fetched a different set.

All live outlook checks showed Competitive, including Machine Learning Engineer in Bangalore (70 postings, 52 employers, 9% pay disclosed) and Warehouse Associate in Chicago (60 postings, 27 employers, 73% pay disclosed). Marine Biologist in Mumbai found no relevant postings, so Competitive was a neutral default. The label did not vary in practice.

## What's next

Compare rejected titles and extracted skills with a manually labelled sample before changing the relevance threshold, check salary-unit corrections against the original ads, and add durable checkpoints and per-user limits if the app needs to survive restarts or heavier public use.
