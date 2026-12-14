# Talent Market Scout Agent

## What it does

Talent Market Scout turns a hiring request into a market brief based on live Adzuna job postings. It asks for clarification when the role or location is ambiguous, then searches the agreed market and broadens the date window if coverage is thin. Google Gemini reads requests and posting text, while Python calculates the counts, pay statistics, and confidence levels. The CLI prints the brief and can save the brief and clarification answers for review.

[Project write-up](WRITEUP.md)

## Architecture

```mermaid
flowchart TD
    start([Start]) --> intake[intake]
    intake --> clarity[check_clarity]
    clarity --> clarity_route{route_after_clarity}
    clarity_route -->|Needs clarification| clarify["clarify · interrupt()"]
    clarify -->|Resume with answers| refine[refine_request]
    clarity_route -->|Clear request| plan[plan]
    refine --> refine_route{route_after_refine}
    refine_route -->|Role identified| plan
    refine_route -->|No role identified| brief[write_brief]
    plan --> fetch[fetch]
    fetch --> enough[check_enough]
    enough --> check_route{route_after_check}
    check_route -->|Sparse and retry available| broaden[broaden]
    broaden --> fetch
    check_route -->|Enough, retries spent, or fatal API error| analysis[start_analysis]
    analysis --> fanout{fan_out_batches}
    fanout -->|Send per batch| batch[analyse_batch]
    fanout -->|No title matches| merge[merge_analysis]
    batch -->|Reduce batch results| merge
    merge --> brief
    brief --> finish([End])
```

The CLI initializes every field. The table lists the graph nodes that subsequently write each field.

| ScoutState field | Type | Why it exists | Node that writes it |
| --- | --- | --- | --- |
| `raw_input` | `str` | Preserves the hiring request as entered. | CLI only |
| `request` | `HiringRequest \| None` | Carries the parsed role, geography, and hiring constraints. | `intake`, `refine_request`, `plan` |
| `needs_clarification` | `bool` | Routes ambiguous requests to the user. | `check_clarity` |
| `clarifying_questions` | `list[str]` | Records the questions presented in the CLI. | `check_clarity` |
| `clarifying_answers` | `list[str]` | Carries the answers into refinement and the brief. | `clarify` |
| `search_plan` | `SearchPlan \| None` | Stores the role variants, geography, date window, and posting target. | `plan`, `broaden` |
| `postings` | `list[Posting]` | Retains deduplicated results across searches. | `fetch` |
| `retry_count` | `int` | Caps the number of search-window expansions at two. | `broaden` |
| `enough_postings` | `bool` | Stops broadening once the title filter finds at least 30 postings. | `check_enough` |
| `batch_results` | `Annotated[list[BatchAnalysis], operator.add]` | Collects parallel batch results using a list reducer. | `analyse_batch` |
| `merged_analysis` | `dict \| None` | Stores the combined evidence used to draft the brief. | `merge_analysis` |
| `brief` | `MarketBrief \| None` | Gives the CLI a validated result to display and export. | `write_brief` |
| `assumptions` | `Annotated[list[str], operator.add]` | Accumulates defaults, search changes, and evidence limits. | `refine_request`, `plan`, `broaden`, `check_enough`, `merge_analysis`, `write_brief` |
| `errors` | `Annotated[list[str], operator.add]` | Preserves recoverable search, extraction, and drafting errors. | `fetch`, `analyse_batch`, `write_brief` |

## Setup

Use Python 3.11 or later and run these commands from the `talent-market-scout` directory.

**PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` with `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` from the [Adzuna developer portal](https://developer.adzuna.com/) and `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/app/apikey). The default `LLM_MODEL` is `gemini-3.5-flash-lite`. Keep credentials in the ignored `.env` file.

## How to run

```
python scripts/run_cli.py "Data Analyst, Bangalore"
python scripts/run_cli.py "Engineer, Texas" --save-dir samples/my_run
python scripts/test_analysis.py
python scripts/test_edge_cases.py
```

When prompted, type one answer per question. The CLI resumes the paused graph in the same process using its thread ID. Blank or vague answers are recorded and the run proceeds with stated assumptions where it can. A request without an identifiable role finishes without a search.

The Markdown brief prints to the terminal. With `--save-dir`, the CLI creates the selected folder and writes `brief.md`, `brief.json`, and `qa.json` there. The two test scripts exercise deterministic behavior without API credentials.

## Sample runs

- [Data Analyst, Bangalore](samples/01_clear_data_analyst_bangalore/) went directly to search.
- [Engineer, Texas](samples/02_ambiguous_engineer_texas/) paused and resumed with Software Engineering and Austin as the answers.

These samples are snapshots of live Adzuna data from 14 December 2026, so counts and pay figures will differ on a later run.

## Key design decisions

- Gemini reads requests, judges posting text, and drafts the narrative. Python computes counts, rates, salary statistics, and confidence.
- The title filter requires all meaningful tokens from at least one title variant, ignoring seniority and common connecting words. It controls broadening and batch selection. Gemini then checks the selected posting text, so the title-filter count can differ from the confirmed count.
- Predicted pay is excluded because it comes from the data provider's estimate. Disclosed amounts are annualized. A pay band needs at least five observations.
- Confidence follows the evidence count for each finding. High starts at 50 postings, Medium covers 15–49, and Low covers fewer than 15. Small samples are directional, even if the overall search is larger.
- Annual salary bounds are deliberately wide sanity checks, not market estimates. Below the currency's floor, the code tests hourly annualization first, then monthly annualization. It retains the first plausible value, omits values that still fail, and reports both adjustments. See [the bounds](src/scout/analysis.py).
- `interrupt()` is the first operation in `clarify` because LangGraph restarts the node on resume. Keeping external calls out of that node prevents duplicate side effects.
- Descriptions sent to Gemini are capped at 600 characters. Up to 200 matches are analysed in one batch to avoid splitting a moderate sample. Larger samples use groups of 100, which fit comfortably in context and keep large requests manageable.

## Known limitations

- Adzuna returns truncated descriptions. A skill may be absent from the returned text even when it matters to the employer, so skill shares are lower bounds.
- The hiring outlook uses demand-side posting data. The agent does not measure candidate supply, applicant quality, or time-to-hire directly.
- The title filter can miss unusual titles before Gemini sees them. Location matching depends on Adzuna's search, and a nationwide fallback may include markets with very different pay.
- `MemorySaver` is in-process only. If the process exits during a pause, the run is lost.
- When Adzuna supplies no currency, the agent falls back to the search country or the user's explicit currency. It does not verify each employer's intended currency or convert between currencies.
- The graph allows one clarification pause. If the role remains unknown, it skips searching, and if only the location remains unknown, it searches the United States nationwide and records the assumption.
