# Talent Market Scout Agent

## What it does

Talent Market Scout turns a hiring request into a market brief based on live Adzuna job postings. It asks for clarification when the role or location is ambiguous, then searches the agreed market and discloses any geographic fallback. Google Gemini reads requests and posting text, while Python calculates the counts, pay statistics, and confidence levels. The CLI prints the brief and can save the brief and clarification answers for review.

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
    plan --> approve[approve_plan]
    approve -->|Review off| fetch[fetch]
    approve -->|Review on| plan_pause["Interrupt for plan approval"]
    plan_pause -->|Resume with approval or edits| fetch
    fetch --> enough[check_enough]
    enough --> check_route{route_after_check}
    check_route -->|Sparse and retry available| broaden[broaden]
    broaden --> fetch
    check_route -->|Enough, retries spent, or fatal API error| analysis[start_analysis]
    analysis --> fanout{fan_out_batches}
    fanout -->|Send per batch| batch[analyse_batch]
    fanout -->|No title and location matches| merge[merge_analysis]
    batch -->|Reduce batch results| merge
    merge --> brief
    brief --> finish([End])
```

The graph can pause for clarification before planning and for an optional plan review before the first search. Both pauses resume on the same thread. If the search later broadens, the brief discloses the wider scope. The CLI initializes each top-level field. The table also shows the location fields nested in the search plan and retrieved postings.

| ScoutState field | Type | Why it exists | Node that writes it |
| --- | --- | --- | --- |
| `raw_input` | `str` | Preserves the hiring request as entered. | CLI only |
| `request` | `HiringRequest \| None` | Carries the parsed role, geography, and hiring constraints. | `intake`, `refine_request`, `plan` |
| `needs_clarification` | `bool` | Routes ambiguous requests to the user. | `check_clarity` |
| `clarifying_questions` | `list[str]` | Records the questions presented in the CLI. | `check_clarity` |
| `clarifying_answers` | `list[str]` | Carries the answers into refinement and the brief. | `clarify` |
| `search_plan` | `SearchPlan \| None` | Stores the role variants, geography, date window, and posting target. | `plan`, `approve_plan`, `broaden` |
| `search_plan.location_aliases` | `list[str]` | Lists spellings of the effective search location. | `plan`, `approve_plan`, `broaden` |
| `search_plan.broader_location` | `str` | Stores the optional state or regional fallback. | `plan`, `approve_plan` |
| `search_plan.location_widened` | `bool` | Marks when the brief covers the wider region. | `plan`, `approve_plan`, `broaden` |
| `postings` | `list[Posting]` | Retains deduplicated results across searches. | `fetch` |
| `postings[].location_area` | `list[str]` | Retains Adzuna's geographic hierarchy for scope checks. | `fetch` through the Adzuna tool |
| `retry_count` | `int` | Caps broadening at two retries. | `broaden` |
| `enough_postings` | `bool` | Stops broadening once at least 30 postings match the title and location. | `check_enough` |
| `batch_results` | `Annotated[list[BatchAnalysis], operator.add]` | Collects parallel batch results using a list reducer. | `analyse_batch` |
| `merged_analysis` | `dict \| None` | Stores the combined evidence used to draft the brief. | `merge_analysis` |
| `brief` | `MarketBrief \| None` | Gives the CLI a validated result to display and export. | `write_brief` |
| `assumptions` | `Annotated[list[str], operator.add]` | Accumulates defaults, search changes, and evidence limits. | `refine_request`, `plan`, `approve_plan`, `broaden`, `check_enough`, `merge_analysis`, `write_brief` |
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
python scripts/run_cli.py "Data Analyst, Bangalore, report salaries in USD" --user-id demo
python scripts/run_cli.py x --user-id demo --forget-preferences
python scripts/run_cli.py "Data Analyst, Bangalore" --review-plan
python scripts/run_cli.py "Engineer, Texas" --save-dir samples/my_run
python scripts/test_analysis.py
python scripts/test_edge_cases.py
python scripts/test_ui.py
```

At a clarification pause, type one answer per question. Blank or vague answers are recorded and the run proceeds with stated assumptions where it can. A request without an identifiable role finishes without a search.

At a plan approval pause, press Enter to approve or type `e` to edit the title variants, location, date window, or posting target. Enter title variants separated by commas. Leave an edit blank to keep the proposed value. The brief records approval, applied edits, and invalid edits that were ignored. The CLI resumes either pause in the same process using its thread ID.

The Markdown brief prints to the terminal. With `--save-dir`, the CLI creates the selected folder and writes `brief.md`, `brief.json`, and `qa.json` there. The two offline test scripts exercise deterministic behavior without API credentials. `test_ui.py` drives the web app against the live APIs.

`--user-id` defaults to `default`. Each ID keeps the last location and explicitly requested reporting currency. A missing location uses the saved one. Reporting currency uses the current request first, then the saved currency, then the search country's currency. `--forget-preferences` clears both preferences for that ID and exits without starting a search.

Preferences are stored in SQLite at `SCOUT_MEMORY_DB`, which defaults to `scout_memory.db` in the working directory. If the SQLite adapter is unavailable, the app uses an in-memory store that resets when the process exits.

## Web UI

```
streamlit run app.py
```

The page takes a hiring request, shows each graph node as it completes in a "Run trace" block, and handles both pauses: a form with one input per clarifying question, and an editable plan form with "Approve plan" and "Apply edits and continue". The finished brief is rendered on the page with `brief.json` and `brief.md` downloads, and recoverable errors appear under "Data issues". Each browser session has its own thread ID, while all sessions share one compiled graph, checkpointer, and store.

The sidebar holds a user ID for saved preferences (default `demo`), a checkbox that turns on the plan review pause, and a button that clears saved location and reporting currency. The CLI and web UI use the same preference rules.

Because a public link spends your API keys, the app has two guards. `MAX_RUNS_PER_SESSION` (default 8) caps runs per browser session and disables the Run button at the cap. If `APP_ACCESS_CODE` is set, nothing is shown until the visitor enters it. If a required key is missing, the page lists the missing variable names only and stops. Real environment variables take priority over `.env`.

`LLM_FALLBACK_MODEL` is optional. If the primary model stays rate limited after three waits, the call switches once to that model.

## Deployment

These steps use Streamlit Community Cloud.

1. Push the repository to a public GitHub repository.
2. Create the app with `app.py` as the main file.
3. In advanced settings, set the Python version to 3.11 or later.
4. Paste secrets as TOML. Use placeholders here and your own values there:

```toml
GEMINI_API_KEY = "your-gemini-key"
ADZUNA_APP_ID = "your-adzuna-id"
ADZUNA_APP_KEY = "your-adzuna-key"
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_FALLBACK_MODEL = "your-fallback-model"
# Optional:
APP_ACCESS_CODE = "choose-a-code"
MAX_RUNS_PER_SESSION = "8"
```

The checkpointer stays in process memory, so a restart loses a paused run. SQLite preferences survive across processes that share the same database file. A host that replaces its filesystem can lose that file. `.streamlit/secrets.toml` is ignored for local use.

## Requirement coverage

| Capability | Where it is implemented |
| --- | --- |
| Typed shared state | `ScoutState` in `src/scout/state.py` |
| Pause and resume with `interrupt` and `Command` | `clarify_node` and `approve_plan_node` in `src/scout/nodes.py`; resume loops in `scripts/run_cli.py` and `app.py` |
| Checkpointer | `build_graph` in `src/scout/graph.py` (`MemorySaver`) |
| Routing decisions | `route_after_clarity`, `route_after_refine`, and `route_after_check` in `src/scout/graph.py` |
| Tool calling | `search_jobs` in `src/scout/tools.py`, called by `fetch_node` |
| Structured output | `invoke_structured` in `src/scout/llm.py` and the models in `src/scout/schemas.py` |
| JSON and Markdown brief | `MarketBrief` in `src/scout/schemas.py`, `brief_to_markdown` in `src/scout/render.py` |
| Sample runs | `samples/` |
| Web UI | `main` in `app.py` |
| Second pause for plan approval | `approve_plan_node` in `src/scout/nodes.py` |
| Parallel batches with `Send` | `fan_out_batches` in `src/scout/graph.py`, `analyse_batch_node` in `src/scout/nodes.py` |
| Retry and fallback model | `invoke_structured` in `src/scout/llm.py` |
| Long-term memory | `src/scout/memory.py`, used by `intake_node` and `plan_node` |

## Sample runs

- [Data Analyst, Bangalore](samples/01_clear_data_analyst_bangalore/) went directly to search. Of 93 postings retrieved, 88 matched the title and location, and analysis confirmed 87.
- [Engineer, Texas](samples/02_ambiguous_engineer_texas/) paused and resumed with Software Engineering and Austin as the answers. Of 138 postings retrieved, 137 matched the title and location. Analysis confirmed 103, including 66 admitted by the Travis County heuristic.
- [Data Analyst, Bangalore, plan approved](samples/03_plan_approved_data_analyst_bangalore/) was run with `--review-plan` and approved unchanged: 183 retrieved, 146 title matches, 145 confirmed.
- [Data Analyst, Bangalore, plan edited](samples/04_plan_edited_data_analyst_bangalore/) dropped the Data Analytics Specialist variant and narrowed the window to 14 days: 180 retrieved, 132 title matches, 132 confirmed. The brief records the edit.

These samples are snapshots of live Adzuna data from 14 December 2026, so counts and pay figures will differ on a later run.

## Key design decisions

- Gemini reads requests, judges posting text, and drafts the narrative. Python computes counts, rates, salary statistics, and confidence.
- Broadening and batch selection require both a title match and a location match. A title must include all meaningful tokens from a variant. A location alias can match an area entry or appear as a whole word in the display location. A strict area match below the state level can also identify a county. The filter accepts other postings in that county as a metro heuristic and discloses those inclusions in the brief. Gemini checks the remaining postings for occupational fit.
- The title filter normalizes role synonyms and trailing plural `s` on both sides. The planner is instructed to include the broadest common title as a variant so a qualifier like Rust does not become mandatory for every match.
- The first retry expands the default 30-day window to 60 days and keeps the requested location. The second brings it to 90 days, adds the plain role as a variant when needed, and uses the broader region when the plan has one. A longer user-approved window stays in force. The brief identifies any wider location.
- Predicted pay is excluded because it comes from the data provider's estimate. Disclosed amounts are annualized. A pay band needs at least five observations.
- Confidence follows the evidence count for each finding. High starts at 50 postings, Medium covers 15–49, and Low covers fewer than 15. Small samples are directional, even if the overall search is larger.
- Annual salary bounds are deliberately wide sanity checks, not market estimates. Below the currency's floor, the code tests hourly annualization first, then monthly annualization. It retains the first plausible value, omits values that still fail, and reports both adjustments. See [the bounds](src/scout/analysis.py).
- Clarification and plan review pause before doing work because LangGraph restarts the node on resume. Plan review is opt-in so routine searches keep their existing flow while reviewers can revise the scope before the first fetch.
- Descriptions sent to Gemini are capped at 600 characters. Up to 200 matches are analysed in one batch to avoid splitting a moderate sample. Larger samples use groups of 100, which fit comfortably in context and keep large requests manageable.
- The CLI caps parallel batch work at three. On a structured Gemini call, a rate-limit or quota error retries the same request after waits of 4, 8, and 16 seconds plus small jitter. Those waits use a separate budget from malformed-output retries.

## Known limitations

- Adzuna returns truncated descriptions. A skill may be absent from the returned text even when it matters to the employer, so skill shares are lower bounds.
- Python assigns the outlook using unvalidated demand-side heuristics. With zero relevant postings, Competitive is a neutral default and the outlook is unassessed. Otherwise Hard to fill wins when median posting age is at least 21 days or thin evidence has fewer than 15 relevant postings. Favourable requires fewer than 60 relevant postings, fewer than 30 employers, at least 70% of dated postings from the last 14 days, and a median age of at most 10 days. Remaining cases are Competitive. These rules measure posting signals and do not establish candidate supply or time-to-hire.
- The title filter can miss unusual titles before Gemini sees them. Location matching depends on Adzuna's area data and the aliases Gemini produced. A nearby suburb can be missed when the data lacks a matching alias or an inferred county. A county can also cover more territory than the city's actual labor market.
- When the fetch cap is reached, the retrieved counts are a lower bound. The agent does not measure the full market size.
- `MemorySaver` is in-process only. If the process exits during a pause, the run is lost.
- Salary data uses Adzuna's currency when available and the search country's currency otherwise. Plausibility checks run in that data currency. When reporting currency differs, the brief labels converted figures with a dated Frankfurter/ECB rate. If lookup fails, it retains the data currency and explains why.
- The graph allows one clarification pause and one optional plan review. If the role remains unknown, it skips searching. If only the location remains unknown, it searches the United States nationwide and records the assumption.
