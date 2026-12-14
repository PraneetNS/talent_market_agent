# Talent Market Scout Agent — Technical Write-Up

**Repository:** [PraneetNS/talent_market_agent](https://github.com/PraneetNS/talent_market_agent) · **Readme:** [README.md](README.md) · **Web UI:** [app.py](app.py) · **Samples:** [samples/](samples/)

---

## 1. Architecture

Talent Market Scout is a stateful LangGraph agent that turns a free-text hiring request (for example, `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into a structured, evidence-backed talent market brief grounded in live Adzuna job postings. Both the CLI (`scripts/run_cli.py`) and the Streamlit web UI (`app.py`) drive the exact same compiled graph.

### Design Principle: Separate Language Judgment from Deterministic Math

- **Google Gemini (`LLM_MODEL`, default `gemini-3.5-flash-lite`)** handles language tasks: parsing requests, detecting ambiguity, planning search variants, judging occupational relevance, extracting hard skills from posting snippets, and drafting executive prose.
- **Deterministic Python (`src/scout/analysis.py`)** computes every number in the final brief: posting counts, employer deduplication, recency percentages, salary annualization and quartiles (`p25`, `median`, `p75`), pay-disclosure share, and confidence tiers (`High` ≥ 50, `Medium` 15–49, `Low` < 15). Generated prose is checked against the allowed numeric literals from Python's fact table so the model cannot hallucinate or alter statistics.

### Graph Topology

```mermaid
flowchart TD
    start([Start]) --> intake[intake]
    intake --> clarity[check_clarity]
    clarity --> clarity_route{route_after_clarity}
    clarity_route -->|Needs clarification| clarify["clarify · interrupt()"]
    clarify -->|Command resume| refine[refine_request]
    clarity_route -->|Clear request| plan[plan]
    refine --> refine_route{route_after_refine}
    refine_route -->|Role identified| plan
    refine_route -->|No role identified| brief[write_brief]
    plan --> approve["approve_plan · opt-in interrupt()"]
    approve -->|Review off or resumed| fetch[fetch]
    fetch --> enough[check_enough]
    enough --> check_route{route_after_check}
    check_route -->|Sparse and retries < 2| broaden[broaden]
    broaden --> fetch
    check_route -->|Enough, retries spent, or fatal error| analysis[start_analysis]
    analysis --> fanout{fan_out_batches · Send API}
    fanout -->|Chunked batches| batch[analyse_batch]
    fanout -->|0 matches| merge[merge_analysis]
    batch -->|operator.add reducer| merge
    merge --> brief
    brief --> finish([End])
```

### Core Components

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| **Typed Shared State** | `ScoutState` in `src/scout/state.py` | Carries `HiringRequest`, `SearchPlan`, deduplicated `Posting`s, retry counter, `batch_results` (`Annotated[list[BatchAnalysis], operator.add]`), `merged_analysis`, `MarketBrief`, `assumptions`, and `errors`. |
| **Checkpointer** | `MemorySaver` in `src/scout/graph.py` | Persists thread state across `interrupt()` / `Command(resume=...)` pauses using a `JsonPlusSerializer` scoped to the project's Pydantic models. |
| **Long-Term Memory** | `src/scout/memory.py` (`InMemoryStore`) | Passed via `build_graph(store=get_store())`. `plan_node` saves the searched location under `("preferences", user_id)`. On later runs, if a user omits the location, `intake_node` fills it from the saved preference and discloses that assumption. |
| **Job Search Tool** | `search_jobs` in `src/scout/tools.py` | Bound to Gemini in `fetch_node`. Calls the Adzuna API, preserves `location_area` hierarchies and salary metadata, and deduplicates postings across pages and retries. |
| **Relevance & Scope Filtering** | `src/scout/analysis.py` | Requires **both** a title match and a location match. Title matching normalizes role synonyms (`developer`/`programmer`/`engr`/`engineering` → `engineer`) and trailing plural `s` on both sides while requiring all meaningful tokens of at least one variant. Location matching checks `location_aliases` against `location_area` or whole words in the display location, and infers a same-county metro parent from strict area matches below the state level (disclosed in the brief). |
| **Adaptive Broadening** | `check_enough_node` & `broaden_node` | Requires at least 30 relevant postings (`MIN_RELEVANT_POSTINGS`). Retry 1 expands the window from 30 → 60 days; Retry 2 expands to 90 days, adds the plain role if missing, and widens to `broader_location` (e.g., Belagavi → Karnataka), setting `location_widened = True` so the brief discloses the wider scope. |
| **Parallel Batch Analysis** | `fan_out_batches` (`Send` API) | Up to 200 matches run in a single batch (`SINGLE_BATCH_LIMIT = 200`). Above 200, postings fan out into chunks of 100 (`BATCH_SIZE = 100`) via LangGraph `Send("analyse_batch", ...)`, capped at `max_concurrency = 3` and merged by `merge_analysis_node`. |
| **Structured Output, Retries & Fallback** | `invoke_structured` in `src/scout/llm.py` | Uses two separate budgets: up to 2 correction retries (feeding validation errors back to Gemini) for malformed output, and 3 exponential-backoff waits (4s, 8s, 16s + jitter) for rate limits/429s, switching once to `LLM_FALLBACK_MODEL` if configured. |
| **Brief Rendering & Web UI** | `src/scout/render.py` & `app.py` | Produces both `brief.json` (`MarketBrief`) and `brief.md`. `app.py` provides a custom-styled Dark/Light dashboard with live node streaming (`st.status`), both pause forms, KPI cards, skill/employer bar charts, confidence-badged insights, saved-location display, JSON/Markdown downloads, and session/access-code guards. |

### Baseline Live Sample Evidence

- **Clear request (`samples/01_clear_data_analyst_bangalore/`):** `"Data Analyst, Bangalore"` went straight to search, retrieved 130 postings, matched 61 on title and location, and confirmed 60 across 53 employers. Only 4 disclosed pay, so the salary band was withheld.
- **Employer normalization:** An earlier Austin run counted `Oracle` and `Oracle Corporation` separately; `normalize_company` now strips legal suffixes (`Inc`, `Corp`, `Corporation`, `LLC`, `Ltd`, `Pvt`, etc.) while keeping the first display name.

---

## 2. Human-in-the-Loop

The graph supports **two distinct `interrupt()` pauses**, both handled identically by the CLI and the Streamlit UI on the same thread ID:

### Pause 1: Ambiguity Clarification (`clarify_node`)

- **Trigger:** `check_clarity_node` routes to `clarify_node` only when role or location is missing or genuinely ambiguous (e.g., `"Engineer, Texas"`). Missing seniority, work mode, or currency never triggers a pause.
- **Payload & Resume:** Calls `interrupt({"type": "clarify", "questions": [...]})` as its first statement and resumes via `Command(resume=[answers...])`.
- **Edge handling:** Blank or vague answers are accepted; `refine_request_node` resolves them with explicit assumptions. If no role can be identified after refinement, `route_after_refine` skips fetching and writes a brief explaining why. If only the location is blank, `plan_node` defaults to nationwide US and records the assumption.
- **Live sample (`samples/02_ambiguous_engineer_texas/`):** Asked for engineering discipline and Texas city, resumed with `"Software Engineering"` and `"Austin"`, retrieved 139 postings, matched 138 (including 66 via the Travis County metro heuristic), and confirmed 101 postings with a Medium-confidence salary band (`USD 151,500 – 192,875`) from 15 disclosed salaries.

### Pause 2: Opt-In Search Plan Approval (`approve_plan_node`)

- **Trigger:** Opt-in via `--review-plan` (CLI) or the sidebar checkbox `"Review the search plan before fetching"` (UI), passed as `config["configurable"]["review_plan"]`. When false, `approve_plan_node` returns `{}` immediately so clear requests go straight through without friction.
- **Payload & Resume:** Calls `interrupt({"type": "plan_approval", "plan": ..., "role": ...})` before any validation or state mutation, and resumes with either `{"action": "approve"}` or `{"action": "edit", "title_variants": ..., "location": ..., "max_days_old": ..., "target_postings": ...}` (where `None` keeps the proposed value).
- **Validation & Scope Hygiene:** Edits are validated strictly through `SearchPlan`. Invalid edits (empty `title_variants`, `max_days_old` outside 1–365, `target_postings` outside 10–500) keep the original value and append an `"Invalid edit to <field> ignored."` assumption. Changing `location` resets `location_aliases` to the new city and clears `broader_location` and `location_widened`.
- **Live samples:**
  - **Approved unchanged (`samples/03_plan_approved_data_analyst_bangalore/`):** 183 fetched, 146 title matches, 145 confirmed; brief records `"Search plan reviewed and approved by user."`
  - **Edited (`samples/04_plan_edited_data_analyst_bangalore/`):** Dropped `"Data Analytics Specialist"` and narrowed the window from 30 → 14 days; 180 fetched, 132 title matches, 132 confirmed; brief records the exact diff in Assumptions.

### Replay Safety & UI Verification

Because LangGraph re-executes an interrupting node from line 1 on resume, both `clarify_node` and `approve_plan_node` invoke `interrupt()` before performing any work so replay never causes duplicate side effects. In `app.py`, button callbacks only queue payloads into `st.session_state.pending`, and a `phase` state machine (`idle`, `running`, `awaiting_clarify`, `awaiting_plan`, `done`) prevents Streamlit reruns from re-invoking the graph. Headless `AppTest` live tests (`scripts/test_ui.py`) verified all three end-to-end flows (clear run, clarification pause, and plan-approval pause) against live Adzuna and Gemini APIs.

---

## 3. Failure Modes

### Data & Retrieval Limits
- **Truncated Adzuna descriptions:** Adzuna returns shortened snippets (and batches cap descriptions at 600 characters), so skills mentioned later in an ad are unseen. Skill counts and shares are therefore **lower bounds**, explicitly disclosed in every brief.
- **Fetch-cap lower bounds:** Once retrieved postings reach `target_postings` (default 100), counts reflect the sampled postings rather than total market size.
- **Salary hygiene & sparsity:** Adzuna-predicted salaries are excluded. Disclosed salaries below currency floors are checked for hourly (`× 2,080`) then monthly (`× 12`) annualization against wide sanity bounds (`PLAUSIBLE_ANNUAL`), with implausible values excluded and conversions disclosed. Bands require at least 5 disclosed salaries (`MIN_SALARY_SAMPLE = 5`).

### Geographic & Title Filtering Failure Modes
- **Geographic bleed & county heuristics:** An initial Belagavi diagnostic surfaced Bangalore postings, proving that a separate location filter is mandatory. Conversely, strict city-only matching misses adjacent suburbs; in the Austin sample, 66 of 101 confirmed postings came in through the Travis County heuristic (e.g., Bee Cave, Tarrytown, Balcones). That heuristic is disclosed, though a county can still be broader than a city's true commute shed, and suburbs without an alias or inferred county can still be missed.
- **Belagavi title-recall failure and fix:** In an earlier Belagavi run for `"Rust Embedded Engineer"`, 20 relevant titles (such as `"Embedded Engr II"`, `"Embedded Developer"`, `"Senior Embedded Software Engineer"`, `"Senior Staff, Firmware Verification Engineering"`) failed the title filter because every token of a narrow variant was required. Adding `normalize_token` (synonyms + trailing plural `s`) on both sides and instructing `plan_node` to always include the broadest common title variant lifted the live Belagavi rerun to **87 of 149** passing `is_relevant_posting` (84 confirmed) versus **25** before. *Caveat:* this comparison is not like-for-like because the rerun reached the Karnataka fallback after two retries and fetched a different set.
- **Broad-variant overshoot:** On `"Machine Learning Engineer, Bangalore"`, the planner included bare `"Engineer"` as a variant, which pulled in 25 unrelated engineering titles that Gemini had to reject during batch analysis—showing why the deterministic title filter and LLM occupational check must work together.

### Outlook Label Diversity Audit
Three diverse live runs were tested to check whether the `hiring_outlook` label varied meaningfully:

| Live Run | Relevant | Distinct Employers | Fresh ≤14d | Pay Disclosed | Outlook Label |
| --- | --- | --- | --- | --- | --- |
| Machine Learning Engineer, Bangalore | 70 | 52 | 59% | 9% | **Competitive** |
| Warehouse Associate, Chicago | 60 | 27 | 88% | 73% (44/60) | **Competitive** |
| Marine Biologist, Mumbai | 0 | n/a | n/a | n/a | **Competitive** (neutral default: unassessed) |

Despite sharply different employer concentration, recency, and pay disclosure, **every live run and sample produced `Competitive`**. The label showed no practical diversity, and because Adzuna provides demand-side postings only (no candidate supply or applicant-to-role ratios), the outlook remains a demand-side heuristic.

### Operational & Deployment Risks
- **API rate limits and extraction failures:** Structured calls use exponential backoff and optional `LLM_FALLBACK_MODEL` on 429/quota errors, while batch concurrency is capped at 3. If a batch fails after retries, title-matched postings are retained without Gemini confirmation and logged in `errors` / `assumptions`. If brief drafting fails, `_fallback_draft` publishes Python's measured facts directly.
- **Public deployment key spend:** Hosting a public Streamlit link spends the owner's Gemini and Adzuna keys. `app.py` mitigates this with `MAX_RUNS_PER_SESSION` (default 8) and an optional `APP_ACCESS_CODE` gate, and catches runtime exceptions by type only so secrets can never leak into the UI—but these are soft guards, not per-user billing.
- **Ephemeral state:** Both `MemorySaver` and `InMemoryStore` live in process memory. A CLI exit or Streamlit Cloud restart loses any paused thread and resets saved locations.

---

## 4. What's Next

1. **Labelled evaluation set:** Hand-label a sample of accepted/rejected postings and extracted skills to measure precision/recall before tuning `MIN_RELEVANT_POSTINGS`, title token rules, or batch prompts.
2. **Outlook calibration:** Replace or calibrate the LLM-chosen outlook label with explicit demand-side thresholds (e.g., employer concentration, freshness velocity, and pay-disclosure tiers) or integrate supply-side signals so the label differentiates markets meaningfully.
3. **Salary-unit audit:** Spot-check reinterpreted hourly/monthly salaries against original job ads to verify annualization accuracy across currencies.
4. **Durable persistence:** Swap `MemorySaver` and `InMemoryStore` for SQLite/Postgres-backed LangGraph checkpointer and store implementations so paused runs and user preferences survive hosting restarts.
5. **Stronger public-hosting controls:** Add IP/user-level rate limiting and cost telemetry if the deployed app is opened to wider public traffic, and consider adding a second job-board adapter to cross-check Adzuna's truncated descriptions and regional coverage.
