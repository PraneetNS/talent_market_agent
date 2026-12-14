# Talent Market Scout Agent — Technical Write-Up

**Repository:** [PraneetNS/talent_market_agent](https://github.com/PraneetNS/talent_market_agent) · **Readme:** [README.md](README.md) · **Web UI:** [app.py](app.py) · **Samples:** [samples/](samples/)

---

## 1. Architecture

Talent Market Scout is a stateful LangGraph agent that turns a free-text hiring request (for example, `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into a validated, evidence-backed talent market brief grounded in live Adzuna job postings. Both the CLI (`scripts/run_cli.py`) and the custom-styled Streamlit web UI (`app.py`) execute the exact same compiled LangGraph state machine.

### Core Principle: Language Judgment vs. Deterministic Evidence

- **Google Gemini (`LLM_MODEL`, default `gemini-3.5-flash-lite`)** handles language tasks: parsing unstructured hiring requests, detecting ambiguity, proposing search title variants, judging occupational fit, extracting hard skills from posting snippets, and drafting executive prose.
- **Deterministic Python (`src/scout/analysis.py`)** computes every statistic and classification in the final brief: posting counts, title/location filtering, employer normalization, recency percentages, salary annualization and quartiles (`p25`, `median`, `p75`), live currency conversion, confidence tiers (`High` ≥ 50, `Medium` 15–49, `Low` < 15), and the hiring outlook label. Generated prose is checked against Python's fact table so the LLM cannot invent or alter numbers.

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

### Subsystem Breakdown

| Subsystem | Implementation | How It Works |
| --- | --- | --- |
| **Typed Shared State** | `ScoutState` in `src/scout/state.py` | Carries `HiringRequest`, `SearchPlan`, deduplicated `Posting`s, `retry_count`, `batch_results` (`Annotated[list[BatchAnalysis], operator.add]`), `merged_analysis`, `MarketBrief`, `assumptions`, and `errors`. |
| **Checkpointer** | `MemorySaver` in `src/scout/graph.py` | Saves thread state across `interrupt()` / `Command(resume=...)` pauses using a `JsonPlusSerializer` scoped to the project's Pydantic models. |
| **Long-Term Memory (SQLite Store)** | `src/scout/memory.py` | Persists each user ID's last searched **location** and explicitly requested **reporting currency** in SQLite (`SCOUT_MEMORY_DB`, default `scout_memory.db`), falling back to in-memory if the SQLite adapter is unavailable. CLI uses `--user-id` (default `default`) and `--forget-preferences`; the web UI sidebar displays saved preferences and provides a clear button. |
| **Job Search Tool** | `search_jobs` in `src/scout/tools.py` | Bound to Gemini in `fetch_node`. Queries Adzuna, retains `location_area` hierarchies and salary metadata, and deduplicates postings across pages and retries. |
| **Title & Location Filtering** | `src/scout/analysis.py` | Requires **both** a title match and a location match. Title matching normalizes role synonyms (`developer`/`programmer`/`engr`/`engineering` → `engineer`) and trailing plural `s` on both sides while requiring all meaningful tokens of at least one variant. Location matching checks `location_aliases` against `location_area` or whole words in the display location, and infers a same-county metro parent from strict area matches below the state level (disclosed in the brief). |
| **Adaptive Broadening** | `check_enough_node` & `broaden_node` | Targets at least 30 relevant postings (`MIN_RELEVANT_POSTINGS`). Retry 1 expands the date window from 30 → 60 days; Retry 2 expands to 90 days, adds the plain role if missing, and widens to `broader_location` (e.g., Belagavi → Karnataka), setting `location_widened = True` so the brief discloses the wider scope. |
| **Parallel Batch Analysis** | `fan_out_batches` (`Send` API) | Up to 200 matches run in one batch (`SINGLE_BATCH_LIMIT = 200`). Above 200, postings fan out into chunks of 100 (`BATCH_SIZE = 100`) via LangGraph `Send("analyse_batch", ...)`, capped at `max_concurrency = 3` and merged in `merge_analysis_node`. |
| **Retries & Fallback Model** | `invoke_structured` in `src/scout/llm.py` | Separates two retry budgets: up to 2 correction retries (feeding validation errors back to Gemini) for malformed output, and 3 exponential-backoff waits (4s, 8s, 16s + jitter) for 429/quota errors, switching once to `LLM_FALLBACK_MODEL` if configured. |
| **Currency Conversion** | `src/scout/analysis.py` & `merge_analysis_node` | Precedence: current request currency → saved currency preference → search-country default. Plausibility is validated in the data currency first; cross-currency conversions use the dated Frankfurter/ECB exchange rate and disclose the rate and date in the brief. |
| **Brief Export & Web UI** | `src/scout/render.py` & `app.py` | Both `brief.json` and `brief.md` come from the same validated `MarketBrief`. `app.py` offers a custom Dark/Light theme switcher, live `st.status` Run trace, both human-in-the-loop pause forms, KPI cards, skill/employer bar charts, confidence-badged insights, saved-preference display, downloads, and session/access-code guards. |

### Verified Live Sample Runs

| Sample | Request | Retrieved | Title & Location Matches | Confirmed | Highlights |
| --- | --- | --- | --- | --- | --- |
| `01_clear_data_analyst_bangalore` | `"Data Analyst, Bangalore"` | 93 | 88 | 87 | Straight to search; 75 employers; 74% ≤14d; Low-confidence band `INR 1,050,000 – 2,000,000` (9 disclosed, median `INR 1,600,000`). |
| `02_ambiguous_engineer_texas` | `"Engineer, Texas"` | 138 | 137 | 103 | Paused & resumed with `"Software Engineering"` + `"Austin"`; 66 via Travis County heuristic; 51 employers; Medium-confidence band `USD 151,500 – 192,875` (15 disclosed, median `USD 169,050`). |
| `03_plan_approved_data_analyst_bangalore` | `"Data Analyst, Bangalore" --review-plan` | 183 | 146 | 145 | Plan approved unchanged; brief records user approval. |
| `04_plan_edited_data_analyst_bangalore` | `"Data Analyst, Bangalore" --review-plan` | 180 | 132 | 132 | Dropped `Data Analytics Specialist`, window 30 → 14 days; brief records exact edit diff. |

---

## 2. Human-in-the-Loop

Both pauses use LangGraph's `interrupt()` / `Command(resume=...)` mechanism on the same thread ID and work identically in the CLI and the Streamlit UI.

### Pause 1: Ambiguity Clarification (`clarify_node`)

- **When it triggers:** Only when role or location is missing or genuinely ambiguous (e.g., `"Engineer, Texas"`). Missing seniority, work mode, or currency never pauses the run.
- **Contract:** Emits `{"type": "clarify", "questions": [...]}` (at most 2 focused questions, role first, location second) and resumes with `[answers...]`.
- **Edge cases:** Blank or vague answers are allowed and resolved with explicit assumptions in `refine_request_node`. If no role can be identified after refinement, `route_after_refine` skips Adzuna and writes a brief explaining why. If only the location remains blank, `plan_node` defaults to nationwide US and discloses it.

### Pause 2: Opt-In Search Plan Approval (`approve_plan_node`)

- **When it triggers:** Opt-in via `--review-plan` (CLI) or the sidebar checkbox `"Review the search plan before fetching"` (UI), passed through `config["configurable"]["review_plan"]`. When false, the node returns `{}` immediately so clear requests keep a zero-friction path.
- **Contract:** Emits `{"type": "plan_approval", "plan": ..., "role": ...}` and resumes with `{"action": "approve"}` or `{"action": "edit", "title_variants": ..., "location": ..., "max_days_old": ..., "target_postings": ...}` (unchanged fields are `None`).
- **Validation & scope hygiene:** Edits are strictly validated through `SearchPlan`. Invalid edits (empty `title_variants`, `max_days_old` outside 1–365, `target_postings` outside 10–500) keep the original value and append `"Invalid edit to <field> ignored."`. Changing `location` resets `location_aliases` to the new primary city and clears `broader_location` and `location_widened`.

### Replay Safety & UI State Machine

Because LangGraph replays an interrupting node from its first statement upon resume, both `clarify_node` and `approve_plan_node` call `interrupt()` before performing any work or state mutation. In `app.py`, button callbacks only enqueue payloads into `st.session_state.pending`, and a `phase` state machine (`idle`, `running`, `awaiting_clarify`, `awaiting_plan`, `done`) guarantees Streamlit reruns never invoke the graph twice. Headless `AppTest` tests (`scripts/test_ui.py`) verified all three live UI flows (clear run, clarification pause, and plan-approval pause).

---

## 3. Failure Modes

### Data, Salary & Currency Edge Cases
- **Truncated descriptions:** Adzuna returns shortened descriptions (and batch extraction caps text at 600 chars), so skill counts and percentages are **lower bounds** on true employer demand.
- **Fetch-cap lower bounds:** When retrieved postings hit `target_postings` (default 100), counts represent the sampled postings rather than total market size.
- **Salary plausibility & conversion fallback:** Adzuna-predicted salaries are excluded. Disclosed salaries are checked for plausibility in the data currency (converting hourly `× 2,080` or monthly `× 12` when below currency floors and excluding still-implausible values). Bands require at least 5 disclosed salaries. Cross-currency reporting uses the dated Frankfurter/ECB rate; if the lookup fails, the brief keeps the original data currency and discloses the fallback.
- **Employer fragmentation:** Earlier Austin runs split `Oracle` and `Oracle Corporation`; `normalize_company` strips legal suffixes (`Inc`, `LLC`, `Ltd`, `Corp`, `Corporation`, `Pvt`, etc.) while keeping the first display name.

### Geographic & Title Filtering Failure Modes
- **Geographic bleed & county heuristics:** An initial Belagavi test surfaced Bangalore postings, demonstrating why location requires a dedicated filter. Conversely, strict city-only matching misses metro suburbs; in Austin, 66 of 103 confirmed postings entered via the Travis County heuristic (disclosed in the brief). County scope can still exceed a city's true labor market, and suburbs lacking an alias or inferred county can still be missed.
- **Belagavi title-recall failure & fix:** An earlier Belagavi run for `"Rust Embedded Engineer"` missed 20 relevant titles (`"Embedded Engr II"`, `"Embedded Developer"`, `"Senior Embedded Software Engineer"`, `"Senior Staff, Firmware Verification Engineering"`) because every token of a narrow variant was required. Adding `normalize_token` (role synonyms + trailing plural `s`) on both sides and instructing `plan_node` to always include the broadest common title variant raised the live Belagavi rerun to **87 of 149** passing `is_relevant_posting` (84 confirmed) compared with **25** before. *Caveat:* the rerun widened to Karnataka after two retries and fetched a different set, so the comparison is not strictly like-for-like.
- **Broad-variant overshoot:** On `"Machine Learning Engineer, Bangalore"`, the planner included bare `"Engineer"`, pulling in 25 unrelated engineering roles that Gemini had to reject during batch analysis—highlighting why deterministic filtering and LLM occupational review are both needed.

### Hiring Outlook Rules & Demand-Only Limits
Earlier live runs across three very different markets (Machine Learning Engineer in Bangalore: 70 postings / 52 employers / 9% pay disclosed; Warehouse Associate in Chicago: 60 postings / 27 employers / 73% pay disclosed; Marine Biologist in Mumbai: 0 postings) all came back **`Competitive`** when the label was chosen freely by the LLM.

To make the label transparent and reproducible, Python now applies explicit, unvalidated demand-side heuristics in order:
1. **0 relevant postings** → `Competitive` (neutral default; reason states unassessed).
2. **`Hard to fill`** → median posting age ≥ 21 days **or** thin evidence (< 15 relevant postings).
3. **`Favourable`** → < 60 postings **and** < 30 distinct employers **and** ≥ 70% of dated postings from the last 14 days **and** median age ≤ 10 days.
4. **Otherwise** → `Competitive`.

Gemini explains whichever rule fired using the measured signals. Because Adzuna only measures posting demand (not candidate supply or applicant quality), every brief discloses that the outlook is demand-side only.

### Operational, Security & Persistence Risks
- **Rate limits & malformed LLM output:** Separate retry budgets protect against wasting correction retries on 429s. If batch extraction still fails, title-matched postings are retained without Gemini confirmation and disclosed; if brief drafting fails, `_fallback_draft` publishes Python's measured facts directly.
- **Public deployment key spend:** A public Streamlit link spends the owner's Gemini and Adzuna keys. `app.py` guards against runaway spend with `MAX_RUNS_PER_SESSION` (default 8) and optional `APP_ACCESS_CODE`, and catches exceptions by type only so secrets never leak to the UI—though these are soft guards, not per-user billing.
- **Persistence boundary:** SQLite preferences (`scout_memory.db`) survive process restarts as long as the underlying disk persists (ephemeral on Streamlit Community Cloud restarts), whereas the `MemorySaver` checkpointer is in-memory only, so any hosting restart or CLI exit loses an in-flight paused thread.

---

## 4. What's Next

1. **Labelled evaluation harness:** Build a manually labelled dataset of job titles, occupational relevance judgments, extracted skills, and original ad salaries to measure precision/recall and validate salary-unit conversions before tuning thresholds.
2. **Validate outlook heuristics against real hiring outcomes:** Calibrate the deterministic outlook rules against actual time-to-fill or supply-side benchmarks before treating them as hiring predictions.
3. **Durable checkpointer & cloud storage:** Swap `MemorySaver` for a SQLite/Postgres LangGraph checkpointer (and point `SCOUT_MEMORY_DB` to persistent storage) so paused runs and user preferences survive cloud restarts.
4. **Harder public-deployment controls:** Add IP/user-level rate limiting and cost telemetry for wider public traffic.
5. **Multi-source job feeds:** Add a second job-board adapter to cross-check Adzuna's truncated descriptions and regional coverage.
