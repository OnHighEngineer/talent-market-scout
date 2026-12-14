# TalentScout

Evidence-driven hiring market intelligence built on LangGraph and Python for Customer Success Managers and recruiting teams.

TalentScout accepts a natural-language hiring request, asks targeted clarification questions when role discipline or geography is ambiguous, retrieves job postings through model-selected tool calls, filters and deduplicates vacancies, extracts skills and seniority evidence in token-aware batches, computes compensation and demand statistics in pure Python, and validates structured Markdown and JSON market briefs against the computed metrics.

## Architecture

```mermaid
flowchart TD
    S["Start: Hiring Request"] --> I["intake_and_assess"]
    I -->|"needs clarification"| H["human_clarify (interrupt: clarification / Command resume)"]
    H --> I
    I -->|"clear or complete"| P["plan_search"]
    P -->|"plan approval enabled"| AP["approve_search_plan (interrupt: approve / edit / cancel)"]
    AP -->|"invalid edit, retries left"| AP
    AP -->|"cancelled or max invalid edits"| END["End"]
    P -->|"plan approval disabled or approved"| E["execute_search (Adzuna primary + optional JSearch fallback)"]
    AP -->|"approved or valid edit"| E
    E --> F["filter_and_dedupe"]
    F -->|"insufficient and retries left"| P
    F -->|"parallel async mode"| W["Send: analyze_batch_worker (async, max_concurrency=2)"]
    F -->|"sequential mode"| AB["analyze_batches (sync)"]
    W -->|"fan-in after all workers finish"| AG["aggregate_metrics (Python analytics)"]
    AB --> AG
    AG --> WB["write_brief (validated MarketBrief)"]
    WB --> END
```

Key design properties:

- **Explicit graph routing (`src/talent_scout/graph.py`):** `StateGraph(ScoutState)` connects `intake_and_assess`, `human_clarify`, `plan_search`, optional `approve_search_plan`, `execute_search`, `filter_and_dedupe`, `analyze_batches` / async `Send("analyze_batch_worker", ...)`, `aggregate_metrics`, and `write_brief`.
- **Two human-in-the-loop checkpoints:** `human_clarify` pauses when role discipline or geography is ambiguous; `approve_search_plan` pauses prior to any jobs API call so users can approve, edit within constraint guards (`SearchPlanEdits`), or cancel. Both resume on the same `thread_id` via `Command(resume=...)`.
- **Async batching and context limits (`src/talent_scout/nodes/analyze.py`):** Splits postings at `BATCH_SIZE=25` or `MAX_BATCH_INPUT_TOKENS=12000` using a conservative local estimate (`3.2` chars/token with `1.15x` safety margin plus schema and `90`-token output reserve per posting). Runs `async def analyze_batch_worker` with `max_concurrency=2` (application worker cap, not provider RPM/TPM enforcement). Keeps full JSearch text intact unless singleton prompt clipping is needed.
- **Deterministic Python analytics (`src/talent_scout/analytics.py`):** Calculates employer counts, recency buckets, salary quartiles (excluding Adzuna `salary_is_predicted` and unverified pay), normalized per-posting skill frequencies, and targeted seniority distributions. Reports withhold pay recommendations below `5` usable observations and withhold targeted skill recommendations when zero confirmed matching postings exist.
- **Cross-thread preference memory (`src/talent_scout/memory.py`):** Uses LangGraph `InMemoryStore` scoped per user namespace alongside thread-scoped `InMemorySaver`. Precedence resolves as `Explicit Request > Current UI > Saved Store > Defaults`. Both `InMemorySaver` and `InMemoryStore` live in process RAM and reset on server restart.
- **Hosted deployment safety (`src/talent_scout/config.py`):** Anonymous visitors use **Offline demo** and historical **Saved reports** with zero API keys. On hosted runtimes (`HOSTED_DEPLOYMENT=true` or Streamlit Cloud), live research stays locked by default unless `ALLOW_HOSTED_LIVE_RESEARCH=true` is configured. When enabled, reviewers run live research using server-side secrets without an access token, bounded by per-run API budgets, explicit confirmation, and a shared server-wide usage cap (`SERVER_LIVE_MAX_RUNS=5`, `SERVER_LIVE_MAX_HTTP_REQUESTS=15`, `SERVER_LIVE_WINDOW_HOURS=24`).

## Quick Start

```bash
uv sync --locked
uv run streamlit run app.py
```

By default, Streamlit opens in **Offline demo** (deterministic synthetic fixture runtime, zero outbound API calls). Open **Saved reports** in the sidebar to inspect preserved live India and US sample briefs (`samples/clear_request/` and `samples/ambiguous_request/`).

To configure optional local live research:

```bash
cp .env.example .env
# Add GEMINI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY (and optional JSEARCH_API_KEY)
```

### CLI Examples

```bash
# Offline clear request
uv run talent-scout --mode fixture --request "Data Analyst, Bangalore"

# Offline ambiguous clarification flow
uv run talent-scout --mode fixture --request "Engineer, Texas"

# Offline search plan approval flow before job retrieval
uv run talent-scout --mode fixture --approve-plan --request "Engineer, Texas"
```

### Clean Non-Editable Install Verification

```bash
uv lock --check
uv sync --locked --no-dev --no-editable
uv run --no-sync streamlit run app.py
```

### Automated Test Suite

```bash
uv run pytest -W default -q
```

## Verification Summary (Current State)

- **Automated offline regression suite:** Automated offline tests cover graph routing, HITL resume behavior, strict msgpack serialization, HTTP budget tracking, claim-specific brief validation, seniority population scoping, async `Send` batching (`50`, `250`, and `450` postings), JSearch fault injection, cross-thread `InMemoryStore` memory, Streamlit `AppTest` workflows, hosted backend locking, and clean public export audits (`uv run pytest -W default -q`).
- **Live Gemini and Adzuna integration:** Live tests verified `gemini-3.5-flash-lite` and Adzuna (`Data Analyst, Bangalore` clear workflow and `Engineer, Texas` two-pause clarify, edit-14d, and approve workflow on the same thread ID), including parallel `Send` overlap (`max_observed_concurrency=2`), cross-thread `InMemoryStore` inheritance and request override, graceful recovery after Gemini returned transient `503 UNAVAILABLE` during Test A extraction and brief generation, and an accepted structured `BriefDraft` in Test B.
- **Offline bug fix post-live run:** Live Test B revealed a defect where `0` confirmed `0-2` year matches fell back to unconfirmed skills and missed `<5` provisional outlook tagging. Fixes in `analytics.py`, `brief.py`, and `app.py` pass offline regression tests in `tests/test_seniority_and_phase4c.py`, and live providers have not rerun those post-fix changes.
- **OpenWeb Ninja JSearch fallback:** Automated tests verify fallback via HTTP transport fault injection (`401`, `429`, `503`, `504` credit accounting, cursor pagination, and cross-provider deduplication). Live JSearch verification stays pending because local configuration omits `JSEARCH_API_KEY`.
- **Browser inspection:** Visual components and exports passed `AppTest` checks; automated Chrome DevTools inspection hit a missing Chrome debugging port blocker, leaving final visual layout verification for direct inspection in a local browser on `http://127.0.0.1:8501`.

## Documentation & Samples

- [docs/ASSESSMENT_WRITEUP.md](docs/ASSESSMENT_WRITEUP.md): Concise one-page architecture and trade-offs summary.
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md): Step-by-step Streamlit Community Cloud deployment and secret locking guide.
- [docs/DECISIONS.md](docs/DECISIONS.md): Engineering decision log across retrieval, analytics, UI, and hosted deployment.
- [samples/clear_request/](samples/clear_request/) & [samples/ambiguous_request/](samples/ambiguous_request/): Preserved JSON, Markdown, and telemetry artifacts from live Adzuna and Gemini runs.

## Provider Attribution

- Job data provided by Adzuna ([https://www.adzuna.com](https://www.adzuna.com)). Predicted salary estimates powered by Adzuna Jobsworth where flagged.
- Optional fallback job listings provided by JSearch via OpenWeb Ninja ([https://www.openwebninja.com/api/jsearch](https://www.openwebninja.com/api/jsearch)) when enabled and configured.
