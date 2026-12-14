# TalentScout: One-Page Technical Write-Up

## Problem & Goal

Customer Success Managers need quick, reliable hiring market intelligence to brief clients without manually parsing dozens of job listings or trusting hallucinated LLM estimates. TalentScout turns a natural-language hiring request into a structured, evidence-backed market brief with verifiable compensation quartiles, seniority matching counts, skill frequencies, and explicit sample limitations.

## Architecture Overview

TalentScout runs an explicit LangGraph `StateGraph` (`src/talent_scout/graph.py`) backed by typed `ScoutState` (`TypedDict`) and Pydantic v2 validation schemas:

1. **`intake_and_assess` & `human_clarify`:** Evaluates request completeness in a single structured call (`IntakeAssessment`) plus programmatic ambiguity checks. Ambiguous queries such as `"Engineer, Texas"` store clarification questions in state and pause via LangGraph `interrupt()` before resuming with `Command(resume=...)` on the same `thread_id`.
2. **`plan_search` & optional `approve_search_plan`:** Generates a constrained `SearchPlan` (role variants, location, seniority/years, timeframe). When plan approval is enabled, `approve_search_plan` pauses via a second `interrupt()` prior to any jobs HTTP call so users can approve, validate edits (`SearchPlanEdits`), or cancel cleanly.
3. **`execute_search` & `filter_and_dedupe`:** The LLM generates `@tool` (`search_jobs`) arguments via `bind_tools()`, while deterministic Python validates parameters, enforces pre-dispatch `HttpBudgetTracker` caps, runs primary Adzuna retrieval with optional one-way JSearch `search-v2` fallback, deduplicates by ID, canonical URL, and conservative content fingerprint, and controls up to two broadening retries.
4. **Async `Send` batching (`analyze_batch_worker` / `analyze_batches`) & `aggregate_metrics`:** Splits relevant postings by both posting count (`BATCH_SIZE=25`) and estimated prompt tokens (`MAX_BATCH_INPUT_TOKENS=12000`), runs bounded concurrent extraction (`max_concurrency=2`), validates verbatim supporting quotes, isolates untrusted text, and computes all statistics, confidence tiers, and seniority populations in pure Python (`src/talent_scout/analytics.py`).
5. **`write_brief` & rendering (`src/talent_scout/rendering.py`):** Generates a structured `BriefDraft`, checks claim-level numeric and entity bindings (rejecting valid counts tied to the wrong skill or wrong denominator) with bounded deterministic fallback, and exports single-source JSON and Markdown reports.

## Key Guardrails & Data Accuracy

- **Strict compensation hygiene:** Preserves Adzuna annual `salary_min`/`salary_max` semantics without double annualization, separates and excludes `salary_is_predicted="1"` (`65.4%` of US sample postings) and unknown-provenance records from disclosed quartiles, and withholds recommendations below `5` usable observations.
- **Seniority and experience separation:** Keeps seniority tiers (`entry`, `junior`, `associate`, `mid`, `senior`, `lead_management`) separate from year bounds (`0-2`, `3-5`), keeps `Associate` distinct from entry-level, rejects unknown-experience listings from strict targeted sufficiency counts, and forces provisional outlook tags while withholding unconfirmed skills when `<5` targeted matches exist.
- **Session preference memory & hosted deployment safety:** LangGraph `InMemoryStore` saves optional user defaults under isolated `user_id` namespaces without FX conversion guesses. Hosted deployments lock **Live research** behind `ALLOW_HOSTED_LIVE_RESEARCH=true`, explicit per-run confirmation, server-side secret handling, and a thread-safe server-wide usage cap (`SERVER_LIVE_MAX_RUNS`, `SERVER_LIVE_MAX_HTTP_REQUESTS`) enforced at the backend boundary without requiring an access token. **Offline demo** and **Saved reports** remain open for public visitors.

## Honest Verification Status

- **Verified offline:** Automated `pytest` suite covering Phase 5 deployment/security gates and Phase 1-4 core logic, `uv sync --locked --no-editable` clean environment installation with portable `samples/` discovery, Altair chart parity across `AppTest`, fault-injected JSearch fallback accounting, and clean public repository export audits.
- **Verified live (`gemini-3.5-flash-lite` + Adzuna):** End-to-end `"Data Analyst, Bangalore"` and dual-interrupt `"Engineer, Texas"` (`clarify` -> `edit max_days_old=14` -> `approve`) runs, async `Send` worker overlap (`max_observed_concurrency=2`), cross-thread `InMemoryStore` preference reuse and override, and graceful degradation during transient Gemini `503 UNAVAILABLE` responses.
- **Known limits:** Live JSearch fallback stays unverified (`JSEARCH_API_KEY` absent in local config); targeted `<5` seniority fixes added after live Test B have not rerun against live providers; `InMemorySaver` and `InMemoryStore` reset on process restart; automated Chrome DevTools UI inspection failed without a Chrome debugging port, leaving live browser layout for direct verification on `http://127.0.0.1:8501`.
