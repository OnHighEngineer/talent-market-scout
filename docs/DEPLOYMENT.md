# Streamlit Community Cloud Deployment Guide

TalentScout runs on Streamlit Community Cloud using `app.py` as the entry point and `pyproject.toml` plus `uv.lock` for deterministic dependency management.

## 1. Safety Model for Public Deployments

Anonymous visitors landing on the hosted app can run **Offline demo** (synthetic fixtures, zero outbound calls) and inspect historical **Saved reports** (`samples/`) with zero API credentials.

When `HOSTED_DEPLOYMENT=true` (or inside Streamlit Community Cloud `/mount/src` containers):

- Both the Streamlit UI layer (`app.py`) and backend execution boundaries (`src/talent_scout/config.py`, `src/talent_scout/graph.py`, `src/talent_scout/nodes/search.py`, `src/talent_scout/ui_helpers.py`) lock **Live research** before any Gemini, Adzuna, or JSearch call runs.
- Enabling hosted live API calls requires **both** `ALLOW_HOSTED_LIVE_RESEARCH = true` **and** a non-empty `LIVE_RESEARCH_ACCESS_TOKEN`, checked via constant-time `hmac.compare_digest` before execution.
- Keep `.env` and `.streamlit/secrets.toml` out of Git (`.gitignore` excludes both).

## 2. Clean Local Verification Before Deploying

Verify that the locked dependencies, `src/` package layout, and portable `samples/` lookup work outside editable local paths:

```bash
uv lock --check
uv venv /tmp/ts-clean-venv --python 3.12
UV_PROJECT_ENVIRONMENT=/tmp/ts-clean-venv uv sync --locked --no-dev --no-editable
/tmp/ts-clean-venv/bin/streamlit run app.py
```

On Windows PowerShell:

```powershell
uv lock --check
$env:UV_PROJECT_ENVIRONMENT = "$env:TEMP\ts-clean-venv"
uv sync --locked --no-dev --no-editable
& "$env:TEMP\ts-clean-venv\Scripts\streamlit.exe" run app.py
```

## 3. Deploying to Streamlit Community Cloud

1. **Prepare a clean public repository/branch:** Run `uv run python scripts/prepare_public_submission.py --orphan-branch public` (or `--output-dir <dir>`) so confidential assessment PDFs, private interview notes, internal dev plans, and `.env` remain excluded from the public repository history.
2. **Create app in Streamlit Community Cloud** ([https://share.streamlit.io](https://share.streamlit.io)):
   - **Repository:** Select your sanitized public GitHub repository.
   - **Branch:** Select `public` (or `main` if pushed to a standalone public repository).
   - **Main file path:** `app.py`
   - **Advanced settings -> Python version:** Select **3.12** (matches `uv.lock` and `requires-python >= 3.11`).
   - **Dependencies:** Keep `pyproject.toml` and `uv.lock` together as the single dependency configuration (Community Cloud prioritizes `uv.lock` natively and warns against mixing `requirements.txt` alongside `uv.lock`).
3. **Configure Secrets (Optional, Only If Allowing Operator-Gated Live Research):**
   - For an offline-only public demo, leave **Secrets** blank.
   - To enable password-gated live research for authorized evaluators, paste TOML into **Advanced settings -> Secrets**:

```toml
HOSTED_DEPLOYMENT = true
ALLOW_HOSTED_LIVE_RESEARCH = true
LIVE_RESEARCH_ACCESS_TOKEN = "replace-with-strong-operator-passphrase"

GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
ADZUNA_APP_ID = "your-adzuna-app-id"
ADZUNA_APP_KEY = "your-adzuna-app-key"

# Optional JSearch fallback (leave unset for Adzuna-only budget of 3 HTTP requests)
# JSEARCH_API_KEY = "your-openwebninja-jsearch-key"
```

## 4. Operational Limitations on Community Cloud

- **RAM-scoped state:** LangGraph `InMemorySaver` checkpoints (multi-turn `interrupt()` / `Command(resume=...)` threads) and `InMemoryStore` cross-thread preferences reside in the app container's RAM. Both reset if Streamlit restarts or sleeps the container.
- **No external database:** Reports generated live or offline can be downloaded directly as Markdown and JSON during the session; historical persistence across container restarts is outside assessment scope.
