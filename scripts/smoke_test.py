"""Phase 0 API Reality Check for Gemini and Adzuna.

Verifies credentials, supported runtime models, structured output, LangChain
tool calling, Adzuna locations, pagination, max results_per_page, response
fields, description lengths, salary coverage, and accessible rate-limit headers.

Never prints or logs API keys, app IDs, or raw request URLs containing secrets.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from google import genai
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
SECRET_QUERY_RE = re.compile(r"(app_id|app_key|key)=[^&\s]+", re.IGNORECASE)


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Remove query credentials and known secret substrings from log output."""
    sanitized = SECRET_QUERY_RE.sub(r"\1=[REDACTED]", text)
    for secret in extra_secrets or []:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


class SmokeStructuredCheck(BaseModel):
    """Minimal Pydantic schema to test Gemini structured output."""

    role: str = Field(description="Normalized job title.")
    location: str = Field(description="Normalized target city or region.")
    is_clear: bool = Field(description="True if role and location are unambiguous.")


@tool
def probe_jobs_search(
    role: str,
    location: str,
    country_code: str = "in",
    max_days_old: int = 30,
) -> str:
    """Search job postings for a role and location in a country."""
    return f"Probe invoked for {role} in {location} ({country_code}, {max_days_old}d)"


def _get_gemini_credentials() -> tuple[str | None, str]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key and api_key.startswith("your_"):
        api_key = None
    model_name = os.getenv("GEMINI_MODEL", "").strip()
    return api_key, model_name


def _get_adzuna_credentials() -> tuple[str | None, str | None]:
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if app_id and app_id.startswith("your_"):
        app_id = None
    if app_key and app_key.startswith("your_"):
        app_key = None
    return app_id, app_key


def check_gemini(model_override: str | None = None) -> dict[str, Any]:
    """Run live verification checks against the Gemini API and LangChain."""
    api_key, env_model = _get_gemini_credentials()
    selected_model = (model_override or env_model).strip()
    report: dict[str, Any] = {
        "authenticated": False,
        "selected_model": selected_model or None,
        "supported_models": [],
        "text_generation": False,
        "structured_output": False,
        "tool_calling": False,
        "quota_notes": (
            "Gemini Developer API does not expose remaining RPM/RPD quota counts via "
            "REST; check Google AI Studio rate-limit dashboard for project quotas."
        ),
        "errors": [],
    }

    if not api_key:
        report["errors"].append(
            "Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in environment or .env."
        )
        return report

    secrets = [api_key]
    try:
        client = genai.Client(api_key=api_key)
        available = []
        for m in client.models.list():
            actions = list(getattr(m, "supported_actions", None) or [])
            if "generateContent" in actions:
                short_name = (m.name or "").removeprefix("models/")
                available.append(
                    {
                        "name": short_name,
                        "display_name": getattr(m, "display_name", None),
                        "input_token_limit": getattr(m, "input_token_limit", None),
                        "output_token_limit": getattr(m, "output_token_limit", None),
                    }
                )
        report["authenticated"] = True
        report["supported_models"] = available
    except Exception as exc:
        report["errors"].append(
            f"Gemini authentication/model listing failed: {redact_secrets(str(exc), secrets)}"
        )
        return report

    model_names = {m["name"] for m in report["supported_models"]}
    if not selected_model:
        report["errors"].append(
            "GEMINI_MODEL is not set; pick one of the supported models listed above."
        )
        return report
    if selected_model not in model_names:
        report["errors"].append(
            f"Configured GEMINI_MODEL='{selected_model}' not found in generateContent models."
        )

    try:
        llm = ChatGoogleGenerativeAI(
            model=selected_model,
            google_api_key=api_key,
            max_retries=1,
            timeout=60,
        )
    except Exception as exc:
        report["errors"].append(
            f"ChatGoogleGenerativeAI init failed: {redact_secrets(str(exc), secrets)}"
        )
        return report

    # 1. Basic text generation
    try:
        msg = llm.invoke("Reply with exactly: OK")
        content = getattr(msg, "content", "")
        report["text_generation"] = bool(content)
        report["text_sample"] = str(content)[:120]
        report["usage_metadata"] = getattr(msg, "usage_metadata", None)
    except Exception as exc:
        report["errors"].append(
            f"Basic text generation failed: {redact_secrets(str(exc), secrets)}"
        )

    # 2. Pydantic structured output
    try:
        structured_llm = llm.with_structured_output(SmokeStructuredCheck)
        parsed = structured_llm.invoke(
            "Assess this hiring request: Senior Data Analyst in Bangalore."
        )
        report["structured_output"] = isinstance(parsed, SmokeStructuredCheck)
        report["structured_sample"] = (
            parsed.model_dump() if isinstance(parsed, BaseModel) else str(parsed)
        )
    except Exception as exc:
        report["errors"].append(
            f"Structured output failed: {redact_secrets(str(exc), secrets)}"
        )

    # 3. LangChain tool binding and tool-call generation
    try:
        tool_llm = llm.bind_tools([probe_jobs_search])
        tool_msg = tool_llm.invoke(
            "Call probe_jobs_search to find Data Analyst jobs in Bangalore, India "
            "over the last 30 days."
        )
        tool_calls = getattr(tool_msg, "tool_calls", []) or []
        report["tool_calling"] = len(tool_calls) > 0 and any(
            tc.get("name") == "probe_jobs_search" for tc in tool_calls
        )
        report["tool_calls_sample"] = [
            {"name": tc.get("name"), "args": tc.get("args"), "has_id": bool(tc.get("id"))}
            for tc in tool_calls
        ]
    except Exception as exc:
        report["errors"].append(
            f"Tool binding/calling failed: {redact_secrets(str(exc), secrets)}"
        )

    return report


def _adzuna_get(
    client: httpx.Client,
    app_id: str,
    app_key: str,
    country: str,
    page: int,
    params: dict[str, Any],
) -> tuple[int, dict[str, str], dict[str, Any] | str]:
    url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
    query = {"app_id": app_id, "app_key": app_key, **params}
    secrets = [app_id, app_key]
    try:
        resp = client.get(url, params=query)
        headers = {
            k.lower(): v
            for k, v in resp.headers.items()
            if "rate" in k.lower() or "limit" in k.lower() or "retry" in k.lower()
        }
        try:
            body: dict[str, Any] | str = resp.json()
        except Exception:
            body = redact_secrets(resp.text[:500], secrets)
        return resp.status_code, headers, body
    except Exception as exc:
        return 0, {}, redact_secrets(str(exc), secrets)


def _summarize_adzuna_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"count_returned": 0}

    top_keys = sorted({k for r in results for k in r.keys()})
    desc_lengths = [len((r.get("description") or "")) for r in results]
    truncated_desc_count = sum(
        1 for r in results if (r.get("description") or "").rstrip().endswith("...")
    )
    predicted_values = sorted(
        {f"{type(r.get('salary_is_predicted')).__name__}:{r.get('salary_is_predicted')!r}" for r in results}
    )

    disclosed = 0
    predicted = 0
    missing = 0
    for r in results:
        has_sal = r.get("salary_min") is not None or r.get("salary_max") is not None
        pred_raw = r.get("salary_is_predicted")
        is_pred = str(pred_raw).strip().lower() in {"1", "true", "yes"}
        if has_sal and not is_pred and pred_raw is not None:
            disclosed += 1
        elif has_sal and is_pred:
            predicted += 1
        else:
            missing += 1

    salary_samples = [
        {
            "salary_min": r.get("salary_min"),
            "salary_max": r.get("salary_max"),
            "salary_is_predicted": r.get("salary_is_predicted"),
            "contract_time": r.get("contract_time"),
            "contract_type": r.get("contract_type"),
        }
        for r in results
        if r.get("salary_min") is not None or r.get("salary_max") is not None
    ][:3]

    sample = results[0]
    return {
        "count_returned": len(results),
        "item_keys": top_keys,
        "sample_id": sample.get("id"),
        "sample_title": sample.get("title"),
        "sample_company": (sample.get("company") or {}).get("display_name"),
        "sample_location": sample.get("location"),
        "sample_created": sample.get("created"),
        "sample_redirect_url_domain": (
            sample.get("redirect_url", "").split("/")[2]
            if sample.get("redirect_url", "").startswith("http")
            else None
        ),
        "description_len_min": min(desc_lengths),
        "description_len_median": int(statistics.median(desc_lengths)),
        "description_len_max": max(desc_lengths),
        "descriptions_ending_ellipsis": truncated_desc_count,
        "salary_is_predicted_observed": predicted_values,
        "salary_samples": salary_samples,
        "salary_coverage": {
            "disclosed": disclosed,
            "predicted": predicted,
            "missing_or_unflagged": missing,
            "disclosed_pct": round(disclosed / len(results) * 100, 1),
            "any_salary_pct": round((disclosed + predicted) / len(results) * 100, 1),
        },
    }


def check_adzuna() -> dict[str, Any]:
    """Run live verification probes against the Adzuna Jobs API."""
    app_id, app_key = _get_adzuna_credentials()
    report: dict[str, Any] = {
        "authenticated": False,
        "probes": {},
        "pagination": {},
        "max_results_per_page": {},
        "rate_limit_headers": {},
        "errors": [],
    }

    if not app_id or not app_key:
        missing = []
        if not app_id:
            missing.append("ADZUNA_APP_ID")
        if not app_key:
            missing.append("ADZUNA_APP_KEY")
        report["errors"].append(f"Missing {', '.join(missing)} in environment or .env.")
        return report

    with httpx.Client(timeout=20.0) as client:
        probes = [
            ("in_data_analyst_bangalore", "in", 1, {"what": "Data Analyst", "where": "Bangalore", "results_per_page": 50, "max_days_old": 30}),
            ("us_mech_eng_austin_tx", "us", 1, {"what": "Mechanical Engineer", "where": "Austin, Texas", "results_per_page": 50, "max_days_old": 30}),
            ("us_mech_eng_austin", "us", 1, {"what": "Mechanical Engineer", "where": "Austin", "results_per_page": 50, "max_days_old": 30}),
        ]

        all_results_for_salary: list[dict[str, Any]] = []
        for label, country, page, params in probes:
            status, headers, body = _adzuna_get(client, app_id, app_key, country, page, params)
            if headers:
                report["rate_limit_headers"][label] = headers
            if status == 200 and isinstance(body, dict):
                report["authenticated"] = True
                results = body.get("results", []) or []
                all_results_for_salary.extend(results)
                report["probes"][label] = {
                    "status": status,
                    "response_keys": sorted(body.keys()),
                    "total_reported_count": body.get("count"),
                    "mean_salary": body.get("mean"),
                    "summary": _summarize_adzuna_results(results),
                }
            else:
                report["probes"][label] = {"status": status, "error_body": body}
                report["errors"].append(f"Probe {label} returned HTTP {status}.")

        # Pagination test on Bangalore Data Analyst page 2
        status_p2, _, body_p2 = _adzuna_get(
            client,
            app_id,
            app_key,
            "in",
            2,
            {"what": "Data Analyst", "where": "Bangalore", "results_per_page": 20, "max_days_old": 30},
        )
        status_p1, _, body_p1 = _adzuna_get(
            client,
            app_id,
            app_key,
            "in",
            1,
            {"what": "Data Analyst", "where": "Bangalore", "results_per_page": 20, "max_days_old": 30},
        )
        if status_p1 == 200 and status_p2 == 200 and isinstance(body_p1, dict) and isinstance(body_p2, dict):
            ids_p1 = {str(r.get("id")) for r in (body_p1.get("results") or [])}
            ids_p2 = {str(r.get("id")) for r in (body_p2.get("results") or [])}
            report["pagination"] = {
                "page_1_count": len(ids_p1),
                "page_2_count": len(ids_p2),
                "overlap_ids": len(ids_p1 & ids_p2),
            }

        # Max results_per_page probe (50 vs 100)
        for rpp in (50, 100):
            st, _, bd = _adzuna_get(
                client,
                app_id,
                app_key,
                "in",
                1,
                {"what": "Data Analyst", "where": "Bangalore", "results_per_page": rpp},
            )
            returned = len(bd.get("results") or []) if isinstance(bd, dict) else None
            report["max_results_per_page"][str(rpp)] = {
                "status": st,
                "returned": returned,
            }

        if all_results_for_salary:
            report["combined_salary_coverage"] = _summarize_adzuna_results(
                all_results_for_salary
            )["salary_coverage"]

    return report


def _print_gemini_report(report: dict[str, Any], verbose: bool = False) -> None:
    print("\n=== GEMINI SMOKE TEST ===")
    print(f"Authenticated:     {report['authenticated']}")
    print(f"Configured model:  {report['selected_model']}")
    print(f"Text generation:   {report['text_generation']}")
    print(f"Structured output: {report['structured_output']}")
    print(f"Tool calling:      {report['tool_calling']}")
    if report.get("usage_metadata"):
        print(f"Usage metadata:    {report['usage_metadata']}")
    if report.get("structured_sample"):
        print(f"Structured sample: {report['structured_sample']}")
    if report.get("tool_calls_sample"):
        print(f"Tool call sample:  {report['tool_calls_sample']}")
    models = report.get("supported_models", [])
    print(f"Supported models:  {len(models)} generateContent models found")
    for m in (models if verbose else models[:10]):
        print(
            f"  - {m['name']} "
            f"(in={m['input_token_limit']}, out={m['output_token_limit']})"
        )
    print(f"Quota notes:       {report['quota_notes']}")
    for err in report["errors"]:
        print(f"[ERROR] {err}")


def _print_adzuna_report(report: dict[str, Any]) -> None:
    print("\n=== ADZUNA SMOKE TEST ===")
    print(f"Authenticated:     {report['authenticated']}")
    for label, probe in report.get("probes", {}).items():
        print(f"\n-- Probe: {label} (HTTP {probe.get('status')}) --")
        if "summary" in probe:
            s = probe["summary"]
            print(f"  Total API count: {probe.get('total_reported_count')}")
            print(f"  Returned count:  {s.get('count_returned')}")
            print(f"  Response keys:   {probe.get('response_keys')}")
            print(f"  Item keys:       {s.get('item_keys')}")
            print(f"  Sample ID/Title: {s.get('sample_id')} / {s.get('sample_title')}")
            print(f"  Sample Company:  {s.get('sample_company')}")
            print(f"  Sample Location: {s.get('sample_location')}")
            print(f"  Sample Created:  {s.get('sample_created')}")
            print(f"  Redirect domain: {s.get('sample_redirect_url_domain')}")
            print(
                f"  Desc lengths:    min={s.get('description_len_min')}, "
                f"median={s.get('description_len_median')}, "
                f"max={s.get('description_len_max')}, "
                f"ellipsis_ending={s.get('descriptions_ending_ellipsis')}"
            )
            print(f"  Pred flag vals:  {s.get('salary_is_predicted_observed')}")
            print(f"  Salary samples:  {s.get('salary_samples')}")
            print(f"  Salary coverage: {s.get('salary_coverage')}")
        else:
            print(f"  Error body:      {probe.get('error_body')}")
    if report.get("pagination"):
        print(f"\nPagination (p1 vs p2): {report['pagination']}")
    if report.get("max_results_per_page"):
        print(f"Max results_per_page:  {report['max_results_per_page']}")
    if report.get("rate_limit_headers"):
        print(f"Rate limit headers:    {report['rate_limit_headers']}")
    if report.get("combined_salary_coverage"):
        print(f"Combined salary cov.:  {report['combined_salary_coverage']}")
    for err in report["errors"]:
        print(f"[ERROR] {err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0 Gemini and Adzuna API smoke tests.")
    parser.add_argument("--gemini-only", action="store_true", help="Only run Gemini checks.")
    parser.add_argument("--adzuna-only", action="store_true", help="Only run Adzuna checks.")
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_MODEL.")
    parser.add_argument("--verbose", action="store_true", help="Print all supported models.")
    args = parser.parse_args(argv)

    repo_env = Path(__file__).resolve().parent.parent / ".env"
    if repo_env.exists():
        load_dotenv(dotenv_path=repo_env)
    else:
        load_dotenv()

    run_gemini = not args.adzuna_only
    run_adzuna = not args.gemini_only
    exit_code = 0

    if run_gemini:
        g_report = check_gemini(model_override=args.model)
        _print_gemini_report(g_report, verbose=args.verbose)
        if g_report["errors"] or not (
            g_report["authenticated"]
            and g_report["text_generation"]
            and g_report["structured_output"]
            and g_report["tool_calling"]
        ):
            exit_code = 1

    if run_adzuna:
        a_report = check_adzuna()
        _print_adzuna_report(a_report)
        if a_report["errors"] or not a_report["authenticated"]:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
