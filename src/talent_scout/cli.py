"""CLI entry point for TalentScout market intelligence LangGraph workflow."""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

import os
from talent_scout.config import (
    Settings,
    authorize_live_execution,
    get_shared_live_usage_tracker,
    load_settings,
    redact_secrets,
)
from talent_scout.llm import build_chat_model
from talent_scout.nodes.filtering import classify_posting_seniority_and_experience
from talent_scout.nodes.intake import extract_request_seniority_and_experience
from talent_scout.graph import (
    build_graph,
    close_llm_async_clients,
    create_checkpointer,
    create_store,
    run_coro_sync,
)
from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import (
    BatchExtractionResult,
    BriefDraft,
    ExtractedSkill,
    HiringRequest,
    IntakeAssessment,
    MarketInsight,
    PostingExtraction,
    SearchPlan,
)
from talent_scout.tools.adzuna import AdzunaClient
from talent_scout.tools.jsearch import JSearchClient


class _FixtureLLM:
    """Offline deterministic model double used strictly when --mode fixture is selected."""

    def with_structured_output(self, schema: type[Any], **_: Any) -> RunnableLambda:
        if schema is IntakeAssessment:
            return RunnableLambda(self._assess)
        if schema is SearchPlan:
            return RunnableLambda(self._plan)
        if schema is BatchExtractionResult:
            return RunnableLambda(self._extract)
        if schema is BriefDraft:
            return RunnableLambda(self._brief)
        raise ValueError(f"Unsupported fixture schema: {schema}")

    def bind_tools(self, tools: list[Any], **_: Any) -> RunnableLambda:
        return RunnableLambda(self._select_tool)

    @staticmethod
    def _resolve_target(user_text: str) -> dict[str, Any]:
        low = user_text.lower()
        parts = low.split("clarification history:", 1)
        original = parts[0]
        history_block = parts[1] if len(parts) > 1 else ""
        answers = re.findall(r"\|\s*a:\s*([^\n]+)", history_block)
        # Prioritize clarification answers over ambiguous text in the initial request.
        prioritized = (" ".join(reversed(answers)) + " " + original).strip()
        answer_text = " ".join(reversed(answers)).strip()

        seniority_req, min_y, max_y = extract_request_seniority_and_experience(prioritized)
        role: str | None = None
        discipline: str | None = None
        variants: list[str] = []
        if "mechanical" in prioritized:
            role = "Mechanical Engineer"
            discipline = "mechanical"
            variants = ["Mechanical Engineer", "Mechanical Design Engineer"]
        elif "software" in prioritized or re.search(r"\bswe\b", prioritized):
            role = "Software Engineer"
            discipline = "software"
            variants = ["Software Engineer", "Backend Software Engineer"]
        elif "data analyst" in prioritized:
            if seniority_req == "junior":
                role = "Junior Data Analyst"
                variants = ["Junior Data Analyst", "Data Analyst"]
            elif seniority_req == "associate":
                role = "Associate Data Analyst"
                variants = ["Associate Data Analyst", "Data Analyst"]
            elif seniority_req == "senior" or "senior" in prioritized or re.search(r"\bsr\b", prioritized):
                role = "Senior Data Analyst"
                variants = ["Senior Data Analyst", "Data Analyst"]
                seniority_req = seniority_req or "senior"
            elif max_y is not None and max_y <= 2:
                role = "Data Analyst"
                variants = ["Data Analyst"]
            else:
                role = "Data Analyst"
                variants = ["Data Analyst", "Senior Data Analyst"]
            discipline = "data"
        elif "engineer" in prioritized:
            role = "Engineer"

        loc_source = answer_text if any(
            tok in answer_text
            for tok in ("bengaluru", "bangalore", "austin", "texas", "statewide", "all of texas")
        ) else original

        location: str | None = None
        country_code: str | None = None
        broad_loc = False
        if "bengaluru" in loc_source:
            location, country_code = "Bengaluru", "in"
        elif "bangalore" in loc_source:
            location, country_code = "Bangalore", "in"
        elif "austin" in loc_source:
            location, country_code = "Austin, Texas", "us"
        elif "texas" in loc_source:
            location, country_code = "Texas", "us"
            broad_loc = not any(m in loc_source for m in ("statewide", "all of texas", "across texas"))
        else:
            broad_loc = True

        return {
            "role": role,
            "discipline": discipline,
            "variants": variants,
            "location": location,
            "country_code": country_code,
            "broad_loc": broad_loc,
            "seniority": seniority_req,
            "min_experience_years": min_y,
            "max_experience_years": max_y,
        }

    @classmethod
    def _assess(cls, messages: Any) -> IntakeAssessment:
        user_text = str(getattr(messages[-1], "content", messages[-1]))
        t = cls._resolve_target(user_text)
        has_role = bool(t["role"]) and t["discipline"] is not None
        has_loc = bool(t["location"]) and not t["broad_loc"]

        if has_role and has_loc:
            return IntakeAssessment(
                is_clear=True,
                parsed_request=HiringRequest(
                    role=t["role"],
                    discipline=t["discipline"],
                    location=t["location"],
                    country_code=t["country_code"],
                    seniority=t["seniority"],
                    min_experience_years=t["min_experience_years"],
                    max_experience_years=t["max_experience_years"],
                ),
            )

        questions: list[str] = []
        if not has_role:
            questions.append(
                "Which specific engineering discipline are you hiring for?"
                if t["role"] == "Engineer"
                else "Which specific job role or discipline are you hiring for?"
            )
        if not has_loc:
            if t["location"] == "Texas":
                questions.append("Should the search cover all of Texas or a specific city such as Austin?")
            else:
                questions.append("Which target city and country should this search cover?")

        return IntakeAssessment(
            is_clear=False,
            parsed_request=HiringRequest(
                role=t["role"],
                discipline=t["discipline"],
                location=t["location"],
                country_code=t["country_code"],
                seniority=t["seniority"],
                min_experience_years=t["min_experience_years"],
                max_experience_years=t["max_experience_years"],
            ),
            clarification_questions=questions,
        )

    @classmethod
    def _plan(cls, messages: Any) -> SearchPlan:
        user_text = str(getattr(messages[-1], "content", messages[-1]))
        t = cls._resolve_target(user_text)
        days_m = re.search(r"Target max_days_old:\s*(\d+)", user_text)
        target_days = int(days_m.group(1)) if days_m else 30
        req_m = re.search(r"HiringRequest:\s*(\{.*?\})\n", user_text)
        work_mode = "unspecified"
        if req_m:
            try:
                work_mode = json.loads(req_m.group(1)).get("work_mode") or "unspecified"
            except Exception:
                pass
        role = t["role"] or "Senior Data Analyst"
        return SearchPlan(
            primary_role=role,
            title_variants=t["variants"] or [role],
            country_code=t["country_code"] or "in",
            location=t["location"] or "Bangalore",
            seniority=t["seniority"] or ("senior" if "senior" in role.lower() else None),
            min_experience_years=t["min_experience_years"],
            max_experience_years=t["max_experience_years"],
            work_mode=work_mode,
            max_days_old=target_days,
            target_postings=50,
        )

    @classmethod
    def _select_tool(cls, messages: Any) -> AIMessage:
        user_text = str(getattr(messages[-1], "content", messages[-1]))
        t = cls._resolve_target(user_text)
        plan_what = t["role"] or "Senior Data Analyst"
        plan_where = t["location"] or "Bangalore"
        plan_cc = t["country_code"] or "in"
        plan_days = 30
        plan_results = 50
        plan_m = re.search(r"SearchPlan:\s*(\{.*?\})\n", user_text)
        if plan_m:
            try:
                p_obj = json.loads(plan_m.group(1))
                variants = p_obj.get("title_variants") or []
                plan_what = variants[0] if variants else (p_obj.get("primary_role") or plan_what)
                plan_where = p_obj.get("location") or plan_where
                plan_cc = p_obj.get("country_code") or plan_cc
                plan_days = int(p_obj.get("max_days_old") or 30)
                plan_results = min(50, max(1, int(p_obj.get("target_postings") or 50)))
            except Exception:
                pass
        args = {
            "what": plan_what,
            "where": plan_where,
            "country_code": plan_cc,
            "page": 1,
            "results_per_page": plan_results,
            "max_days_old": plan_days,
        }
        return AIMessage(
            content="",
            tool_calls=[{"id": "fixture_call_1", "name": "search_jobs", "args": args}],
        )

    @staticmethod
    def _extract(messages: Any) -> BatchExtractionResult:
        prompt = str(getattr(messages[-1], "content", messages[-1]))
        ids = re.findall(r'<untrusted_job_posting id="([^"]+)">', prompt)
        extractions: list[PostingExtraction] = []
        for pid in ids:
            block_match = re.search(
                rf'<untrusted_job_posting id="{re.escape(pid)}">(.*?)</untrusted_job_posting>',
                prompt,
                re.DOTALL,
            )
            block = block_match.group(1) if block_match else ""
            skills: list[ExtractedSkill] = []
            for candidate in ("SQL", "Python", "Looker", "dbt", "SolidWorks", "FEA", "Docker", "Kubernetes"):
                if candidate.lower() in block.lower():
                    skills.append(ExtractedSkill(skill=candidate, evidence_snippet=candidate))
            title_m = re.search(r"Title:\s*(.+)", block)
            desc_m = re.search(r"Snippet:\s*(.+)", block)
            ev = classify_posting_seniority_and_experience(
                title_m.group(1) if title_m else "",
                desc_m.group(1) if desc_m else "",
            )
            extractions.append(
                PostingExtraction(
                    posting_id=pid,
                    skills=skills,
                    seniority=ev.category,
                    min_experience_years=ev.min_experience_years,
                    max_experience_years=ev.max_experience_years,
                    seniority_evidence=ev.evidence,
                )
            )
        return BatchExtractionResult(extractions=extractions)

    @staticmethod
    def _brief(messages: Any) -> BriefDraft:
        prompt = str(getattr(messages[-1], "content", messages[-1]))
        m_ids = re.search(r"Valid all_posting_ids(?:\s*\(sample\))?:\s*(\[[^\]]*\])", prompt)
        all_ids = [s.strip().strip("'\"") for s in m_ids.group(1).strip("[]").split(",") if s.strip()] if m_ids else []
        n = len(all_ids)
        if "fix-us-1" in prompt:
            is_sw = "Software Engineer" in prompt
            role_title = "Software Engineer" if is_sw else "Mechanical Engineer"
            skills = ["Python", "Docker"] if is_sw else ["SolidWorks", "FEA"]
            skill_finding = (
                "Python and Docker appear in 1 of 1 analyzed postings."
                if is_sw
                else "SolidWorks and FEA appear in 1 of 1 analyzed postings."
            )
            return BriefDraft(
                summary=(
                    f"Retrieved 1 synthetic fixture posting for {role_title} in Austin, Texas. "
                    "Evidence reflects an offline fixture demonstration rather than live market coverage."
                ),
                insights=[
                    MarketInsight(
                        category="demand",
                        finding="Retrieved 1 unique relevant posting across 1 known employer.",
                        confidence="Low",
                        evidence_count=1,
                        denominator=1,
                        supporting_posting_ids=["fix-us-1"],
                    ),
                    MarketInsight(
                        category="skills",
                        finding=skill_finding,
                        confidence="Low",
                        evidence_count=1,
                        denominator=1,
                        supporting_posting_ids=["fix-us-1"],
                    ),
                ],
                suggested_job_title=role_title,
                salary_band_note="Unavailable",
                top_skills=skills,
                hiring_outlook="Competitive",
                outlook_reason="Provisional fixture outlook: 1 posting cannot establish hiring difficulty.",
            )
        if "fix-in-se-1" in prompt:
            city_name = "Bengaluru" if "Bengaluru" in prompt else "Bangalore"
            return BriefDraft(
                summary=(
                    f"Retrieved 2 synthetic fixture postings for Software Engineer in {city_name}. "
                    "Evidence reflects an offline fixture demonstration rather than live market coverage."
                ),
                insights=[
                    MarketInsight(
                        category="demand",
                        finding="Retrieved 2 unique relevant postings across 2 known employers.",
                        confidence="Low",
                        evidence_count=2,
                        denominator=2,
                        supporting_posting_ids=["fix-in-se-1", "fix-in-se-2"],
                    ),
                    MarketInsight(
                        category="skills",
                        finding="Python appears in 2 of 2 analyzed postings.",
                        confidence="Low",
                        evidence_count=2,
                        denominator=2,
                        supporting_posting_ids=["fix-in-se-1", "fix-in-se-2"],
                    ),
                ],
                suggested_job_title="Software Engineer",
                salary_band_note="Unavailable",
                top_skills=["Python", "SQL", "Docker", "Kubernetes"],
                hiring_outlook="Competitive",
                outlook_reason="Provisional fixture outlook: 2 postings cannot establish hiring difficulty.",
            )
        req_m = re.search(r"HiringRequest:\s*(\{.*?\})\n", prompt)
        req_role = "Senior Data Analyst"
        if req_m:
            try:
                req_role = json.loads(req_m.group(1)).get("role") or req_role
            except Exception:
                pass
        used_ids = all_ids or ["fix-in-1", "fix-in-2"]
        cnt = len(used_ids)
        return BriefDraft(
            summary=(
                f"Retrieved {cnt} synthetic fixture postings for {req_role} in Bangalore. "
                "Evidence reflects an offline fixture demonstration rather than live market coverage."
            ),
            insights=[
                MarketInsight(
                    category="demand",
                    finding=f"Retrieved {cnt} unique relevant postings in this sample.",
                    confidence="Low",
                    evidence_count=cnt,
                    denominator=cnt,
                    supporting_posting_ids=used_ids,
                ),
            ],
            suggested_job_title=req_role,
            salary_band_note="Unavailable",
            top_skills=["SQL", "Python", "Looker", "dbt"],
            hiring_outlook="Competitive",
            outlook_reason=f"Provisional fixture outlook: {cnt} posting(s) cannot establish hiring difficulty.",
        )


def _fixture_http_handler(request: httpx.Request) -> httpx.Response:
    what = str(request.url.params.get("what") or "").lower()
    where = str(request.url.params.get("where") or "").lower()
    if "/in/" in request.url.path:
        city = "Bengaluru" if "bengaluru" in where else "Bangalore"
        loc_obj = {
            "display_name": f"{city}, Karnataka",
            "area": ["India", "Karnataka", city],
        }
        if "software" in what:
            results = [
                {
                    "id": "fix-in-se-1",
                    "title": "Software Engineer",
                    "company": {"display_name": "Fixture Cloud Systems"},
                    "location": loc_obj,
                    "redirect_url": "",
                    "created": "2026-12-06T10:00:00Z",
                    "description": f"Build Python, SQL, Docker, and Kubernetes services in {city}.",
                    "salary_min": 1600000,
                    "salary_max": 2400000,
                    "salary_is_predicted": "0",
                },
                {
                    "id": "fix-in-se-2",
                    "title": "Backend Software Engineer",
                    "company": {"display_name": "Fixture Payments Labs"},
                    "location": loc_obj,
                    "redirect_url": "",
                    "created": "2026-12-09T10:00:00Z",
                    "description": f"Scale distributed Python and SQL APIs on Kubernetes in {city}.",
                    "salary_min": 1800000,
                    "salary_max": 2600000,
                    "salary_is_predicted": "0",
                },
            ]
            return httpx.Response(200, json={"count": 2, "results": results})
        senior_rows = [
            {
                "id": "fix-in-1",
                "title": "Senior Data Analyst",
                "company": {"display_name": "Fixture Analytics India"},
                "location": loc_obj,
                "redirect_url": "",
                "created": "2026-12-05T10:00:00Z",
                "description": f"Lead SQL, Python, and Looker reporting in {city}. Requires 5+ years experience.",
                "salary_min": 1400000,
                "salary_max": 2000000,
                "salary_is_predicted": "0",
            },
            {
                "id": "fix-in-2",
                "title": "Senior Data Analyst - Product",
                "company": {"display_name": "Fixture Cloud Co"},
                "location": loc_obj,
                "redirect_url": "",
                "created": "2026-12-08T10:00:00Z",
                "description": "Experimentation, SQL, dbt, and product metrics.",
                "salary_min": 1500000,
                "salary_max": 2200000,
                "salary_is_predicted": "0",
            },
        ]
        if "senior" in what:
            return httpx.Response(200, json={"count": 2, "results": senior_rows})
        mixed_rows = senior_rows + [
            {
                "id": "fix-in-jr-1",
                "title": "Junior Data Analyst",
                "company": {"display_name": "Fixture Growth Co"},
                "location": loc_obj,
                "redirect_url": "",
                "created": "2026-12-09T10:00:00Z",
                "description": f"0-2 years experience in SQL and Python reporting in {city}.",
                "salary_min": 600000,
                "salary_max": 850000,
                "salary_is_predicted": "0",
            },
            {
                "id": "fix-in-assoc-1",
                "title": "Associate Data Analyst",
                "company": {"display_name": "Fixture FinTech Labs"},
                "location": loc_obj,
                "redirect_url": "",
                "created": "2026-12-10T10:00:00Z",
                "description": f"SQL and Looker dashboards in {city}.",
                "salary_min": 850000,
                "salary_max": 1150000,
                "salary_is_predicted": "0",
            },
            {
                "id": "fix-in-unk-1",
                "title": "Data Analyst",
                "company": {"display_name": "Fixture Retail Ops"},
                "location": loc_obj,
                "redirect_url": "",
                "created": "2026-12-11T10:00:00Z",
                "description": f"Reporting, SQL, and dbt pipelines in {city}.",
                "salary_min": None,
                "salary_max": None,
                "salary_is_predicted": "0",
            },
        ]
        return httpx.Response(200, json={"count": len(mixed_rows), "results": mixed_rows})

    us_title = "Software Engineer" if "software" in what else "Mechanical Engineer"
    us_desc = (
        "Build Python services and Docker tooling in Austin."
        if "software" in what
        else "SolidWorks, FEA, and thermal packaging in Austin."
    )
    results = [
        {
            "id": "fix-us-1",
            "title": us_title,
            "company": {"display_name": "Fixture Thermal Systems"},
            "location": {
                "display_name": "Austin, Travis County",
                "area": ["US", "Texas", "Travis County", "Austin"],
            },
            "redirect_url": "",
            "created": "2026-12-10T10:00:00Z",
            "description": us_desc,
            "salary_min": 100000,
            "salary_max": 135000,
            "salary_is_predicted": "0",
        }
    ]
    return httpx.Response(200, json={"count": 1, "results": results})


def _build_runtime_for_mode(
    mode: str, settings: Settings
) -> tuple[Any, AdzunaClient, Settings]:
    if mode == "fixture":
        # Intentional fixture-mode override: keep 1-2 posting synthetic demos offline and
        # completely disable JSearch fallback even if JSEARCH_API_KEY is present in .env.
        fixture_settings = settings.model_copy(
            update={
                "min_relevant_postings": 1,
                "max_search_retries": 0,
                "jsearch_api_key": None,
                "primary_jobs_provider": "adzuna",
                "fallback_jobs_provider": "none",
                "jobs_fallback_enabled": False,
                "jsearch_max_http_requests_per_run": 0,
                "jsearch_max_credits_per_run": 0,
            }
        )
        client = AdzunaClient(
            "fixture-id",
            "fixture-key",
            transport=httpx.MockTransport(_fixture_http_handler),
        )
        return _FixtureLLM(), client, fixture_settings

    # Live mode: never substitute mocks silently.
    adzuna_client = AdzunaClient(
        app_id=settings.adzuna_app_id.get_secret_value() if settings.adzuna_app_id else None,
        app_key=settings.adzuna_app_key.get_secret_value() if settings.adzuna_app_key else None,
        max_http_attempts=settings.max_http_attempts,
        redact_settings=settings,
    )
    return None, adzuna_client, settings


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "brief").lower()).strip("-")
    return slug[:60] or "brief"


def _write_exports(
    *,
    json_text: str,
    md_text: str,
    stem: str,
    output_dir: str | None,
    output_file: str | None,
) -> list[Path]:
    written: list[Path] = []
    if output_dir:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        jpath = out_dir / f"{stem}.json"
        mpath = out_dir / f"{stem}.md"
        jpath.write_text(json_text, encoding="utf-8")
        mpath.write_text(md_text, encoding="utf-8")
        written.extend([jpath, mpath])
    if output_file:
        fpath = Path(output_file)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        if fpath.suffix.lower() == ".json":
            fpath.write_text(json_text, encoding="utf-8")
            written.append(fpath)
        elif fpath.suffix.lower() == ".md":
            fpath.write_text(md_text, encoding="utf-8")
            written.append(fpath)
        else:
            jpath = fpath.with_suffix(".json")
            mpath = fpath.with_suffix(".md")
            jpath.write_text(json_text, encoding="utf-8")
            mpath.write_text(md_text, encoding="utf-8")
            written.extend([jpath, mpath])
    return written


def main(
    argv: list[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(description="TalentScout CLI.")
    parser.add_argument(
        "--mode",
        choices=["fixture", "live"],
        default="fixture",
        help="Use 'fixture' (offline deterministic doubles) or 'live' (real Gemini + Adzuna).",
    )
    parser.add_argument(
        "--approve-live",
        action="store_true",
        help="Required explicit confirmation before making live Gemini/Adzuna API calls.",
    )
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Pause after search planning so you can approve, edit, or cancel before fetching jobs.",
    )
    parser.add_argument("--request", type=str, default=None, help="Natural-language hiring request.")
    parser.add_argument("--thread-id", type=str, default=None, help="LangGraph thread identifier.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to export JSON and Markdown brief files.")
    parser.add_argument("--output-file", type=str, default=None, help="Output file path (.json, .md, or base path for both).")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print brief/result as JSON.")
    args = parser.parse_args(argv)

    if args.mode == "live" and not args.approve_live:
        print(
            "Live mode requires explicit '--approve-live' flag to avoid unintended Adzuna API quota usage."
        )
        return 2

    settings = load_settings(load_env_file=(args.mode == "live"))
    thread_id = args.thread_id or f"cli-{uuid.uuid4().hex[:8]}"
    usage_tracker = get_shared_live_usage_tracker()
    live_authorized = False
    if args.mode == "live":
        ok, err_msg = authorize_live_execution(
            settings,
            confirm_live=args.approve_live,
            thread_id=thread_id,
            usage_tracker=usage_tracker,
        )
        if not ok:
            print(redact_secrets(err_msg or "Live execution blocked.", settings))
            return 2
        if settings.is_shared_live_cap_enabled():
            ok_slot, slot_err, _ = usage_tracker.acquire_run_slot(settings, thread_id=thread_id)
            if not ok_slot:
                print(redact_secrets(slot_err or "Live execution blocked.", settings))
                return 2
        live_authorized = True
    if args.approve_plan:
        settings = settings.model_copy(update={"require_plan_approval": True})
    llm, adzuna_client, run_settings = _build_runtime_for_mode(args.mode, settings)
    if args.mode == "live" and llm is None:
        llm = build_chat_model(run_settings)
    disabled_jsearch = (
        JSearchClient(
            api_key=None,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(503, text="Fixture mode disables live JSearch.")
            ),
        )
        if args.mode == "fixture"
        else None
    )
    checkpointer = create_checkpointer()
    store = create_store()
    graph = build_graph(
        settings=run_settings,
        checkpointer=checkpointer,
        store=store,
        llm=llm,
        adzuna_client=adzuna_client,
        jsearch_client=disabled_jsearch,
        parallel_batch_analysis=run_settings.parallel_batch_analysis,
        allow_live_execution=live_authorized,
        fixture_mode=(args.mode == "fixture"),
        usage_tracker=usage_tracker,
    )

    banner = "FIXTURE MODE (no live API calls)" if args.mode == "fixture" else "LIVE MODE (real Gemini + Adzuna)"
    print(f"=== TalentScout [{banner}] ===")

    raw_request = args.request or input_fn("Hiring request: ").strip()
    user_id = f"cli-user-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id, "user_id": user_id},
        "max_concurrency": run_settings.max_analysis_concurrency,
    }

    def _prompt_interrupt_answer(cur_state: dict[str, Any]) -> Any:
        payload = cur_state["__interrupt__"][0].value
        if isinstance(payload, dict) and payload.get("interrupt_type") == "search_plan_approval":
            sp = payload.get("search_plan") or {}
            bs = payload.get("budget_summary") or {}
            print(f"\nSearch Plan Approval (Round {payload.get('round_index', 1)}):")
            print(f"  Role:            {sp.get('primary_role')}")
            print(f"  Title variants:  {sp.get('title_variants')}")
            print(
                f"  Seniority/exp:   {sp.get('seniority') or 'mixed'} "
                f"({sp.get('min_experience_years')}-{sp.get('max_experience_years')})"
            )
            print(f"  Location:        {sp.get('location')} ({sp.get('country_code')})")
            print(f"  Max days old:    {sp.get('max_days_old')}")
            print(f"  Target postings: {sp.get('target_postings')}")
            print(
                f"  Budgets:         global_http={bs.get('max_http_requests_per_run')}, "
                f"adzuna_http={bs.get('adzuna_max_http_requests_per_run')}, "
                f"jsearch_fallback={bs.get('jsearch_fallback_enabled')} "
                f"(credits={bs.get('jsearch_max_credits_per_run')})"
            )
            if payload.get("validation_error"):
                print(f"  Validation err:  {payload.get('validation_error')}")
            return input_fn("Approve, edit (JSON or key=value), or cancel [approve/cancel]: ").strip()
        rnd = payload.get("clarification_round", "?")
        questions = payload.get("questions", [])
        print(f"\nClarification Round {rnd}:")
        for idx, q in enumerate(questions, start=1):
            print(f"  {idx}. {q}")
        return input_fn("Your clarification: ").strip()

    initial_payload = {
        "raw_request": raw_request,
        "is_synthetic_fixture": args.mode == "fixture",
    }
    if run_settings.parallel_batch_analysis:
        async def _execute_cli_session() -> dict[str, Any]:
            try:
                cur_state = await graph.ainvoke(initial_payload, config=config)
                while "__interrupt__" in cur_state and cur_state["__interrupt__"]:
                    answer = _prompt_interrupt_answer(cur_state)
                    cur_state = await graph.ainvoke(Command(resume=answer), config=config)
                return cur_state
            finally:
                if args.mode == "live":
                    await close_llm_async_clients(llm)

        state = run_coro_sync(_execute_cli_session)
    else:
        state = graph.invoke(initial_payload, config=config)
        while "__interrupt__" in state and state["__interrupt__"]:
            answer = _prompt_interrupt_answer(state)
            state = graph.invoke(Command(resume=answer), config=config)

    brief = state.get("final_brief")
    result = state.get("retrieval_result")

    if brief is not None:
        json_text = redact_secrets(render_market_brief_json(brief), settings)
        md_text = redact_secrets(
            state.get("brief_markdown") or render_market_brief_markdown(brief),
            settings,
        )
        prefix = "fixture-" if args.mode == "fixture" else ""
        stem = f"{prefix}{_slugify(brief.recommendations.suggested_job_title)}-{thread_id}"
        written = _write_exports(
            json_text=json_text,
            md_text=md_text,
            stem=stem,
            output_dir=args.output_dir,
            output_file=args.output_file,
        )
        if args.as_json:
            print(json_text)
        else:
            print(f"\nThread ID:     {thread_id}")
            if result is not None:
                print(f"Status:        {result.status}")
                print(f"Stop reason:   {result.stop_reason}")
            print(f"Parsed role:   {brief.recommendations.suggested_job_title}")
            print(f"Location:      {state['parsed_request'].location if state.get('parsed_request') else None}")
            print(md_text)
            if written:
                print("Exported files:")
                for p in written:
                    print(f"  - {p}")
        return 0

    if result is None:
        print("Error: Graph terminated without retrieval_result or final_brief.")
        return 1

    if args.as_json:
        print(redact_secrets(json.dumps(result.model_dump(), indent=2), settings))
    else:
        print(f"\nThread ID:     {thread_id}")
        print(f"Status:        {result.status}")
        print(f"Stop reason:   {redact_secrets(result.stop_reason or '', settings)}")
        if result.errors:
            print("Errors:")
            for err in result.errors:
                print(f"  - {redact_secrets(str(err), settings)}")
    return 1 if result.status in {"provider_error", "incomplete_request"} else 0


if __name__ == "__main__":
    sys.exit(main())
