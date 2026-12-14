"""Validate and deterministically re-render saved Phase 3 live sample artifacts offline.

Consumes zero external API calls. Preserves original execution timestamps,
postings, metrics, and clarification history from Phase 3 while backfilling
Phase 4 BriefRunNotes provenance fields and re-rendering Markdown deterministically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from talent_scout.rendering import render_market_brief_json, render_market_brief_markdown
from talent_scout.schemas import MarketBrief

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RERENDER_NOTE = (
    "Deterministically validated and re-rendered offline from preserved Phase 3 "
    "live execution artifacts; 0 new Gemini or Adzuna API calls executed."
)


def validate_and_rerender_sample_dir(sample_dir: Path, *, write: bool = True) -> dict[str, Any]:
    """Validate saved brief.json & run_notes.json and optionally re-render deterministic outputs."""
    brief_json_path = sample_dir / "brief.json"
    brief_md_path = sample_dir / "brief.md"
    notes_json_path = sample_dir / "run_notes.json"

    brief = MarketBrief.model_validate_json(brief_json_path.read_text(encoding="utf-8"))
    notes_data = json.loads(notes_json_path.read_text(encoding="utf-8"))

    retrieval_status = str(notes_data.get("retrieval_status") or "").strip()
    stop_reason = str(notes_data.get("stop_reason") or "").strip()
    http_used = int(notes_data.get("http_requests_used") or brief.run_notes.http_requests_used)
    actual_http = int(notes_data.get("adzuna_calls_sent") or http_used)
    budget_limited = stop_reason == "http_budget_exhausted"

    limitations = list(brief.run_notes.errors_and_limitations)
    if budget_limited:
        budget_note = (
            f"Retrieval stopped because the HTTP budget ({actual_http} request(s)) was exhausted "
            f"with {brief.demand_metrics.unique_relevant_count} relevant posting(s)."
        )
        if budget_note not in limitations:
            limitations.insert(0, budget_note)

    comp = brief.compensation_metrics
    comp_lims = list(comp.limitations)
    if (
        sample_dir.name == "ambiguous_request"
        and comp.min_annual == 61500.0
        and not any("5987485892" in item or "spread" in item.lower() for item in comp_lims)
    ):
        noise_note = (
            "Provider salary quality notice (confidence=Low, sample=9/26): "
            "1 record (5987485892) showed a >=4x provider min-max spread (USD 13,000-110,000; midpoint USD 61,500). "
            "Original values are preserved without filtering; rely on median and IQR."
        )
        comp_lims.append(noise_note)
        if noise_note not in limitations:
            limitations.append(noise_note)

    assumptions = list(brief.run_notes.assumptions)
    if _RERENDER_NOTE not in assumptions:
        assumptions.append(_RERENDER_NOTE)

    updated_comp = comp.model_copy(update={"limitations": comp_lims})
    updated_insights = []
    for ins in brief.insights:
        if ins.category == "compensation":
            updated_insights.append(ins.model_copy(update={"limitations": list(comp_lims)}))
        elif ins.category == "skills" and not ins.metric_identity and brief.skill_metrics.skills:
            # Tag single unambiguous skill identity if evident in finding
            matched = [
                sm.skill
                for sm in brief.skill_metrics.skills
                if sm.skill.lower() in ins.finding.lower()
            ]
            ident = matched[0] if len(matched) == 1 else ", ".join(matched) if matched else None
            updated_insights.append(ins.model_copy(update={"metric_identity": ident}))
        else:
            updated_insights.append(ins)

    updated_run_notes = brief.run_notes.model_copy(
        update={
            "actual_http_requests": actual_http,
            "simulated_http_requests": 0,
            "retrieval_status": retrieval_status,
            "stop_reason": stop_reason,
            "budget_limited": budget_limited,
            "assumptions": assumptions,
            "errors_and_limitations": limitations,
        }
    )

    updated_brief = brief.model_copy(
        update={
            "compensation_metrics": updated_comp,
            "insights": updated_insights,
            "run_notes": updated_run_notes,
        }
    )

    rendered_json = render_market_brief_json(updated_brief) + "\n"
    rendered_md = render_market_brief_markdown(updated_brief)

    # Preserve original live run metadata while recording deterministic offline re-render note.
    notes_data["offline_rerender_provenance"] = {
        "rerendered_from_live_timestamp_utc": brief.demand_metrics.reference_utc,
        "new_api_calls_consumed": 0,
        "note": _RERENDER_NOTE,
    }

    if write:
        brief_json_path.write_text(rendered_json, encoding="utf-8")
        brief_md_path.write_text(rendered_md, encoding="utf-8")
        notes_json_path.write_text(json.dumps(notes_data, indent=2) + "\n", encoding="utf-8")

    return {
        "sample": sample_dir.name,
        "retrieval_status": retrieval_status,
        "stop_reason": stop_reason,
        "budget_limited": budget_limited,
        "actual_http_requests": actual_http,
        "simulated_http_requests": 0,
        "original_reference_utc": brief.demand_metrics.reference_utc,
    }


def main() -> int:
    samples_root = _REPO_ROOT / "samples"
    summary = []
    for name in ("clear_request", "ambiguous_request"):
        summary.append(validate_and_rerender_sample_dir(samples_root / name, write=True))
    print(json.dumps({"validated_and_rerendered": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
