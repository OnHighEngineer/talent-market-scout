"""Deterministic JSON and Markdown renderers reading from a single validated MarketBrief."""

from __future__ import annotations

from talent_scout.schemas import MarketBrief


def render_market_brief_json(brief: MarketBrief) -> str:
    """Serialize validated MarketBrief directly to indented JSON."""
    return brief.model_dump_json(indent=2)


def _escape_cell(value: str) -> str:
    return (value or "").replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _format_money(value: float | None, currency: str | None) -> str:
    if value is None:
        return "N/A"
    cur = currency or ""
    prefix = f"{cur} " if cur else ""
    return f"{prefix}{value:,.0f}"


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render readable Markdown deterministically from a validated MarketBrief."""
    d = brief.demand_metrics
    c = brief.compensation_metrics
    s = brief.skill_metrics
    rn = brief.run_notes

    lines: list[str] = []
    if rn.is_synthetic_fixture:
        lines.extend(
            [
                "> **SYNTHETIC FIXTURE DEMONSTRATION**: Generated from offline fixture data, not live Adzuna postings.",
                "",
            ]
        )

    has_phase4c_meta = (brief.seniority_metrics is not None) or (rn.report_generation_mode != "unknown")
    lines.append("# Talent Market Brief")
    if has_phase4c_meta:
        lines.extend(["", f"**Scope:** {rn.requested_scope}"])
    lines.extend(
        [
            "",
            "## Summary",
            brief.summary,
            "",
            "## Hiring Outlook",
            f"- **Outlook:** {brief.hiring_outlook}"
            + (" *(Provisional)*" if brief.outlook_is_provisional else ""),
            f"- **Reason:** {brief.outlook_reason}",
            "- **Scope note:** Job postings measure employer demand in retrieved listings, not candidate supply or actual time-to-hire.",
            "",
            "## Insights",
        ]
    )

    if brief.insights:
        for ins in brief.insights:
            denom = f"/{ins.denominator}" if ins.denominator is not None else ""
            if len(ins.supporting_posting_ids) > 10:
                sample = ", ".join(ins.supporting_posting_ids[:10])
                id_label = f"showing 10 of {len(ins.supporting_posting_ids)} IDs: {sample}"
            elif ins.supporting_posting_ids:
                id_label = f"IDs: {', '.join(ins.supporting_posting_ids)}"
            else:
                id_label = "IDs: none"
            lines.append(
                f"- **[{ins.confidence}] ({ins.category})** {ins.finding} "
                f"(verified evidence: {ins.evidence_count}{denom}; {id_label})"
            )
            for lim in ins.limitations:
                lines.append(f"  - Limitation: {lim}")
    else:
        lines.append("- No grounded insights could be produced from the retrieved postings.")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            "- **Top Skills to Lead With:** "
            + (", ".join(brief.recommendations.top_skills) if brief.recommendations.top_skills else "Insufficient evidence"),
            "",
            "## Demand Metrics",
            f"- **Raw Retrieved Postings:** {d.raw_retrieved_count}",
            f"- **Unique Relevant Postings:** {d.unique_relevant_count}",
            f"- **Successfully Analyzed Postings:** {d.successfully_analyzed_count} ({d.analysis_coverage_rate * 100:.1f}%)",
            f"- **Distinct Known Employers:** {d.distinct_known_employers} (unknown/confidential: {d.unknown_employer_count})",
            f"- **Posting Recency (UTC ref {d.reference_utc}):** <=7d: {d.recency_last_7_days}, 8-30d: {d.recency_8_to_30_days}, >30d: {d.recency_over_30_days}, missing/invalid dates: {d.missing_or_invalid_date_count}",
            f"- **Valid Date Range:** {d.oldest_posting_date or 'N/A'} to {d.newest_posting_date or 'N/A'}",
        ]
    )

    if d.provider_reported_counts_by_query:
        lines.append("- **Provider-Reported Query Match Counts (not summed across queries):**")
        for q in d.provider_reported_counts_by_query:
            lines.append(
                f"  - `{q['what']}` in `{q['where']}` ({q['country_code']}, {q['max_days_old']}d): {q['provider_reported_count']}"
            )

    if d.top_employers:
        lines.extend(["", "### Top Hiring Employers", "| Employer | Postings | Posting IDs |", "|---|---|---|"])
        for emp in d.top_employers:
            lines.append(
                f"| {_escape_cell(emp.employer)} | {emp.posting_count} | {_escape_cell(', '.join(emp.posting_ids[:5]))} |"
            )

    lines.extend(["", "## Compensation Statistics"])
    if has_phase4c_meta:
        lines.append(f"- **Scope:** {c.scope_label}")
    lines.extend(
        [
            f"- **Confidence:** {c.confidence}",
            f"- **Target Currency & Period:** {c.target_currency or 'Unspecified'} ({c.target_period})",
            f"- **Salary Disclosure Count / Rate:** {c.disclosed_count}/{c.total_relevant_postings} ({c.disclosure_rate * 100:.1f}%)",
            f"- **Usable Disclosed Sample / Coverage:** {c.usable_disclosed_count}/{c.total_relevant_postings} ({c.usable_coverage_rate * 100:.1f}%)",
            f"- **Excluded Records:** predicted={c.predicted_count}, unknown_provenance={c.unknown_provenance_count}, missing={c.missing_salary_count}, invalid={c.invalid_salary_count}, incompatible_currency_or_period={c.incompatible_currency_or_period_count}",
            f"- **Median Annual Pay:** {_format_money(c.median_annual, c.target_currency)}",
            f"- **Middle 50% Range (P25 - P75):** {_format_money(c.p25_annual, c.target_currency)} to {_format_money(c.p75_annual, c.target_currency)}",
            f"- **Observed Min - Max:** {_format_money(c.min_annual, c.target_currency)} to {_format_money(c.max_annual, c.target_currency)}",
            f"- **Methodology:** {c.range_aggregation_method}; percentiles={c.percentile_method}; hourly assumption={c.hourly_annualization_hours} hrs/yr",
        ]
    )
    if has_phase4c_meta and c.population_note:
        lines.append(f"- **Population Scope:** {c.population_note}")
    for lim in c.limitations:
        lines.append(f"- **Compensation Data Note:** {lim}")
    if brief.seniority_metrics is not None and brief.seniority_metrics.has_evidence:
        sm = brief.seniority_metrics
        lines.extend(
            [
                "",
                f"## Seniority Distribution (Denominator: {sm.denominator_count} Analyzed Postings)",
                f"- **Requested Scope:** {sm.requested_scope_label}",
                (
                    f"- **Match Reconciliation:** confirmed={sm.confirmed_match_count}, other_explicit={sm.other_explicit_level_count}, unstated/unknown={sm.unknown_experience_count}, conflicting={sm.conflicting_count}"
                    if sm.is_targeted_scope
                    else f"- **Level Coverage:** explicit_levels={max(0, sm.denominator_count - sm.unknown_experience_count)}, unstated/unknown={sm.unknown_experience_count}"
                ),
            ]
        )
        if sm.distribution:
            lines.extend(["", "| Seniority Level | Postings | % of Analyzed |", "|---|---|---|"])
            for b in sm.distribution:
                lines.append(f"| {_escape_cell(b.label)} | {b.posting_count} | {b.percentage_of_analyzed:.1f}% |")
        for note in sm.notes:
            lines.append(f"- **Seniority Note:** {note}")
    lines.extend(
        [
            "",
            f"## Top Skills (Denominator: {s.denominator_analyzed_count} Analyzed Postings)",
            f"- **Confidence:** {s.confidence}",
            f"- **Unanalyzed / Missing Postings:** {s.failed_or_missing_postings}",
        ]
    )
    if has_phase4c_meta and s.scope_note:
        lines.append(f"- **Skill Population Scope:** {s.scope_note}")

    if s.skills:
        lines.extend(["", "| Skill | Postings | % of Analyzed | Sample Posting IDs |", "|---|---|---|---|"])
        for sk in s.skills[:15]:
            lines.append(
                f"| {_escape_cell(sk.skill)} | {sk.posting_count} | {sk.percentage_of_analyzed:.1f}% | {_escape_cell(', '.join(sk.supporting_posting_ids[:5]))} |"
            )
    else:
        lines.append("- No verified skills extracted from analyzed postings.")

    lines.extend(
        [
            "",
            "## Evidence References",
        ]
    )
    if brief.source_urls:
        for ref in brief.source_urls[:20]:
            if rn.is_synthetic_fixture:
                lines.append(
                    f"- `[{ref.get('posting_id', '')}]` {ref.get('title', '')} (synthetic fixture record; no live URL)"
                )
            else:
                url = ref.get("redirect_url") or "N/A"
                lines.append(f"- `[{ref.get('posting_id', '')}]` {ref.get('title', '')} - {url}")
    else:
        lines.append("- No posting references available.")

    actual_req = (
        0 if rn.is_synthetic_fixture else (rn.actual_http_requests or rn.http_requests_used)
    )
    sim_req = (
        (rn.simulated_http_requests or rn.http_requests_used)
        if rn.is_synthetic_fixture
        else rn.simulated_http_requests
    )
    http_label = f"actual={actual_req}, simulated={sim_req} (total={rn.http_requests_used})"
    if rn.is_synthetic_fixture:
        http_label += " [simulated offline fixture transport; 0 live Adzuna requests]"

    run_lines = [
        "",
        "## Run Notes & Limitations",
        f"- **Original Request:** {rn.original_request}",
    ]
    if has_phase4c_meta:
        run_lines.extend(
            [
                f"- **Requested Scope:** {rn.requested_scope}",
                f"- **Report Generation Mode:** {rn.report_generation_mode}"
                + (f" ({rn.report_fallback_reason})" if rn.report_fallback_reason else ""),
            ]
        )
    if rn.retrieval_status:
        run_lines.append(f"- **Retrieval Status:** {rn.retrieval_status}")
    if rn.stop_reason:
        stop_suffix = " (limited by HTTP budget)" if rn.budget_limited else ""
        run_lines.append(f"- **Stop Reason:** {rn.stop_reason}{stop_suffix}")
    run_lines.extend(
        [
            f"- **HTTP Requests Used:** {http_label}",
            f"- **Counts:** raw={rn.raw_retrieved_count}, unique_relevant={rn.unique_relevant_count}, analyzed={rn.successfully_analyzed_count}",
            f"- **Salary Coverage:** {rn.salary_coverage_summary}",
        ]
    )
    lines.extend(run_lines)
    has_phase4d_meta = bool(
        rn.fallback_triggered
        or rn.jsearch_credits_reserved > 0
        or ("jsearch" in rn.providers_used)
        or rn.cross_provider_duplicate_count > 0
    )
    if has_phase4d_meta:
        prov_str = ", ".join(rn.providers_used) if rn.providers_used else "none"
        lines.append(f"- **Providers Used:** {prov_str}")
        lines.append(
            f"- **Fallback Trigger:** {rn.fallback_trigger_reason}"
            if rn.fallback_triggered
            else "- **Fallback Trigger:** not triggered"
        )
        if rn.http_requests_by_provider:
            lines.append(
                "- **HTTP Requests by Provider:** "
                + ", ".join(f"{k}={v}" for k, v in sorted(rn.http_requests_by_provider.items()))
            )
        if rn.jsearch_credits_reserved > 0 or "jsearch" in rn.providers_used:
            billed_lbl = "unverified (timeout/504)" if rn.jsearch_credits_unverified else str(rn.jsearch_credits_billed or 0)
            lines.append(
                f"- **JSearch Credits:** reserved={rn.jsearch_credits_reserved}, billed={billed_lbl}"
            )
        if rn.relevant_counts_by_provider:
            lines.append(
                "- **Relevant Postings by Provider:** "
                + ", ".join(f"{k}={v}" for k, v in sorted(rn.relevant_counts_by_provider.items()))
            )
        lines.append(f"- **Cross-Provider Duplicates Removed:** {rn.cross_provider_duplicate_count}")
    if rn.batch_count > 0 or bool(rn.batch_execution_mode):
        mode_lbl = rn.batch_execution_mode or "sequential"
        concurrency_lbl = (
            f", max_observed_concurrency={rn.max_observed_concurrency}"
            if rn.max_observed_concurrency > 0
            else ""
        )
        in_tok_lbl = (
            str(rn.actual_batch_input_tokens)
            if rn.actual_batch_input_tokens is not None
            else "N/A"
        )
        out_tok_lbl = (
            str(rn.actual_batch_output_tokens)
            if rn.actual_batch_output_tokens is not None
            else "N/A"
        )
        lines.append(
            f"- **Batch Execution:** mode={mode_lbl}, batches={rn.batch_count}{concurrency_lbl}, "
            f"llm_calls={rn.batch_llm_calls}, retries={rn.batch_retries}, "
            f"est_input_tokens={rn.estimated_batch_input_tokens}, "
            f"actual_input_tokens={in_tok_lbl}, "
            f"actual_output_tokens={out_tok_lbl}, "
            f"context_limit_failures={rn.batch_context_limit_failures}, "
            f"rate_limit_failures={rn.batch_rate_limit_failures}"
        )
    if rn.remembered_preferences_applied or rn.preference_precedence_notes:
        lines.append("- **Preference Memory:**")
        for item in rn.preference_precedence_notes:
            lines.append(f"  - {item}")
        if rn.remembered_preferences_applied and not any("Applied saved preferences" in n for n in rn.preference_precedence_notes):
            lines.append(f"  - Applied saved preferences: {', '.join(rn.remembered_preferences_applied)}")
    if rn.clarification_history:
        lines.append("- **Clarifications:**")
        for turn in rn.clarification_history:
            lines.append(
                f"  - Round {turn.get('round', '?')}: Q: {turn.get('questions', '')} | A: {turn.get('answer', '')}"
            )
    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for item in rn.assumptions:
            lines.append(f"  - {item}")
    if rn.errors_and_limitations:
        lines.append("- **Errors & Limitations:**")
        for item in rn.errors_and_limitations:
            lines.append(f"  - {item}")
    lines.extend(
        [
            "",
            "## Provider Attribution",
            f"- {rn.provider_attribution}",
        ]
    )
    return "\n".join(lines) + "\n"
