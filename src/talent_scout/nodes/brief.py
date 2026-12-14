"""Brief writer node (write_brief) with evidence and numeric verification."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.analytics import (
    _is_targeted_seniority_request,
    format_requested_scope,
    normalize_skill_name,
)
from talent_scout.config import Settings, redact_secrets
from talent_scout.rendering import render_market_brief_markdown
from talent_scout.schemas import (
    SENIORITY_DISPLAY_LABELS,
    BriefDraft,
    BriefRecommendations,
    BriefRunNotes,
    ComputedMetrics,
    FilterStats,
    HiringOutlook,
    MarketBrief,
    MarketInsight,
)
from talent_scout.state import ScoutState

_WRITER_SYSTEM_PROMPT = (
    "You write a concise, evidence-backed Talent Market Brief for a Joveo Customer Success Manager "
    "to share with a client.\n"
    "Rules:\n"
    "- Use ONLY the verified numbers and posting IDs supplied in ComputedMetrics.\n"
    "- NEVER invent statistics, percentages, salaries, or posting IDs.\n"
    "- Write a 2-3 sentence summary explicitly stating the seniority scope (mixed-level vs targeted).\n"
    "- Every MarketInsight must cite real supporting_posting_ids from the provided lists and matching evidence_count.\n"
    "- DENOMINATOR RULES (strictly validated):\n"
    "  * For category='demand': denominator MUST be demand.unique_relevant_count (or null).\n"
    "  * For category='compensation': evidence_count is compensation.usable_disclosed_count, and denominator MUST ALWAYS equal compensation.total_relevant_postings (the disclosure-rate denominator, NEVER usable_disclosed_count).\n"
    "  * For category='skills': denominator MUST be skills.denominator_analyzed_count.\n"
    "  * For category='seniority': denominator MUST be seniority.denominator_count.\n"
    "- Explicitly distinguish usable_disclosed_count (pay sample size) from total_relevant_postings (disclosure denominator).\n"
    "- If compensation is mixed-level, explicitly label salary observations as mixed-level rather than single-seniority pay.\n"
    "- Set hiring_outlook to exactly one of: 'Favourable', 'Competitive', 'Hard to fill'.\n"
    "- Do NOT claim candidate supply or time-to-hire; postings reflect employer demand only."
)

_NUM_RE = re.compile(r"(?<![a-zA-Z0-9_])\$?(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?(?![a-zA-Z0-9_])")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z?)?\b")
_BENIGN_PROSE_NUMS = frozenset({0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 20.0, 25.0, 30.0, 50.0, 60.0, 90.0, 100.0, 2080.0, 2025.0, 2026.0})


_NON_SKILL_UNIT_RE = re.compile(
    r"^\s*(?:employers|companies|organizations|firms|days|weeks|months|years|batches|queries|rounds|skills|roles|jobs)\b",
    re.IGNORECASE,
)


def _parse_num_match(raw_num: str, suffix: str | None) -> float | None:
    try:
        val = float(raw_num.replace(",", ""))
    except ValueError:
        return None
    if suffix and suffix.lower() == "k":
        val *= 1000.0
    elif suffix and suffix.lower() == "m":
        val *= 1_000_000.0
    return val


def _extract_numeric_claims(text: str, known_ids: set[str] | None = None) -> list[float]:
    cleaned = _ISO_DATE_RE.sub(" ", text or "")
    for pid in known_ids or set():
        if pid:
            cleaned = cleaned.replace(pid, " ")
    # Remove explicit "500-char" / "500 char" snippet notes from claim check
    cleaned = re.sub(r"\b500[\s-]+char(?:acter)?s?\b", " ", cleaned, flags=re.IGNORECASE)
    values: list[float] = []
    for raw_num, suffix in _NUM_RE.findall(cleaned):
        val = _parse_num_match(raw_num, suffix)
        if val is not None:
            values.append(val)
    return values


def _category_allowed_numbers(
    category: str, computed: ComputedMetrics, state: ScoutState
) -> set[float]:
    """Return verified numbers belonging specifically to one insight category."""
    d = computed.demand
    c = computed.compensation
    s = computed.skills
    pool: set[float] = set(_BENIGN_PROSE_NUMS)

    if category == "demand":
        for num in (
            d.raw_retrieved_count,
            d.unique_relevant_count,
            d.successfully_analyzed_count,
            round(d.analysis_coverage_rate * 100, 1),
            round(d.analysis_coverage_rate * 100, 0),
            d.distinct_known_employers,
            d.unknown_employer_count,
            d.recency_last_7_days,
            d.recency_8_to_30_days,
            d.recency_over_30_days,
            d.valid_date_count,
            d.missing_or_invalid_date_count,
            int(state.get("http_requests_used") or 0),
            len(state.get("search_attempts") or []),
        ):
            pool.add(float(num))
        for emp in d.top_employers:
            pool.add(float(emp.posting_count))
        for q in d.provider_reported_counts_by_query:
            if q.get("provider_reported_count") is not None:
                pool.add(float(q["provider_reported_count"]))
            if q.get("max_days_old") is not None:
                pool.add(float(q["max_days_old"]))
        return pool

    if category == "compensation":
        for num in (
            c.total_relevant_postings,
            c.disclosed_count,
            c.predicted_count,
            c.unknown_provenance_count,
            c.missing_salary_count,
            c.invalid_salary_count,
            c.incompatible_currency_or_period_count,
            c.usable_disclosed_count,
            round(c.disclosure_rate * 100, 1),
            round(c.disclosure_rate * 100, 0),
            round(c.usable_coverage_rate * 100, 1),
            round(c.usable_coverage_rate * 100, 0),
        ):
            pool.add(float(num))
        for sal in (c.median_annual, c.p25_annual, c.p75_annual, c.min_annual, c.max_annual):
            if sal is not None:
                pool.add(float(sal))
                pool.add(round(float(sal), 0))
        return pool

    if category == "skills":
        for num in (
            s.denominator_analyzed_count,
            s.total_relevant_postings,
            s.failed_or_missing_postings,
            s.rejected_unverified_mentions,
        ):
            pool.add(float(num))
        for sk in s.skills:
            pool.add(float(sk.posting_count))
            pool.add(float(sk.percentage_of_analyzed))
            pool.add(round(float(sk.percentage_of_analyzed), 0))
        return pool

    if category == "seniority":
        sen = computed.seniority
        if sen is not None:
            for num in (
                sen.denominator_count,
                sen.confirmed_match_count,
                sen.unknown_experience_count,
                sen.other_explicit_level_count,
                sen.conflicting_count,
                sen.experience_range_posting_count,
            ):
                pool.add(float(num))
            for val in (sen.target_min_years, sen.target_max_years, sen.observed_min_experience_years, sen.observed_max_experience_years):
                if val is not None:
                    pool.add(float(val))
            for b in sen.distribution:
                pool.add(float(b.posting_count))
                pool.add(float(b.percentage_of_analyzed))
                pool.add(round(float(b.percentage_of_analyzed), 0))
        return pool

    # coverage / summary union
    return (
        _category_allowed_numbers("demand", computed, state)
        | _category_allowed_numbers("compensation", computed, state)
        | _category_allowed_numbers("skills", computed, state)
        | _category_allowed_numbers("seniority", computed, state)
    )


def _number_is_supported(val: float, allowed: set[float]) -> bool:
    for ref in allowed:
        tol = max(0.5, abs(ref) * 0.01)
        if abs(val - ref) <= tol:
            return True
    return False


def _check_skill_metric_bindings(
    text: str,
    computed: ComputedMetrics,
    known_ids: set[str],
    *,
    cited_ids: list[str] | None = None,
    evidence_count: int | None = None,
) -> list[str]:
    """Ensure skill names in prose bind only to that specific skill's verified count/percentage."""
    errs: list[str] = []
    if not computed.skills.skills:
        return errs

    denom = computed.skills.denominator_analyzed_count
    cleaned = _ISO_DATE_RE.sub(" ", text or "")
    for pid in known_ids:
        if pid:
            cleaned = cleaned.replace(pid, " ")
    cleaned = re.sub(r"\b500[\s-]+char(?:acter)?s?\b", " ", cleaned, flags=re.IGNORECASE)

    # Build ordered regex of verified skill names so each skill's clause stays isolated.
    skill_map = {sk.skill.lower(): sk for sk in computed.skills.skills}
    ordered_names = sorted((sk.skill for sk in computed.skills.skills), key=len, reverse=True)
    skill_pat = re.compile(
        r"(?<![a-zA-Z0-9])(" + "|".join(re.escape(n) for n in ordered_names) + r")(?![a-zA-Z0-9])",
        re.IGNORECASE,
    )

    all_matches: list[re.Match[str]] = []
    clauses = re.split(r"(?<!\d)\.(?!\d)|[;\n]", cleaned)
    for clause in clauses:
        matches = list(skill_pat.finditer(clause))
        all_matches.extend(matches)
        for i, m in enumerate(matches):
            sk = skill_map[m.group(1).lower()]
            prev_end = matches[i - 1].end() if i > 0 else 0
            next_start = matches[i + 1].start() if i + 1 < len(matches) else len(clause)

            pre_span = clause[prev_end : m.start()]
            if i > 0:
                conj = re.search(r"\b(?:and|or|vs|while|whereas)\b|,", pre_span, flags=re.IGNORECASE)
                if conj:
                    pre_span = pre_span[conj.end() :]
                elif len(pre_span) > 20:
                    pre_span = pre_span[-20:]
            else:
                pre_span = pre_span[-40:]

            post_span = clause[m.end() : next_start][:80]
            if i + 1 < len(matches):
                conj_next = re.search(
                    r"\b(?:and|or|vs|while|whereas)\b|,", post_span, flags=re.IGNORECASE
                )
                if conj_next:
                    post_span = post_span[: conj_next.start()]

            windows = (pre_span, post_span)
            allowed_for_skill = {float(sk.posting_count), float(sk.percentage_of_analyzed)}
            for segment in windows:
                for num_m in _NUM_RE.finditer(segment):
                    prefix = segment[max(0, num_m.start() - 10) : num_m.start()].lower()
                    suffix_ctx = segment[num_m.end() : min(len(segment), num_m.end() + 24)]
                    val = _parse_num_match(num_m.group(1), num_m.group(2))
                    if val is None:
                        continue
                    if re.search(r"(?:\btop)\s+$", prefix):
                        continue
                    if _NON_SKILL_UNIT_RE.match(suffix_ctx):
                        continue
                    if re.search(r"(?:\b(?:out\s+of|of)|/)\s*$", prefix):
                        if not _number_is_supported(val, {float(denom)}):
                            errs.append(
                                f"Skill '{sk.skill}' cited denominator {val} instead of {denom}."
                            )
                    elif not _number_is_supported(val, allowed_for_skill):
                        errs.append(
                            f"Skill '{sk.skill}' bound to {val}, expected count={sk.posting_count} or {sk.percentage_of_analyzed}%."
                        )

    if len(all_matches) == 1 and cited_ids is not None and evidence_count is not None:
        sk = skill_map[all_matches[0].group(1).lower()]
        if evidence_count != sk.posting_count:
            errs.append(
                f"Skill insight for '{sk.skill}' declared evidence_count={evidence_count}, expected {sk.posting_count}."
            )
        bad_for_skill = [pid for pid in cited_ids if pid not in set(sk.supporting_posting_ids)]
        if bad_for_skill:
            errs.append(
                f"Skill insight for '{sk.skill}' cited posting IDs without that skill: {bad_for_skill[:5]}"
            )
    return errs


def _check_seniority_metric_bindings(
    text: str,
    computed: ComputedMetrics,
    known_ids: set[str],
    *,
    cited_ids: list[str] | None = None,
    evidence_count: int | None = None,
) -> list[str]:
    """Ensure seniority category claims bind only to that category's verified count/pct and IDs."""
    errs: list[str] = []
    sen = computed.seniority
    if sen is None or not sen.distribution:
        return errs

    denom = sen.denominator_count
    cleaned = _ISO_DATE_RE.sub(" ", text or "")
    for pid in known_ids:
        if pid:
            cleaned = cleaned.replace(pid, " ")

    alias_to_category: dict[str, str] = {}
    bucket_by_cat = {b.category: b for b in sen.distribution}
    for cat, lbl in SENIORITY_DISPLAY_LABELS.items():
        alias_to_category[lbl.lower()] = cat
        alias_to_category[cat.lower()] = cat
    alias_to_category["unstated"] = "unknown"
    alias_to_category["lead"] = "lead_management"
    alias_to_category["management"] = "lead_management"
    alias_to_category["entry level"] = "entry"
    alias_to_category["mid level"] = "mid"

    ordered = sorted(alias_to_category.keys(), key=len, reverse=True)
    pat = re.compile(
        r"(?<![a-zA-Z0-9])(" + "|".join(re.escape(a) for a in ordered) + r")(?![a-zA-Z0-9])",
        re.IGNORECASE,
    )
    matched_cats: list[str] = []
    for clause in re.split(r"(?<!\d)\.(?!\d)|[;\n]", cleaned):
        for m in pat.finditer(clause):
            cat = alias_to_category[m.group(1).lower()]
            if cat not in matched_cats:
                matched_cats.append(cat)

    if len(matched_cats) == 1:
        cat = matched_cats[0]
        b = bucket_by_cat.get(cat)
        cnt = b.posting_count if b is not None else 0
        pct = b.percentage_of_analyzed if b is not None else 0.0
        b_label = b.label if b is not None else SENIORITY_DISPLAY_LABELS.get(cat, cat)
        b_ids = set(b.supporting_posting_ids) if b is not None else set()

        allowed: set[float] = {
            float(cnt),
            float(pct),
            round(float(pct), 0),
            float(denom),
            float(sen.other_explicit_level_count),
        }
        for yr in (
            sen.target_min_years,
            sen.target_max_years,
            sen.observed_min_experience_years,
            sen.observed_max_experience_years,
        ):
            if yr is not None:
                allowed.add(float(yr))
        for num in _extract_numeric_claims(cleaned, known_ids):
            if num not in _BENIGN_PROSE_NUMS and not _number_is_supported(num, allowed):
                errs.append(
                    f"Seniority claim for '{b_label}' cited {num}, expected count={cnt}, {pct}%, or denom={denom}."
                )
        if cited_ids is not None and evidence_count is not None:
            if evidence_count != cnt:
                errs.append(
                    f"Seniority insight for '{b_label}' declared evidence_count={evidence_count}, expected {cnt}."
                )
            bad_bucket_ids = [pid for pid in cited_ids if pid not in b_ids]
            if bad_bucket_ids:
                errs.append(
                    f"Seniority insight for '{b_label}' cited posting IDs outside that level: {bad_bucket_ids[:5]}"
                )
    return errs


def _validate_draft(
    draft: BriefDraft,
    computed: ComputedMetrics,
    state: ScoutState,
    all_valid_ids: set[str],
    comp_ids: set[str],
    skill_ids: set[str],
) -> list[str]:
    errors: list[str] = []
    global_allowed = _category_allowed_numbers("coverage", computed, state)

    summary_texts = [("summary", draft.summary), ("outlook_reason", draft.outlook_reason)]
    if computed.compensation.salary_recommendation_available:
        summary_texts.append(("salary_band_note", draft.salary_band_note))
    else:
        for val in _extract_numeric_claims(draft.salary_band_note, all_valid_ids):
            if val >= 1000:
                errors.append(
                    f"Draft proposed salary number {val} despite unavailable compensation (<5 observations)."
                )

    for label, text in summary_texts:
        for num in _extract_numeric_claims(text, all_valid_ids):
            if not _number_is_supported(num, global_allowed):
                errors.append(f"Unsupported numeric claim {num} in {label}: {text!r}")
        errors.extend(_check_skill_metric_bindings(text, computed, all_valid_ids))

    for idx, ins in enumerate(draft.insights):
        cat_allowed = _category_allowed_numbers(ins.category, computed, state)
        for text_label, text in (
            (f"insight[{idx}]", ins.finding),
            *((f"insight[{idx}].limitation", lim) for lim in ins.limitations),
        ):
            for num in _extract_numeric_claims(text, all_valid_ids):
                if not _number_is_supported(num, cat_allowed):
                    errors.append(
                        f"Unsupported {ins.category} numeric claim {num} in {text_label}: {text!r}"
                    )
            errors.extend(
                _check_skill_metric_bindings(
                    text,
                    computed,
                    all_valid_ids,
                    cited_ids=None,
                    evidence_count=None,
                )
            )

        unique_ids = list(dict.fromkeys(ins.supporting_posting_ids))
        bad_ids = [pid for pid in unique_ids if pid not in all_valid_ids]
        if bad_ids:
            errors.append(f"insight[{idx}] referenced unknown posting IDs: {bad_ids}")
        if ins.category == "compensation":
            non_comp = [pid for pid in unique_ids if pid not in comp_ids]
            if non_comp:
                errors.append(
                    f"insight[{idx}] cited non-disclosed/excluded compensation IDs: {non_comp}"
                )
        if ins.category == "skills":
            non_sk = [pid for pid in unique_ids if pid not in skill_ids]
            if non_sk:
                errors.append(f"insight[{idx}] cited IDs without verified skills: {non_sk}")
            errors.extend(
                _check_skill_metric_bindings(
                    ins.finding,
                    computed,
                    all_valid_ids,
                    cited_ids=unique_ids,
                    evidence_count=ins.evidence_count,
                )
            )

        if ins.category == "seniority":
            errors.extend(
                _check_seniority_metric_bindings(
                    ins.finding,
                    computed,
                    all_valid_ids,
                    cited_ids=unique_ids,
                    evidence_count=ins.evidence_count,
                )
            )

        if ins.evidence_count > 0 and not unique_ids and all_valid_ids:
            errors.append(
                f"insight[{idx}] claimed evidence_count={ins.evidence_count} without citing supporting_posting_ids."
            )

        max_allowed = (
            computed.compensation.usable_disclosed_count
            if ins.category == "compensation"
            else (
                computed.skills.denominator_analyzed_count
                if ins.category == "skills"
                else (
                    computed.seniority.denominator_count
                    if ins.category == "seniority" and computed.seniority is not None
                    else computed.demand.unique_relevant_count
                )
            )
        )
        if ins.evidence_count > max_allowed:
            errors.append(
                f"insight[{idx}] evidence_count ({ins.evidence_count}) exceeds verified pool ({max_allowed})."
            )
        elif unique_ids and len(unique_ids) > ins.evidence_count:
            errors.append(
                f"insight[{idx}] cited {len(unique_ids)} IDs exceeding evidence_count ({ins.evidence_count})."
            )

        if ins.denominator is not None:
            expected_denom = (
                computed.skills.denominator_analyzed_count
                if ins.category == "skills"
                else (
                    computed.compensation.total_relevant_postings
                    if ins.category == "compensation"
                    else (
                        computed.seniority.denominator_count
                        if ins.category == "seniority" and computed.seniority is not None
                        else computed.demand.unique_relevant_count
                    )
                )
            )
            if ins.denominator != expected_denom:
                errors.append(
                    f"insight[{idx}] denominator ({ins.denominator}) != verified {ins.category} denominator ({expected_denom})."
                )

    return errors


def _format_verified_salary_band(computed: ComputedMetrics) -> str:
    c = computed.compensation
    if not c.salary_recommendation_available or c.p25_annual is None or c.p75_annual is None or c.median_annual is None:
        return (
            f"Unavailable (insufficient disclosed salary evidence: "
            f"{c.usable_disclosed_count} usable observation(s), minimum 5 required)"
        )
    cur = f"{c.target_currency} " if c.target_currency else ""
    return (
        f"{cur}{c.p25_annual:,.0f} - {c.p75_annual:,.0f} annual "
        f"(middle 50% P25-P75; median {cur}{c.median_annual:,.0f} across "
        f"{c.usable_disclosed_count} usable disclosed postings)"
    )


def _confidence_for_category(category: str, computed: ComputedMetrics) -> str:
    if category == "compensation":
        return computed.compensation.confidence
    if category == "skills":
        return computed.skills.confidence
    if category == "seniority" and computed.seniority is not None:
        sen = computed.seniority
        relevant_cnt = (
            sen.confirmed_match_count
            if sen.is_targeted_scope
            else max(0, sen.denominator_count - sen.unknown_experience_count)
        )
        return "Medium" if relevant_cnt >= 10 else "Low"
    return computed.demand_confidence


def _build_deterministic_insights(
    computed: ComputedMetrics,
    relevant_ids: list[str],
) -> list[MarketInsight]:
    d = computed.demand
    c = computed.compensation
    s = computed.skills
    insights: list[MarketInsight] = [
        MarketInsight(
            category="demand",
            finding=(
                f"Retrieved {d.unique_relevant_count} unique relevant postings across "
                f"{d.distinct_known_employers} distinct known employers "
                f"({d.recency_last_7_days} within 7 days, {d.recency_8_to_30_days} within 8-30 days)."
            ),
            confidence=computed.demand_confidence,
            evidence_count=d.unique_relevant_count,
            denominator=d.unique_relevant_count,
            supporting_posting_ids=relevant_ids,
        )
    ]

    if c.usable_disclosed_count > 0 and c.median_annual is not None:
        cur = f"{c.target_currency} " if c.target_currency else ""
        comp_finding = (
            f"Employer-disclosed annual pay (excluding {c.predicted_count} predicted and "
            f"{c.unknown_provenance_count} unknown-provenance records) has median "
            f"{cur}{c.median_annual:,.0f} (P25 {cur}{c.p25_annual:,.0f}, P75 {cur}{c.p75_annual:,.0f}) "
            f"across {c.usable_disclosed_count} usable postings."
        )
    else:
        comp_finding = (
            f"No usable employer-disclosed annual salaries available "
            f"({c.predicted_count} predicted, {c.missing_salary_count} missing)."
        )
    insights.append(
        MarketInsight(
            category="compensation",
            finding=comp_finding,
            confidence=c.confidence,
            evidence_count=c.usable_disclosed_count,
            denominator=c.total_relevant_postings,
            supporting_posting_ids=list(c.supporting_posting_ids),
            limitations=list(c.limitations),
        )
    )

    if s.skills:
        top = s.skills[0]
        insights.append(
            MarketInsight(
                category="skills",
                finding=(
                    f"Most frequent verified skill is {top.skill}, appearing in {top.posting_count} "
                    f"of {s.denominator_analyzed_count} analyzed postings ({top.percentage_of_analyzed:.1f}%)."
                ),
                confidence=s.confidence,
                evidence_count=top.posting_count,
                denominator=s.denominator_analyzed_count,
                supporting_posting_ids=list(top.supporting_posting_ids),
                metric_identity=top.skill,
            )
        )

    if computed.seniority and computed.seniority.has_evidence and computed.seniority.distribution:
        sen = computed.seniority
        top_b = sen.distribution[0]
        sen_conf = _confidence_for_category("seniority", computed)
        insights.append(
            MarketInsight(
                category="seniority",
                finding=(
                    f"Seniority scope '{sen.requested_scope_label}': top category is {top_b.label} "
                    f"({top_b.posting_count} of {sen.denominator_count} analyzed postings, {top_b.percentage_of_analyzed:.1f}%)."
                ),
                confidence=sen_conf,  # type: ignore[arg-type]
                evidence_count=top_b.posting_count,
                denominator=sen.denominator_count,
                supporting_posting_ids=list(top_b.supporting_posting_ids),
                metric_identity=f"seniority:{top_b.category}",
            )
        )
    return insights


def _is_sparse_metrics(computed: ComputedMetrics) -> bool:
    is_targeted_sparse = bool(
        computed.seniority is not None
        and computed.seniority.is_targeted_scope
        and computed.seniority.confirmed_match_count < 5
    )
    return computed.demand.unique_relevant_count < 5 or is_targeted_sparse


def _provisional_sparse_outlook_reason(computed: ComputedMetrics) -> str:
    unique_cnt = computed.demand.unique_relevant_count
    if (
        computed.seniority is not None
        and computed.seniority.is_targeted_scope
        and computed.seniority.confirmed_match_count < 5
        and unique_cnt >= 5
    ):
        conf_cnt = computed.seniority.confirmed_match_count
        prefix = f"0 of {unique_cnt}" if conf_cnt == 0 else f"only {conf_cnt} of {unique_cnt}"
        return (
            f"Provisional label: {prefix} relevant posting(s) "
            f"confirmed {computed.seniority.requested_scope_label}; hiring difficulty cannot be established; "
            "job postings reflect employer demand, not candidate supply."
        )
    return (
        f"Provisional label: hiring difficulty cannot be established from "
        f"{unique_cnt} retrieved posting(s); "
        "job postings reflect employer demand, not candidate supply."
    )


def _build_deterministic_draft(
    computed: ComputedMetrics,
    state: ScoutState,
    relevant_ids: list[str],
) -> BriefDraft:
    parsed = state.get("parsed_request")
    role = parsed.role if parsed and parsed.role else "Target Role"
    loc = parsed.location if parsed and parsed.location else "Target Location"
    d = computed.demand
    c = computed.compensation

    if d.unique_relevant_count == 0:
        summary = (
            f"Zero relevant job postings were retrieved for {role} in {loc}. "
            f"Available evidence is insufficient to characterize market demand, compensation, or skill requirements."
        )
    else:
        scope_text = format_requested_scope(parsed)
        summary = (
            f"Retrieved {d.unique_relevant_count} unique relevant postings for {role} in {loc} "
            f"(seniority scope: {scope_text}) across {d.distinct_known_employers} known employers, with "
            f"{d.successfully_analyzed_count} postings analyzed for skills. Employer-disclosed compensation is usable in "
            f"{c.usable_disclosed_count} of {c.total_relevant_postings} postings ({c.usable_coverage_rate * 100:.1f}%)."
        )

    outlook: HiringOutlook = "Competitive"
    if _is_sparse_metrics(computed):
        reason = _provisional_sparse_outlook_reason(computed)
    else:
        reason = (
            f"Directional demand assessment based on {d.unique_relevant_count} postings across "
            f"{d.distinct_known_employers} employers; postings do not measure candidate supply."
        )

    return BriefDraft(
        summary=summary,
        insights=_build_deterministic_insights(computed, relevant_ids),
        suggested_job_title=role,
        salary_band_note=_format_verified_salary_band(computed),
        top_skills=[sk.skill for sk in computed.skills.skills[:5]],
        hiring_outlook=outlook,
        outlook_reason=reason,
    )


def _expand_supporting_ids(
    category: str,
    cited_ids: list[str],
    evidence_count: int,
    all_relevant_ids: list[str],
    computed: ComputedMetrics,
    *,
    finding: str = "",
    metric_identity: str | None = None,
) -> tuple[list[str], str | None]:
    """Resolve complete verified posting IDs using explicit metric identity before count matching."""
    if category == "skills" and computed.skills.skills:
        skill_map = {sm.skill.lower(): sm for sm in computed.skills.skills}
        resolved_identity: str | None = metric_identity
        if resolved_identity and resolved_identity.lower() in skill_map:
            sm = skill_map[resolved_identity.lower()]
            if len(cited_ids) < sm.posting_count and set(cited_ids).issubset(sm.supporting_posting_ids):
                return list(sm.supporting_posting_ids), sm.skill
            return cited_ids, sm.skill

        ordered_names = sorted((sm.skill for sm in computed.skills.skills), key=len, reverse=True)
        skill_pat = re.compile(
            r"(?<![a-zA-Z0-9])(" + "|".join(re.escape(n) for n in ordered_names) + r")(?![a-zA-Z0-9])",
            re.IGNORECASE,
        )
        matched_skills: list[str] = []
        for match in skill_pat.finditer(finding or ""):
            canonical = skill_map[match.group(1).lower()].skill
            if canonical not in matched_skills:
                matched_skills.append(canonical)

        if len(matched_skills) == 1:
            sm = skill_map[matched_skills[0].lower()]
            if len(cited_ids) == evidence_count and evidence_count == sm.posting_count:
                return cited_ids, sm.skill
            if sm.posting_count == evidence_count and set(cited_ids).issubset(sm.supporting_posting_ids):
                return list(sm.supporting_posting_ids), sm.skill
            return cited_ids, sm.skill

        if len(cited_ids) == evidence_count:
            return cited_ids, (", ".join(matched_skills) if matched_skills else None)

        cited_set = set(cited_ids)
        if matched_skills:
            union_ids: list[str] = []
            seen_u: set[str] = set()
            for sk_name in matched_skills:
                for pid in skill_map[sk_name.lower()].supporting_posting_ids:
                    if pid not in seen_u:
                        seen_u.add(pid)
                        union_ids.append(pid)
            if len(union_ids) == evidence_count and cited_set.issubset(seen_u):
                return union_ids, ", ".join(matched_skills)

        candidates = [
            sm
            for sm in computed.skills.skills
            if sm.posting_count == evidence_count and cited_set.issubset(sm.supporting_posting_ids)
        ]
        if len(candidates) == 1:
            return list(candidates[0].supporting_posting_ids), candidates[0].skill
        return cited_ids, metric_identity

    if category == "seniority" and computed.seniority is not None and computed.seniority.distribution:
        sen = computed.seniority
        cited_set = set(cited_ids)
        b_map = {b.category.lower(): b for b in sen.distribution}
        ident_key = (metric_identity or "").removeprefix("seniority:").strip().lower()
        if ident_key in b_map:
            b = b_map[ident_key]
            if cited_set.issubset(b.supporting_posting_ids) and evidence_count == b.posting_count:
                return list(b.supporting_posting_ids), f"seniority:{b.category}"
        candidates = [
            b
            for b in sen.distribution
            if b.posting_count == evidence_count and cited_set.issubset(b.supporting_posting_ids)
        ]
        if len(candidates) == 1:
            return list(candidates[0].supporting_posting_ids), f"seniority:{candidates[0].category}"
        return cited_ids, metric_identity

    if len(cited_ids) == evidence_count:
        return cited_ids, metric_identity
    if category == "compensation" and evidence_count == computed.compensation.usable_disclosed_count:
        return list(computed.compensation.supporting_posting_ids), metric_identity or "compensation_disclosed"
    if category == "demand" and evidence_count == computed.demand.unique_relevant_count:
        return all_relevant_ids, metric_identity or "unique_relevant_postings"
    return cited_ids, metric_identity


def _finalize_brief(
    draft: BriefDraft,
    computed: ComputedMetrics,
    state: ScoutState,
    *,
    extra_limitations: list[str] | None = None,
    settings: Settings | None = None,
    report_generation_mode: str = "accepted_llm_draft",
    report_fallback_reason: str | None = None,
) -> MarketBrief:
    postings = list(state.get("relevant_postings") or [])
    all_relevant_ids = [p.posting_id for p in postings]
    all_valid_ids = set(all_relevant_ids)
    comp_ids = set(computed.compensation.supporting_posting_ids)
    skill_ids = {pid for sm in computed.skills.skills for pid in sm.supporting_posting_ids}
    parsed = state.get("parsed_request")

    cleaned_insights: list[MarketInsight] = []
    for ins in draft.insights:
        unique_ids = list(dict.fromkeys(pid for pid in ins.supporting_posting_ids if pid in all_valid_ids))
        if ins.category == "compensation":
            unique_ids = [pid for pid in unique_ids if pid in comp_ids]
        elif ins.category == "skills":
            unique_ids = [pid for pid in unique_ids if pid in skill_ids]
        resolved_ids, resolved_identity = _expand_supporting_ids(
            ins.category,
            unique_ids,
            ins.evidence_count,
            all_relevant_ids,
            computed,
            finding=ins.finding,
            metric_identity=ins.metric_identity,
        )
        cleaned_insights.append(
            MarketInsight(
                category=ins.category,
                finding=ins.finding,
                confidence=_confidence_for_category(ins.category, computed),  # type: ignore[arg-type]
                evidence_count=len(resolved_ids),
                denominator=ins.denominator,
                supporting_posting_ids=resolved_ids,
                metric_identity=resolved_identity,
                limitations=ins.limitations,
            )
        )
    if not cleaned_insights:
        cleaned_insights = _build_deterministic_insights(
            computed, all_relevant_ids
        )

    # Enforce conservative outlook policy for sparse or <5 confirmed evidence without duplicating phrases.
    is_sparse = _is_sparse_metrics(computed)
    outlook: HiringOutlook = draft.hiring_outlook
    outlook_reason = draft.outlook_reason.strip()
    discloses_uncertainty = any(
        phrase in outlook_reason.lower()
        for phrase in ("cannot establish", "cannot be established", "cannot be reliably established")
    )
    if is_sparse:
        if outlook == "Favourable" or not discloses_uncertainty or "provisional" in outlook_reason.lower():
            if outlook == "Favourable":
                outlook = "Competitive"
            outlook_reason = _provisional_sparse_outlook_reason(computed)
    elif "supply" not in outlook_reason.lower():
        outlook_reason = f"{outlook_reason} (Directional demand assessment; does not measure candidate supply.)"

    verified_skill_names = [sk.skill for sk in computed.skills.skills]
    verified_skill_lookup = {name.lower(): name for name in verified_skill_names}
    chosen_skills: list[str] = []
    for raw_sk in draft.top_skills:
        norm = normalize_skill_name(raw_sk)
        canonical = verified_skill_lookup.get(norm.lower())
        if canonical and canonical not in chosen_skills:
            chosen_skills.append(canonical)
        if len(chosen_skills) >= 5:
            break
    if not chosen_skills:
        chosen_skills = verified_skill_names[:5]

    suggested_title = draft.suggested_job_title.strip() or (
        parsed.role if parsed and parsed.role else "Target Role"
    )
    recommendations = BriefRecommendations(
        suggested_job_title=suggested_title,
        salary_band=_format_verified_salary_band(computed),
        top_skills=chosen_skills,
    )

    c = computed.compensation
    sal_summary = (
        f"disclosed={c.disclosed_count}/{c.total_relevant_postings} "
        f"({c.disclosure_rate * 100:.1f}%), usable={c.usable_disclosed_count} "
        f"({c.usable_coverage_rate * 100:.1f}%), predicted_excluded={c.predicted_count}, "
        f"unknown_excluded={c.unknown_provenance_count}"
    )

    assumptions = [
        f"Hourly pay explicitly identified as full-time is annualized using {c.hourly_annualization_hours} hours/year.",
        "Monthly pay is annualized by multiplying by 12; unestablished pay periods are excluded.",
        "Salary ranges are summarized using min/max midpoints; one-sided ranges use the provided endpoint.",
        "Percentiles use inclusive linear interpolation; confidence reflects evidence strength, not probability.",
    ]
    retrieval_result = state.get("retrieval_result")
    retrieval_status = (
        retrieval_result.status
        if retrieval_result is not None
        else ("completed" if computed.demand.unique_relevant_count > 0 else "limited_evidence")
    )
    is_targeted = _is_targeted_seniority_request(parsed)
    confirmed_post_analysis = (
        computed.seniority.confirmed_match_count if computed.seniority is not None else 0
    )
    req_threshold = settings.min_relevant_postings if settings is not None else 30
    limitations = list(computed.overall_limitations) + list(state.get("errors") or [])
    if is_targeted and confirmed_post_analysis < req_threshold and retrieval_status == "completed":
        retrieval_status = "limited_evidence"
        limitations.append(
            f"Targeted experience threshold unmet after batch analysis: {confirmed_post_analysis}/{req_threshold} confirmed matching posting(s)."
        )
    stop_reason = (
        str(state.get("stop_reason") or "").strip()
        or (retrieval_result.stop_reason if retrieval_result is not None else "")
    )
    http_used = int(state.get("http_requests_used") or 0)
    is_fixture = bool(state.get("is_synthetic_fixture", False))
    actual_http = 0 if is_fixture else http_used
    simulated_http = http_used if is_fixture else 0
    budget_limited = stop_reason in {
        "http_budget_exhausted",
        "fallback_budget_exhausted",
        "server_usage_cap_exhausted",
    }

    if budget_limited:
        budget_msg = (
            f"Retrieval stopped because the HTTP budget ({http_used} request(s)) was exhausted "
            f"with {computed.demand.unique_relevant_count} relevant posting(s)."
        )
        if budget_msg not in limitations:
            limitations.append(budget_msg)
    if extra_limitations:
        limitations.extend(extra_limitations)

    filter_stats = state.get("filter_stats") or FilterStats()
    providers_used = list(state.get("providers_used") or [])
    if not providers_used and state.get("search_attempts"):
        for att in state.get("search_attempts") or []:
            p_name = getattr(att, "provider", "adzuna")
            if p_name not in providers_used:
                providers_used.append(p_name)

    fallback_triggered = bool(state.get("fallback_triggered", False))
    fallback_trigger_reason = state.get("fallback_trigger_reason")
    http_by_prov = dict(state.get("http_requests_by_provider") or {})
    if not http_by_prov and http_used > 0 and providers_used:
        http_by_prov = {providers_used[0]: http_used}

    credits_reserved = int(state.get("jsearch_credits_reserved") or 0)
    credits_unverified = bool(state.get("jsearch_credits_unverified", False))
    credits_billed = (
        None
        if credits_unverified
        else (int(state.get("jsearch_credits_billed") or 0) if credits_reserved > 0 else None)
    )

    if "jsearch" in providers_used:
        limitations.append(
            "JSearch does not report total matching market counts; sample counts represent retrieved postings only."
        )
        if credits_unverified:
            limitations.append(
                f"JSearch billed credits could not be confirmed due to timeout/504 ({credits_reserved} reserved credit(s) may still apply)."
            )

    if is_fixture:
        attribution = "Synthetic offline fixture demonstration only; 0 live Adzuna API requests were executed."
    elif "adzuna" in providers_used and "jsearch" in providers_used:
        attribution = (
            "Job data provided by Adzuna (https://www.adzuna.com). "
            "Predicted salary estimates powered by Adzuna Jobsworth where flagged. "
            "Additional live job listings retrieved via JSearch (OpenWeb Ninja, https://www.openwebninja.com/api/jsearch)."
        )
    elif providers_used == ["jsearch"]:
        attribution = "Live job listings retrieved via JSearch (OpenWeb Ninja, https://www.openwebninja.com/api/jsearch)."
    else:
        attribution = (
            "Job data provided by Adzuna (https://www.adzuna.com). "
            "Predicted salary estimates powered by Adzuna Jobsworth where flagged."
        )

    confirmed_cnt = (
        computed.seniority.confirmed_match_count
        if computed.seniority is not None
        else filter_stats.confirmed_experience_count
    )
    unknown_cnt = (
        computed.seniority.unknown_experience_count
        if computed.seniority is not None
        else filter_stats.unknown_experience_count
    )
    conflicting_cnt = (
        filter_stats.conflicting_experience_count
        + (computed.seniority.conflicting_count if computed.seniority is not None else 0)
    )

    applied_pref_meta = state.get("applied_preferences") or {}
    applied_pref_fields = [str(f) for f in (applied_pref_meta.get("applied_from_store") or []) if f]
    pref_notes: list[str] = []
    if applied_pref_meta.get("applied_labels"):
        pref_notes.append(
            f"Applied saved preferences: {', '.join(str(x) for x in applied_pref_meta['applied_labels'])}."
        )
    if applied_pref_meta.get("overridden_by_request"):
        pref_notes.append(
            f"Current request overrode saved preferences: {', '.join(str(x) for x in applied_pref_meta['overridden_by_request'])}."
        )
    if applied_pref_meta.get("overridden_by_ui"):
        pref_notes.append(
            f"Current UI selection overrode saved preferences: {', '.join(str(x) for x in applied_pref_meta['overridden_by_ui'])}."
        )
    if state.get("memory_enabled") is False and (state.get("user_id") or state.get("applied_preferences")):
        pref_notes.append("Remember preferences disabled for this run.")
    if state.get("preference_action_note"):
        pref_notes.append(str(state["preference_action_note"]))
    if parsed is not None and parsed.work_mode != "unspecified":
        pref_notes.append(f"Requested work arrangement: {parsed.work_mode}.")

    batch_analysis = state.get("batch_analysis")
    batch_mode = batch_analysis.execution_mode if batch_analysis is not None else ""
    batch_count = len(batch_analysis.batch_summaries) if batch_analysis is not None else 0
    max_obs_conc = batch_analysis.max_observed_concurrency if batch_analysis is not None else 0
    est_batch_tok = batch_analysis.total_estimated_input_tokens if batch_analysis is not None else 0
    act_batch_in = batch_analysis.total_actual_input_tokens if batch_analysis is not None else None
    act_batch_out = batch_analysis.total_actual_output_tokens if batch_analysis is not None else None
    batch_calls = batch_analysis.total_llm_calls if batch_analysis is not None else 0
    batch_retries = batch_analysis.total_retries if batch_analysis is not None else 0
    batch_ctx_fails = batch_analysis.context_limit_failures if batch_analysis is not None else 0
    batch_rate_fails = batch_analysis.rate_limit_failures if batch_analysis is not None else 0

    run_notes = BriefRunNotes(
        original_request=state.get("raw_request") or "",
        clarification_history=list(state.get("clarification_history") or []),
        search_attempts=list(state.get("search_attempts") or []),
        raw_retrieved_count=filter_stats.raw_count,
        unique_relevant_count=computed.demand.unique_relevant_count,
        successfully_analyzed_count=computed.demand.successfully_analyzed_count,
        http_requests_used=http_used,
        actual_http_requests=actual_http,
        simulated_http_requests=simulated_http,
        retrieval_status=retrieval_status,
        stop_reason=stop_reason,
        budget_limited=budget_limited,
        salary_coverage_summary=sal_summary,
        assumptions=assumptions,
        errors_and_limitations=limitations,
        requested_scope=format_requested_scope(parsed),
        report_generation_mode=report_generation_mode,  # type: ignore[arg-type]
        report_fallback_reason=report_fallback_reason,
        providers_used=providers_used,
        fallback_triggered=fallback_triggered,
        fallback_trigger_reason=fallback_trigger_reason,
        http_requests_by_provider=http_by_prov,
        jsearch_credits_reserved=credits_reserved,
        jsearch_credits_billed=credits_billed,
        jsearch_credits_unverified=credits_unverified,
        relevant_counts_by_provider=dict(filter_stats.relevant_counts_by_provider or {}),
        cross_provider_duplicate_count=filter_stats.cross_provider_duplicate_count,
        confirmed_experience_count=confirmed_cnt,
        unknown_experience_count=unknown_cnt,
        conflicting_experience_count=conflicting_cnt,
        provider_attribution=attribution,
        remembered_preferences_applied=applied_pref_fields,
        preference_precedence_notes=pref_notes,
        batch_execution_mode=batch_mode,
        batch_count=batch_count,
        max_observed_concurrency=max_obs_conc,
        estimated_batch_input_tokens=est_batch_tok,
        actual_batch_input_tokens=act_batch_in,
        actual_batch_output_tokens=act_batch_out,
        batch_llm_calls=batch_calls,
        batch_retries=batch_retries,
        batch_context_limit_failures=batch_ctx_fails,
        batch_rate_limit_failures=batch_rate_fails,
        is_synthetic_fixture=is_fixture,
    )

    source_urls = (
        [
            {"posting_id": p.posting_id, "title": p.title, "redirect_url": ""}
            for p in postings
        ]
        if is_fixture
        else [
            {
                "posting_id": p.posting_id,
                "title": p.title,
                "redirect_url": redact_secrets(p.redirect_url, settings),
            }
            for p in postings
            if p.redirect_url
        ]
    )

    return MarketBrief(
        summary=draft.summary.strip(),
        insights=cleaned_insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        outlook_reason=outlook_reason,
        outlook_is_provisional=is_sparse,
        demand_metrics=computed.demand,
        compensation_metrics=computed.compensation,
        skill_metrics=computed.skills,
        seniority_metrics=computed.seniority,
        run_notes=run_notes,
        source_urls=source_urls,
    )


def _compact_computed_metrics_for_prompt(computed: ComputedMetrics) -> str:
    """Serialize ComputedMetrics with capped ID arrays so writer prompt stays compact even at 450+ postings."""
    compact_employers = [
        emp.model_copy(update={"posting_ids": emp.posting_ids[:10]})
        for emp in computed.demand.top_employers
    ]
    compact_demand = computed.demand.model_copy(update={"top_employers": compact_employers})
    compact_comp = computed.compensation.model_copy(
        update={"supporting_posting_ids": computed.compensation.supporting_posting_ids[:25]}
    )
    compact_skills = computed.skills.model_copy(
        update={
            "skills": [
                sk.model_copy(update={"supporting_posting_ids": sk.supporting_posting_ids[:10]})
                for sk in computed.skills.skills[:15]
            ]
        }
    )
    compact_sen = None
    if computed.seniority is not None:
        compact_sen = computed.seniority.model_copy(
            update={
                "distribution": [
                    b.model_copy(update={"supporting_posting_ids": b.supporting_posting_ids[:10]})
                    for b in computed.seniority.distribution
                ]
            }
        )
    compact = computed.model_copy(
        update={
            "demand": compact_demand,
            "compensation": compact_comp,
            "skills": compact_skills,
            "seniority": compact_sen,
        }
    )
    return compact.model_dump_json()


def write_brief(
    state: ScoutState,
    *,
    llm: Any,
    settings: Settings,
) -> dict[str, Any]:
    """Generate, verify, and render the structured MarketBrief from ComputedMetrics."""
    computed = state.get("computed_metrics")
    if computed is None:
        raise ValueError("write_brief requires computed_metrics in state.")

    postings = list(state.get("relevant_postings") or [])
    relevant_ids = [p.posting_id for p in postings]
    all_valid_ids = set(relevant_ids)
    comp_ids = set(computed.compensation.supporting_posting_ids)
    skill_ids = {pid for sm in computed.skills.skills for pid in sm.supporting_posting_ids}

    structured_llm = llm.with_structured_output(BriefDraft)
    parsed = state.get("parsed_request")

    base_prompt = (
        f"HiringRequest: {parsed.model_dump_json() if parsed else 'null'}\n"
        f"Requested scope: {format_requested_scope(parsed)}\n"
        f"Compensation rules reminder: usable_disclosed_count={computed.compensation.usable_disclosed_count}, "
        f"total_relevant_postings (disclosure denominator)={computed.compensation.total_relevant_postings}, "
        f"scope_label={computed.compensation.scope_label!r}.\n"
        f"ComputedMetrics: {_compact_computed_metrics_for_prompt(computed)}\n"
        f"Valid all_posting_ids (sample): {relevant_ids[:30]}\n"
        f"Valid compensation_posting_ids (sample): {computed.compensation.supporting_posting_ids[:25]}\n"
        f"Top skills summary: {[{'skill': sk.skill, 'count': sk.posting_count, 'pct': sk.percentage_of_analyzed, 'ids': sk.supporting_posting_ids[:10]} for sk in computed.skills.skills[:10]]}"
    )

    validated_draft: BriefDraft | None = None
    extra_notes: list[str] = []
    validation_errors: list[str] = []

    for attempt in range(2):
        prompt = (
            base_prompt
            if attempt == 0
            else (
                f"{base_prompt}\n\n"
                f"Previous draft failed validation with errors: {validation_errors}.\n"
                "Remember: for compensation insights, set evidence_count=usable_disclosed_count and denominator=total_relevant_postings.\n"
                "Fix all errors using ONLY the exact numbers and posting IDs present in ComputedMetrics."
            )
        )
        try:
            raw = structured_llm.invoke(
                [SystemMessage(content=_WRITER_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            candidate = (
                raw if isinstance(raw, BriefDraft) else BriefDraft.model_validate(raw)
            )
        except Exception as exc:
            validation_errors = [
                redact_secrets(f"Malformed BriefDraft response: {exc}", settings)
            ]
            continue

        errs = _validate_draft(
            candidate, computed, state, all_valid_ids, comp_ids, skill_ids
        )
        if not errs:
            validated_draft = candidate
            break
        validation_errors = errs

    if validated_draft is None:
        report_mode = "deterministic_fallback"
        fallback_reason = "; ".join(validation_errors)
        extra_notes.append(
            "Structured brief draft failed validation/generation after bounded recovery; "
            f"rendered strictly deterministic metrics-backed report ({fallback_reason})."
        )
        validated_draft = _build_deterministic_draft(computed, state, relevant_ids)
    else:
        report_mode = "accepted_llm_draft"
        fallback_reason = None

    final_brief = _finalize_brief(
        validated_draft,
        computed,
        state,
        extra_limitations=extra_notes,
        settings=settings,
        report_generation_mode=report_mode,
        report_fallback_reason=fallback_reason,
    )
    markdown = render_market_brief_markdown(final_brief)
    return {
        "final_brief": final_brief,
        "brief_markdown": markdown,
        "run_notes": [f"Generated MarketBrief (outlook={final_brief.hiring_outlook}, provisional={final_brief.outlook_is_provisional})."],
        "executed_nodes": ["write_brief"],
    }
