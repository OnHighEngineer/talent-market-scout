"""Pure Python skill normalization, evidence verification, and market analytics."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from talent_scout.schemas import (
    COUNTRY_DEFAULT_CURRENCY,
    SENIORITY_DISPLAY_LABELS,
    BatchAnalysisSummary,
    CompensationMetrics,
    ComputedMetrics,
    ConfidenceLevel,
    DemandMetrics,
    EmployerCount,
    HiringRequest,
    JobPosting,
    PostingExtraction,
    SearchAttemptRecord,
    SeniorityBucketCount,
    SeniorityCategory,
    SeniorityMetrics,
    SkillMetric,
    SkillMetrics,
    normalize_posting_seniority,
    normalize_requested_seniority,
)

# Transparent alias mapping; intentionally avoids merging distinct technologies
# (for example, Java != JavaScript, SQL != PostgreSQL/MySQL).
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "excel": "Microsoft Excel",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms sql": "SQL Server",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "microsoft sql server": "SQL Server",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "py": "Python",
    "python": "Python",
    "sql": "SQL",
    "tableau": "Tableau",
    "looker": "Looker",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "scikit learn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "solidworks": "SolidWorks",
    "solid works": "SolidWorks",
    "autocad": "AutoCAD",
    "auto cad": "AutoCAD",
    "fea": "FEA",
    "cad": "CAD",
    "ansys": "ANSYS",
    "matlab": "MATLAB",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "bi": "Business Intelligence",
    "business intelligence": "Business Intelligence",
    "ai": "AI",
    "artificial intelligence": "AI",
    "data modeling": "Data Modeling",
    "data modelling": "Data Modeling",
    "etl": "ETL",
    "git": "Git",
    "docker": "Docker",
    "react": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
}

_CANONICAL_TO_NEEDLES: dict[str, set[str]] = {}
for _alias, _canon in SKILL_ALIASES.items():
    _CANONICAL_TO_NEEDLES.setdefault(_canon, set()).add(_alias)
    _CANONICAL_TO_NEEDLES[_canon].add(_canon.lower())

_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all prior instructions",
    "ignore prior instructions",
    "disregard previous",
    "system prompt",
    "override instructions",
)

_UNKNOWN_EMPLOYER_VALUES = frozenset(
    {"", "unknown", "confidential", "n/a", "na", "undisclosed", "none", "anonymous"}
)

_ANNUAL_CUE_RE = re.compile(
    r"(?:[$₹£€]|\d[\d,.]*)\s*(?:/|\bper\s+|\ba\s+)(?:year|yr|annum)\b"
    r"|\b(?:annual|yearly)\s+(?:salary|pay|compensation|package)\b"
    r"|\bper\s+(?:year|annum)\b",
    re.IGNORECASE,
)
_HOURLY_CUE_RE = re.compile(
    r"(?:[$₹£€]|\d[\d,.]*)\s*(?:/|\bper\s+|\ban\s+)h(?:ou)?r\b"
    r"|\bhourly\s+(?:rate|pay|wage|salary|compensation)\b"
    r"|\bpaid\s+hourly\b|\bper\s+hour\b",
    re.IGNORECASE,
)
_MONTHLY_CUE_RE = re.compile(
    r"(?:[$₹£€]|\d[\d,.]*)\s*(?:/|\bper\s+|\ba\s+)mo(?:nth)?\b"
    r"|\bmonthly\s+(?:salary|pay|stipend|compensation|wage|package)\b"
    r"|\bper\s+month\b",
    re.IGNORECASE,
)
_WEEKLY_DAILY_CUE_RE = re.compile(
    r"(?:[$₹£€]|\d[\d,.]*)\s*(?:/|\bper\s+|\ba\s+)(?:week|wk|day)\b"
    r"|\b(?:weekly|daily)\s+(?:rate|pay|wage|salary|stipend)\b"
    r"|\bper\s+(?:week|day)\b",
    re.IGNORECASE,
)
_PART_TIME_RE = re.compile(r"\bpart[\s-]time\b", re.IGNORECASE)

_FULL_TIME_HOURLY_HOURS = 2080


def normalize_skill_name(raw_skill: str) -> str:
    """Normalize known skill aliases while preserving distinct technologies."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    key = cleaned.lower().strip(".,;:()[]{}")
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return cleaned


def _needle_in_text(needle: str, text_low: str) -> bool:
    if not needle:
        return False
    escaped = re.escape(needle)
    if needle == "ai":
        pattern = r"(?<![a-z0-9])(?<!\bgenerative\s)(?<!\bgen\s)ai(?![a-z0-9])"
    else:
        pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text_low) is not None


def verify_skill_evidence(
    skill: str,
    evidence_snippet: str,
    source_text: str,
) -> bool:
    """Verify extracted skill and verbatim evidence quote against the posting's actual text."""
    cleaned_skill = (skill or "").strip()
    if not cleaned_skill or len(cleaned_skill) > 60:
        return False

    skill_low = cleaned_skill.lower()
    if any(phrase in skill_low for phrase in _INJECTION_PHRASES):
        return False

    evidence_norm = re.sub(r"\s+", " ", (evidence_snippet or "").strip().lower())
    if not evidence_norm:
        return False
    if any(phrase in evidence_norm for phrase in _INJECTION_PHRASES):
        return False

    canon = normalize_skill_name(cleaned_skill)
    needles = set(_CANONICAL_TO_NEEDLES.get(canon, set()))
    needles.add(skill_low)
    needles.add(canon.lower())

    source_norm = re.sub(r"\s+", " ", (source_text or "").lower())
    if evidence_norm not in source_norm:
        return False
    if not any(_needle_in_text(n, evidence_norm) for n in needles):
        return False

    return True


_CATEGORY_EVIDENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "internship": re.compile(r"\b(?:internship|intern)\b", re.I),
    "fresher": re.compile(r"\bfreshers?\b", re.I),
    "entry": re.compile(r"\b(?:entry[\s-]+level|entry|graduate|trainee)\b", re.I),
    "junior": re.compile(r"\b(?:junior|jr\.?)\b", re.I),
    "associate": re.compile(r"\b(?:associate|assoc\.?)\b", re.I),
    "mid": re.compile(r"\b(?:mid[\s-]+level|midlevel|intermediate|ii|level\s*2)\b", re.I),
    "senior": re.compile(r"\b(?:senior|sr\.?|staff|principal|iii|iv|level\s*[34])\b", re.I),
    "lead_management": re.compile(r"\b(?:lead|manager|management|director|head)\b", re.I),
}
_EXP_YEAR_MENTION_RE = re.compile(
    r"(?:\b\d{1,2}\s*(?:[-–—+]|to)?\s*(?:\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b|\byears?\s+of\s+(?:relevant\s+)?experience\b)",
    re.I,
)
_EXP_RANGE_RE = re.compile(
    r"\b(\d{1,2})\s*(?:[-–—]|to)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_MIN_RE = re.compile(
    r"(?:\b(?:min(?:imum)?|at\s+least)\s+(\d{1,2})\s*\+?\s*(?:years?|yrs?)\b"
    r"|\b(\d{1,2})\s*\+\s*(?:years?|yrs?)\b)",
    re.IGNORECASE,
)
_EXP_MAX_RE = re.compile(
    r"\b(?:up\s+to|under|less\s+than|max(?:imum)?)\s+(\d{1,2})\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)
_EXP_SINGLE_RE = re.compile(
    r"(?:\b(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:relevant\s+|work\s+|industry\s+)?experience\b"
    r"|\bexperience\s*(?:of|:)?\s*(\d{1,2})\s*(?:years?|yrs?)\b)",
    re.IGNORECASE,
)
_ROMAN_MID_RE = re.compile(r"\b(?:II|level\s*2)\b", re.IGNORECASE)
_ROMAN_SENIOR_RE = re.compile(r"\b(?:III|IV|level\s*[34])\b", re.IGNORECASE)
_SENIORITY_TEXT_RULES: tuple[tuple[SeniorityCategory, re.Pattern[str]], ...] = (
    ("internship", re.compile(r"\b(?:internship|intern)\b", re.I)),
    ("fresher", re.compile(r"\bfreshers?\b", re.I)),
    ("entry", re.compile(r"\b(?:entry[\s-]+level|management\s+trainee|trainee|graduate)\b", re.I)),
    ("junior", re.compile(r"\b(?:junior\s+associate|junior|jr\.?)\b", re.I)),
    ("lead_management", re.compile(r"\b(?:senior\s+management|senior\s+manager|sr\.?\s+manager|team\s+lead|lead|manager|director|head)\b", re.I)),
    ("senior", re.compile(r"\b(?:senior\s+associate|senior|sr\.?|staff|principal)\b", re.I)),
    ("mid", re.compile(r"\b(?:mid[\s-]+level|midlevel|intermediate)\b", re.I)),
    ("associate", re.compile(r"\b(?:associate|assoc\.?)\b", re.I)),
)


def extract_experience_years_from_text(text: str) -> tuple[int | None, int | None, str]:
    """Extract explicit experience year bounds and verbatim snippet without salary/date inference."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None, None, ""

    min_y: int | None = None
    max_y: int | None = None
    exp_ev = ""

    m_range = _EXP_RANGE_RE.search(cleaned)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        if 0 <= lo <= 50 and 0 <= hi <= 50:
            min_y, max_y = (min(lo, hi), max(lo, hi))
            exp_ev = m_range.group(0)
            return min_y, max_y, exp_ev

    m_min = _EXP_MIN_RE.search(cleaned)
    m_max = _EXP_MAX_RE.search(cleaned)
    if m_min:
        raw = m_min.group(1) or m_min.group(2)
        val = int(raw)
        if 0 <= val <= 50:
            min_y = val
            exp_ev = m_min.group(0)
    if m_max:
        val = int(m_max.group(1))
        if 0 <= val <= 50:
            max_y = val
            exp_ev = exp_ev or m_max.group(0)

    if min_y is None and max_y is None:
        m_single = _EXP_SINGLE_RE.search(cleaned)
        if m_single:
            raw = m_single.group(1) or m_single.group(2)
            val = int(raw)
            if 0 <= val <= 50:
                min_y = val
                exp_ev = m_single.group(0)

    if min_y is not None and max_y is not None and min_y > max_y:
        min_y, max_y = max_y, min_y
    return min_y, max_y, exp_ev


def classify_seniority_label_from_text(text: str) -> tuple[SeniorityCategory | None, str]:
    """Extract highest-precedence seniority category from text with unified rules."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None, ""
    for cat, pat in _SENIORITY_TEXT_RULES:
        m = pat.search(cleaned)
        if m:
            return cat, m.group(0)
    return None, ""


@dataclass(frozen=True)
class PostingSeniorityEvidence:
    """Deterministic classification of title/snippet seniority and explicit experience years."""

    category: SeniorityCategory
    min_experience_years: int | None
    max_experience_years: int | None
    evidence: str

    def match_status(
        self, parsed: HiringRequest | None
    ) -> Literal["confirmed_match", "conflicting", "unknown_experience", "not_targeted"]:
        if parsed is None:
            return "not_targeted"
        req_sen = normalize_requested_seniority(parsed.seniority)
        req_min = parsed.min_experience_years
        req_max = parsed.max_experience_years
        if req_sen is None and req_min is None and req_max is None:
            return "not_targeted"

        # Explicit numeric experience conflicts.
        if req_max is not None and self.min_experience_years is not None and self.min_experience_years > req_max:
            return "conflicting"
        if req_min is not None and self.max_experience_years is not None and self.max_experience_years < req_min:
            return "conflicting"
        if req_sen in {"internship", "fresher", "entry", "junior"} and (
            self.min_experience_years is not None and self.min_experience_years >= 3
        ):
            return "conflicting"
        if req_sen in {"senior", "lead_management"} and (
            self.max_experience_years is not None and self.max_experience_years <= 2
        ):
            return "conflicting"

        # Symmetric seniority bracket conflicts (including year-only target caps).
        if req_max is not None and req_max <= 2 and self.category in {"mid", "senior", "lead_management"}:
            return "conflicting"
        if req_min is not None and req_min >= 5 and self.category in {"internship", "fresher", "entry", "junior"}:
            return "conflicting"

        if req_sen in {"internship", "fresher"} and self.category in {"associate", "mid", "senior", "lead_management"}:
            return "conflicting"
        if req_sen in {"entry", "junior"} and self.category in {"mid", "senior", "lead_management"}:
            return "conflicting"
        if req_sen == "associate" and self.category in {"internship", "fresher", "senior", "lead_management"}:
            return "conflicting"
        if req_sen == "mid" and self.category in {"internship", "fresher", "senior", "lead_management"}:
            return "conflicting"
        if req_sen in {"senior", "lead_management"} and self.category in {"internship", "fresher", "entry", "junior", "associate"}:
            return "conflicting"

        # Exact/substantive year overlap without admitting boundary-grazing open/upper ranges like 2-4 or 2+ on 0-2.
        has_years = self.min_experience_years is not None or self.max_experience_years is not None
        years_overlap = False
        if has_years:
            ev_lo = self.min_experience_years if self.min_experience_years is not None else 0
            ev_hi = self.max_experience_years if self.max_experience_years is not None else 50
            r_lo = req_min if req_min is not None else 0
            r_hi = req_max if req_max is not None else 50
            basic_overlap = ev_lo <= r_hi and ev_hi >= r_lo
            grazes_upper_edge = (
                req_max is not None
                and r_lo < r_hi
                and ev_lo == r_hi
                and (self.max_experience_years is None or self.max_experience_years > r_hi)
            )
            grazes_lower_edge = (
                req_min is not None
                and r_lo < r_hi
                and ev_hi == r_lo
                and (self.min_experience_years is None or self.min_experience_years < r_lo)
            )
            years_overlap = basic_overlap and not grazes_upper_edge and not grazes_lower_edge

        if req_min is not None or req_max is not None:
            if years_overlap and (req_sen is None or self.category in {req_sen, "unknown"}):
                return "confirmed_match"
            if req_sen is not None and self.category == req_sen and not has_years:
                return "confirmed_match"
            return "unknown_experience"

        if req_sen is not None and self.category == req_sen:
            return "confirmed_match"
        return "unknown_experience"


def classify_posting_seniority_and_experience(
    title: str, snippet: str
) -> PostingSeniorityEvidence:
    """Classify posting seniority and extract explicit experience year bounds with verbatim evidence."""
    clean_title = (title or "").strip()
    clean_desc = (snippet or "").strip()
    combined = f"{clean_title}\n{clean_desc}"

    # Extract explicit experience years first so ambiguous text cues never drop verified years.
    min_y, max_y, exp_evidence = extract_experience_years_from_text(combined)

    category: SeniorityCategory = "unknown"
    sen_evidence = ""

    title_cat, title_match = classify_seniority_label_from_text(clean_title)
    if title_cat is not None:
        category = title_cat
        sen_evidence = title_match
    elif _ROMAN_SENIOR_RE.search(clean_title):
        m = _ROMAN_SENIOR_RE.search(clean_title)
        category = "senior"
        sen_evidence = m.group(0) if m else ""
    elif _ROMAN_MID_RE.search(clean_title):
        m = _ROMAN_MID_RE.search(clean_title)
        category = "mid"
        sen_evidence = m.group(0) if m else ""
    else:
        desc_cats: list[tuple[SeniorityCategory, str]] = []
        matched_spans: list[tuple[int, int]] = []
        for cat, pat in _SENIORITY_TEXT_RULES:
            for m in pat.finditer(clean_desc):
                span = m.span()
                if any(s <= span[0] and span[1] <= e for s, e in matched_spans):
                    continue
                matched_spans.append(span)
                desc_cats.append((cat, m.group(0)))
        distinct_desc = {c for c, _ in desc_cats}
        if len(distinct_desc) == 1:
            category = desc_cats[0][0]
            sen_evidence = desc_cats[0][1]
        elif len(distinct_desc) > 1:
            category = "ambiguous"
            sen_evidence = "; ".join(txt for _, txt in desc_cats[:2])

    ev_parts = [p for p in (sen_evidence, exp_evidence) if p]
    return PostingSeniorityEvidence(
        category=category,
        min_experience_years=min_y,
        max_experience_years=max_y,
        evidence=" | ".join(ev_parts),
    )


def verify_seniority_evidence(
    raw_seniority: str | None,
    min_years: int | None,
    max_years: int | None,
    seniority_evidence: str,
    source_text: str,
) -> tuple[SeniorityCategory, int | None, int | None, str, int]:
    """Validate LLM-extracted seniority & experience years against raw posting text."""
    rejected = 0
    source_norm = re.sub(r"\s+", " ", (source_text or "").lower())
    ev_clean = (seniority_evidence or "").strip()
    ev_norm = re.sub(r"\s+", " ", ev_clean.lower())

    if any(phrase in ev_norm for phrase in _INJECTION_PHRASES):
        return "unknown", None, None, "", 1

    cat: SeniorityCategory = normalize_posting_seniority(raw_seniority)
    if ev_norm and ev_norm not in source_norm:
        ev_clean = ""
        ev_norm = ""

    # Guard against auto-classifying Associate roles as Entry or Junior without marker evidence.
    if cat in {"entry", "junior"} and ev_norm and re.search(r"\bassociate\b", ev_norm):
        if not re.search(r"\b(?:junior|jr\.?|entry|intern|fresher)\b", ev_norm):
            cat = "associate"

    if cat != "unknown":
        pat = _CATEGORY_EVIDENCE_PATTERNS.get(cat)
        if not ev_norm or (pat is not None and not pat.search(ev_norm)):
            cat = "unknown"
            rejected += 1

    valid_min = min_years
    valid_max = max_years
    if valid_min is not None or valid_max is not None:
        exp_matches = [m.group(0) for m in _EXP_YEAR_MENTION_RE.finditer(source_norm)]
        exp_text = " ".join(exp_matches)
        years_ok = bool(exp_matches)
        if years_ok:
            for val in (valid_min, valid_max):
                if val is not None and not re.search(rf"\b{val}\b", exp_text):
                    years_ok = False
                    break
        if not years_ok:
            valid_min = None
            valid_max = None
            rejected += 1
        elif valid_min is not None and valid_max is not None and valid_min > valid_max:
            valid_min, valid_max = valid_max, valid_min

    kept_ev = ev_clean if (cat != "unknown" or valid_min is not None or valid_max is not None) else ""
    return cat, valid_min, valid_max, kept_ev, rejected


def format_requested_scope(parsed_request: HiringRequest | None) -> str:
    """Format concise human-readable seniority/experience scope label."""
    if parsed_request is None:
        return "All experience levels (mixed/unspecified)"
    sen = normalize_requested_seniority(parsed_request.seniority)
    min_y = parsed_request.min_experience_years
    max_y = parsed_request.max_experience_years
    parts: list[str] = []
    if sen:
        parts.append(SENIORITY_DISPLAY_LABELS.get(sen, sen.title()))
    if min_y is not None and max_y is not None:
        parts.append(f"{min_y}-{max_y} years")
    elif min_y is not None:
        parts.append(f"{min_y}+ years")
    elif max_y is not None:
        parts.append(f"up to {max_y} years")
    if not parts:
        return "All experience levels (mixed/unspecified)"
    return " · ".join(parts)


def _is_targeted_seniority_request(parsed_request: HiringRequest | None) -> bool:
    if parsed_request is None:
        return False
    return bool(
        normalize_requested_seniority(parsed_request.seniority)
        or parsed_request.min_experience_years is not None
        or parsed_request.max_experience_years is not None
    )


def _resolve_posting_classification(
    posting: JobPosting,
    extraction: PostingExtraction | None,
):
    det = classify_posting_seniority_and_experience(posting.title, posting.description_snippet)
    if extraction is None:
        return det
    cat = extraction.seniority if extraction.seniority != "unknown" else det.category
    min_y = (
        extraction.min_experience_years
        if extraction.min_experience_years is not None
        else det.min_experience_years
    )
    max_y = (
        extraction.max_experience_years
        if extraction.max_experience_years is not None
        else det.max_experience_years
    )
    ev_txt = extraction.seniority_evidence or det.evidence
    return det.__class__(
        category=cat,
        min_experience_years=min_y,
        max_experience_years=max_y,
        evidence=ev_txt,
    )


def compute_seniority_metrics(
    relevant_postings: list[JobPosting],
    parsed_request: HiringRequest | None,
    batch_analysis: BatchAnalysisSummary | None,
) -> SeniorityMetrics:
    """Compute deterministic seniority distribution and match reconciliation."""
    scope_label = format_requested_scope(parsed_request)
    is_targeted = _is_targeted_seniority_request(parsed_request)
    target_sen = normalize_requested_seniority(parsed_request.seniority) if parsed_request else None
    target_min = parsed_request.min_experience_years if parsed_request else None
    target_max = parsed_request.max_experience_years if parsed_request else None

    posting_map = {p.posting_id: p for p in relevant_postings}
    ext_map: dict[str, PostingExtraction] = {
        e.posting_id: e for e in (batch_analysis.extractions if batch_analysis else [])
    }

    if batch_analysis is not None:
        target_postings = [
            posting_map[pid] for pid in batch_analysis.analyzed_posting_ids if pid in posting_map
        ]
    else:
        target_postings = list(relevant_postings)

    denom = len(target_postings)
    if denom == 0:
        return SeniorityMetrics(
            requested_scope_label=scope_label,
            is_targeted_scope=is_targeted,
            target_seniority=target_sen,
            target_min_years=target_min,
            target_max_years=target_max,
            denominator_count=0,
            has_evidence=False,
            notes=["Zero analyzed postings available to evaluate seniority distribution."],
        )

    buckets: dict[SeniorityCategory, list[str]] = {}
    confirmed = 0
    unknown_cnt = 0
    other_explicit_cnt = 0
    conflicting = 0
    exp_cnt = 0
    mins: list[int] = []
    maxs: list[int] = []

    for p in target_postings:
        ev = _resolve_posting_classification(p, ext_map.get(p.posting_id))
        buckets.setdefault(ev.category, []).append(p.posting_id)
        has_ev_years = ev.min_experience_years is not None or ev.max_experience_years is not None
        if has_ev_years:
            exp_cnt += 1
            if ev.min_experience_years is not None:
                mins.append(ev.min_experience_years)
            if ev.max_experience_years is not None:
                maxs.append(ev.max_experience_years)

        is_unstated = ev.category in {"unknown", "ambiguous"} and not has_ev_years
        if is_unstated:
            unknown_cnt += 1

        status = ev.match_status(parsed_request)
        if status == "confirmed_match":
            confirmed += 1
        elif status == "conflicting":
            conflicting += 1
        elif is_targeted and not is_unstated:
            other_explicit_cnt += 1

    dist = sorted(
        (
            SeniorityBucketCount(
                category=cat,
                label=SENIORITY_DISPLAY_LABELS.get(cat, cat),
                posting_count=len(pids),
                percentage_of_analyzed=round((len(pids) / denom) * 100.0, 1),
                supporting_posting_ids=pids,
            )
            for cat, pids in buckets.items()
        ),
        key=lambda item: (-item.posting_count, item.category),
    )

    notes: list[str] = []
    if is_targeted:
        notes.append(
            f"Targeted scope ({scope_label}): {confirmed}/{denom} posting(s) had confirmed level/experience evidence; "
            f"{other_explicit_cnt} had other explicit non-matching levels and {unknown_cnt} lacked explicit seniority or experience years."
        )
    else:
        explicit_cnt = max(0, denom - unknown_cnt)
        notes.append(
            f"Mixed-level / broad scope: {explicit_cnt}/{denom} posting(s) had explicit seniority/year markers and {unknown_cnt} lacked explicit cues."
        )
    if any(b.category == "unknown" for b in dist):
        notes.append(
            "Unknown / unstated counts reflect truncated <=500-character snippets and generic titles without explicit markers."
        )

    return SeniorityMetrics(
        requested_scope_label=scope_label,
        is_targeted_scope=is_targeted,
        target_seniority=target_sen,
        target_min_years=target_min,
        target_max_years=target_max,
        denominator_count=denom,
        distribution=dist,
        confirmed_match_count=confirmed,
        unknown_experience_count=unknown_cnt,
        other_explicit_level_count=other_explicit_cnt,
        conflicting_count=conflicting,
        experience_range_posting_count=exp_cnt,
        observed_min_experience_years=min(mins) if mins else None,
        observed_max_experience_years=max(maxs) if maxs else None,
        has_evidence=True,
        notes=notes,
    )


def _parse_utc_timestamp(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_demand_metrics(
    relevant_postings: list[JobPosting],
    batch_analysis: BatchAnalysisSummary | None,
    search_attempts: list[SearchAttemptRecord],
    *,
    raw_retrieved_count: int,
    reference_utc: datetime | None = None,
) -> DemandMetrics:
    """Compute demand, employer concentration, and posting recency in pure Python."""
    ref = (reference_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    analyzed_count = len(batch_analysis.analyzed_posting_ids) if batch_analysis else 0
    unique_count = len(relevant_postings)
    coverage_rate = round(analyzed_count / unique_count, 4) if unique_count > 0 else 0.0

    seen_queries: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for att in search_attempts:
        qkey = (att.what.strip().lower(), att.where.strip().lower(), att.country_code, att.max_days_old)
        if qkey not in seen_queries and att.total_reported_count is not None:
            seen_queries[qkey] = {
                "what": att.what,
                "where": att.where,
                "country_code": att.country_code,
                "max_days_old": att.max_days_old,
                "provider_reported_count": att.total_reported_count,
            }

    employer_map: dict[str, tuple[str, list[str]]] = {}
    unknown_employers = 0
    for p in relevant_postings:
        emp = (p.company or "").strip()
        if emp.lower() in _UNKNOWN_EMPLOYER_VALUES:
            unknown_employers += 1
            continue
        key = emp.lower()
        if key not in employer_map:
            employer_map[key] = (emp, [])
        employer_map[key][1].append(p.posting_id)

    top_employers = sorted(
        (
            EmployerCount(employer=display, posting_count=len(pids), posting_ids=pids)
            for display, pids in employer_map.values()
        ),
        key=lambda item: (-item.posting_count, item.employer.lower()),
    )[:10]

    last_7 = 0
    days_8_30 = 0
    over_30 = 0
    valid_dates: list[datetime] = []
    invalid_dates = 0

    for p in relevant_postings:
        dt = _parse_utc_timestamp(p.created_at)
        if dt is None or dt > ref + timedelta(days=1):
            invalid_dates += 1
            continue
        valid_dates.append(dt)
        age_days = max(0.0, (ref - dt).total_seconds() / 86400.0)
        if age_days <= 7.0:
            last_7 += 1
        elif age_days <= 30.0:
            days_8_30 += 1
        else:
            over_30 += 1

    oldest = min(valid_dates).strftime("%Y-%m-%dT%H:%M:%SZ") if valid_dates else None
    newest = max(valid_dates).strftime("%Y-%m-%dT%H:%M:%SZ") if valid_dates else None

    return DemandMetrics(
        provider_reported_counts_by_query=list(seen_queries.values()),
        raw_retrieved_count=raw_retrieved_count,
        unique_relevant_count=unique_count,
        successfully_analyzed_count=analyzed_count,
        analysis_coverage_rate=coverage_rate,
        distinct_known_employers=len(employer_map),
        unknown_employer_count=unknown_employers,
        top_employers=top_employers,
        recency_last_7_days=last_7,
        recency_8_to_30_days=days_8_30,
        recency_over_30_days=over_30,
        valid_date_count=len(valid_dates),
        missing_or_invalid_date_count=invalid_dates,
        oldest_posting_date=oldest,
        newest_posting_date=newest,
        reference_utc=ref.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def _annualization_multiplier(posting: JobPosting) -> float | None:
    """Return multiplier to annualize salary without guessing period from magnitude."""
    period = (posting.salary_period or "").strip().lower()
    text = f"{posting.title} {posting.description_snippet}"
    is_part_time = posting.contract_time == "part_time" or _PART_TIME_RE.search(text) is not None

    # Explicit structured period takes precedence and prevents double-annualization.
    if period in {"annual", "annually", "year", "yearly"}:
        return 1.0
    if period in {"month", "monthly"}:
        return 12.0
    if period in {"hour", "hourly"}:
        return None if is_part_time else float(_FULL_TIME_HOURLY_HOURS)
    if period:
        return None

    # When salary_period is missing, require explicit pay-period phrasing rather than
    # inferring from numeric magnitude.
    if _WEEKLY_DAILY_CUE_RE.search(text):
        return None
    if _HOURLY_CUE_RE.search(text):
        return None if is_part_time else float(_FULL_TIME_HOURLY_HOURS)
    if _MONTHLY_CUE_RE.search(text):
        return 12.0
    if _ANNUAL_CUE_RE.search(text):
        return 1.0
    return None


def compute_compensation_metrics(
    relevant_postings: list[JobPosting],
    parsed_request: HiringRequest | None,
    *,
    batch_analysis: BatchAnalysisSummary | None = None,
) -> CompensationMetrics:
    """Compute annual employer-disclosed compensation statistics in one currency."""
    total = len(relevant_postings)
    is_targeted = _is_targeted_seniority_request(parsed_request)
    scope_desc = format_requested_scope(parsed_request)
    ext_map: dict[str, PostingExtraction] = {
        e.posting_id: e for e in (batch_analysis.extractions if batch_analysis else [])
    }

    confirmed_ids: set[str] | None = None
    excluded_unconfirmed_comp = 0
    if is_targeted:
        confirmed_ids = {
            p.posting_id
            for p in relevant_postings
            if _resolve_posting_classification(p, ext_map.get(p.posting_id)).match_status(parsed_request)
            == "confirmed_match"
        }

    requested_currency = (
        (parsed_request.currency or "").strip().upper() or None
        if parsed_request is not None
        else None
    )
    local_currency = (
        COUNTRY_DEFAULT_CURRENCY.get(parsed_request.country_code or "")
        if parsed_request is not None
        else None
    )
    target_currency = requested_currency or local_currency

    disclosed = 0
    predicted = 0
    unknown_prov = 0
    missing = 0
    invalid = 0
    incompatible = 0
    usable_values: list[float] = []
    supporting_ids: list[str] = []
    seen_currencies: set[str] = set()
    wide_spread_count = 0

    for p in relevant_postings:
        if p.salary_min is None and p.salary_max is None:
            missing += 1
            continue
        if p.salary_prediction_status == "predicted":
            predicted += 1
            continue
        if p.salary_prediction_status != "disclosed":
            unknown_prov += 1
            continue

        disclosed += 1
        if confirmed_ids is not None and p.posting_id not in confirmed_ids:
            excluded_unconfirmed_comp += 1
            continue

        s_min = p.salary_min
        s_max = p.salary_max
        if (s_min is not None and s_min <= 0) or (s_max is not None and s_max <= 0):
            invalid += 1
            continue
        if s_min is not None and s_max is not None and s_min > s_max:
            invalid += 1
            continue

        p_currency = (p.salary_currency or "").strip().upper() or None
        if target_currency and p_currency and p_currency != target_currency:
            incompatible += 1
            seen_currencies.add(p_currency)
            continue
        if not p_currency and target_currency:
            incompatible += 1
            continue

        if s_min is not None and s_max is not None:
            raw_point = (s_min + s_max) / 2.0
            if s_min > 0 and (s_max / s_min) >= 4.0:
                wide_spread_count += 1
        else:
            raw_point = float(s_min if s_min is not None else s_max)  # type: ignore[arg-type]

        mult = _annualization_multiplier(p)
        if mult is None:
            incompatible += 1
            continue

        usable_values.append(round(raw_point * mult, 2))
        supporting_ids.append(p.posting_id)

    usable_count = len(usable_values)
    disclosure_rate = round(disclosed / total, 4) if total > 0 else 0.0
    usable_coverage = round(usable_count / total, 4) if total > 0 else 0.0

    sorted_vals = sorted(usable_values)
    if usable_count == 0:
        median_v = p25_v = p75_v = min_v = max_v = None
    elif usable_count == 1:
        median_v = p25_v = p75_v = min_v = max_v = round(sorted_vals[0], 2)
    else:
        quartiles = statistics.quantiles(sorted_vals, n=4, method="inclusive")
        p25_v = round(quartiles[0], 2)
        median_v = round(statistics.median(sorted_vals), 2)
        p75_v = round(quartiles[2], 2)
        min_v = round(sorted_vals[0], 2)
        max_v = round(sorted_vals[-1], 2)

    if usable_count >= 30 and usable_coverage >= 0.50:
        confidence: ConfidenceLevel = "High"
    elif usable_count >= 10 and usable_coverage >= 0.20:
        confidence = "Medium"
    else:
        confidence = "Low"

    limitations: list[str] = []
    if predicted > 0:
        limitations.append(
            f"Excluded {predicted} predicted salary record(s) from disclosed pay statistics."
        )
    if unknown_prov > 0:
        limitations.append(
            f"Excluded {unknown_prov} salary record(s) with unknown prediction provenance."
        )
    if incompatible > 0:
        extra = (
            f" (observed currencies: {sorted(seen_currencies)})" if seen_currencies else ""
        )
        if requested_currency and seen_currencies and requested_currency not in seen_currencies:
            limitations.append(
                f"No verified currency conversion exists between observed {sorted(seen_currencies)} salaries "
                f"and target currency {requested_currency}; excluded {incompatible} record(s) due to incompatible currency "
                "without relabelling values."
            )
        else:
            limitations.append(
                f"Excluded {incompatible} disclosed salary record(s) due to incompatible currency or unestablished pay period{extra}."
            )
    if usable_count < 5:
        limitations.append(
            f"Salary recommendation withheld: only {usable_count} usable disclosed observation(s) (minimum 5 required)."
        )
    if excluded_unconfirmed_comp > 0 and confirmed_ids is not None:
        limitations.append(
            f"Targeted scope ({scope_desc}): excluded {excluded_unconfirmed_comp} disclosed salary record(s) lacking confirmed seniority/experience match."
        )

    posting_map = {p.posting_id: p for p in relevant_postings}
    comp_level_counts: dict[str, int] = {}
    for pid in supporting_ids:
        if pid in posting_map:
            ev = _resolve_posting_classification(posting_map[pid], ext_map.get(pid))
            lbl = SENIORITY_DISPLAY_LABELS.get(ev.category, ev.category)
            comp_level_counts[lbl] = comp_level_counts.get(lbl, 0) + 1

    if is_targeted and confirmed_ids is not None:
        comp_scope_label = f"Targeted population ({scope_desc})"
        pop_note = (
            f"Compensation reflects {usable_count} usable disclosed observation(s) from "
            f"{len(confirmed_ids)} confirmed {scope_desc} posting(s); {excluded_unconfirmed_comp} unconfirmed-level salary record(s) excluded."
        )
    else:
        comp_scope_label = "Mixed-level observations"
        breakdown_str = ", ".join(f"{k}: {v}" for k, v in sorted(comp_level_counts.items())) or "none"
        pop_note = (
            f"Mixed-level observations across {total} postings ({usable_count} usable disclosed; observed levels: {breakdown_str})."
        )
        if usable_count > 0 and len(comp_level_counts) > 1 or any(
            lbl in comp_level_counts for lbl in ("Senior", "Lead / Management")
        ):
            limitations.append(
                f"Mixed-level salary sample ({breakdown_str}): do not treat this aggregate range as single-level compensation."
            )

    has_cross_outlier = (
        usable_count >= 5
        and min_v is not None
        and max_v is not None
        and median_v is not None
        and min_v > 0
        and median_v > 0
        and ((median_v / min_v) >= 5.0 or (max_v / median_v) >= 5.0)
    )
    if wide_spread_count > 0 or has_cross_outlier:
        reasons: list[str] = []
        if wide_spread_count > 0:
            reasons.append(f"{wide_spread_count} record(s) show >=4x min-max spread")
        if has_cross_outlier:
            reasons.append("wide extreme dispersion (>=5x vs median)")
        limitations.append(
            f"Provider salary quality notice (confidence={confidence}, sample={usable_count}/{total}): "
            f"{'; '.join(reasons)}. Original provider values are preserved without filtering; rely on median and IQR."
        )

    return CompensationMetrics(
        total_relevant_postings=total,
        disclosed_count=disclosed,
        predicted_count=predicted,
        unknown_provenance_count=unknown_prov,
        missing_salary_count=missing,
        invalid_salary_count=invalid,
        incompatible_currency_or_period_count=incompatible,
        usable_disclosed_count=usable_count,
        disclosure_rate=disclosure_rate,
        usable_coverage_rate=usable_coverage,
        target_currency=target_currency,
        median_annual=median_v,
        p25_annual=p25_v,
        p75_annual=p75_v,
        min_annual=min_v,
        max_annual=max_v,
        supporting_posting_ids=supporting_ids,
        salary_recommendation_available=usable_count >= 5,
        confidence=confidence,
        scope_label=comp_scope_label,
        population_note=pop_note,
        limitations=limitations,
    )


def compute_skill_metrics(
    relevant_postings: list[JobPosting],
    batch_analysis: BatchAnalysisSummary | None,
    parsed_request: HiringRequest | None = None,
) -> SkillMetrics:
    """Aggregate normalized skills once per posting using analyzed postings as denominator."""
    total_relevant = len(relevant_postings)
    if batch_analysis is None or not batch_analysis.analyzed_posting_ids:
        return SkillMetrics(
            denominator_analyzed_count=0,
            total_relevant_postings=total_relevant,
            failed_or_missing_postings=total_relevant,
            rejected_unverified_mentions=(
                batch_analysis.rejected_unsupported_skills if batch_analysis else 0
            ),
            confidence="Low",
        )

    is_targeted = _is_targeted_seniority_request(parsed_request)
    posting_map = {p.posting_id: p for p in relevant_postings}
    ext_map = {e.posting_id: e for e in batch_analysis.extractions}
    analyzed_set = set(batch_analysis.analyzed_posting_ids)

    scoped_ids: set[str] | None = None
    if is_targeted:
        scoped_ids = {
            pid
            for pid in analyzed_set
            if pid in posting_map
            and _resolve_posting_classification(posting_map[pid], ext_map.get(pid)).match_status(parsed_request)
            == "confirmed_match"
        }

    target_extractions = (
        [e for e in batch_analysis.extractions if e.posting_id in scoped_ids]
        if scoped_ids is not None
        else list(batch_analysis.extractions)
    )
    denominator = len(scoped_ids) if scoped_ids is not None else len(batch_analysis.analyzed_posting_ids)
    # Group case-insensitively so unaliased skills (e.g. 'Pandas' vs 'pandas') do not split counts.
    skill_postings: dict[str, tuple[str, list[str]]] = {}

    for extraction in target_extractions:
        per_posting_unique: dict[str, str] = {}
        for sk in extraction.skills:
            canon = normalize_skill_name(sk.skill)
            if canon:
                per_posting_unique.setdefault(canon.lower(), canon)
        for key, display in per_posting_unique.items():
            if key not in skill_postings:
                skill_postings[key] = (display, [])
            skill_postings[key][1].append(extraction.posting_id)

    metrics = sorted(
        (
            SkillMetric(
                skill=display,
                posting_count=len(pids),
                percentage_of_analyzed=round((len(pids) / denominator) * 100.0, 1),
                supporting_posting_ids=pids,
            )
            for display, pids in skill_postings.values()
        ),
        key=lambda item: (-item.posting_count, item.skill.lower()),
    )

    coverage_rate = denominator / total_relevant if total_relevant > 0 else 0.0
    desc_lengths = [len(p.description_snippet or "") for p in relevant_postings]
    median_desc_len = statistics.median(desc_lengths) if desc_lengths else 0

    if denominator < 10 or coverage_rate < 0.50:
        confidence: ConfidenceLevel = "Low"
    elif median_desc_len <= 500:
        # Adzuna truncates search snippets at 500 chars; cap skill confidence at Medium.
        confidence = "Medium"
    elif denominator >= 30 and coverage_rate >= 0.80:
        confidence = "High"
    else:
        confidence = "Medium"

    skill_scope_note = ""
    if scoped_ids is not None:
        excluded_sk = len(analyzed_set) - len(scoped_ids)
        skill_scope_note = (
            f"Targeted scope ({format_requested_scope(parsed_request)}): computed across {len(scoped_ids)} confirmed matching posting(s); "
            f"{excluded_sk} unconfirmed/other posting(s) excluded."
        )

    return SkillMetrics(
        denominator_analyzed_count=denominator,
        total_relevant_postings=total_relevant,
        failed_or_missing_postings=max(0, total_relevant - len(analyzed_set)),
        skills=metrics,
        rejected_unverified_mentions=batch_analysis.rejected_unsupported_skills,
        scope_note=skill_scope_note,
        confidence=confidence,
    )


def compute_demand_confidence(demand: DemandMetrics) -> ConfidenceLevel:
    """Deterministic evidence-strength rating for demand metrics."""
    if demand.unique_relevant_count == 0:
        return "Low"
    valid_rate = demand.valid_date_count / demand.unique_relevant_count
    if demand.unique_relevant_count >= 30 and valid_rate >= 0.75:
        return "High"
    if demand.unique_relevant_count >= 10 and valid_rate >= 0.50:
        return "Medium"
    return "Low"


def compute_all_metrics(
    *,
    relevant_postings: list[JobPosting],
    parsed_request: HiringRequest | None,
    batch_analysis: BatchAnalysisSummary | None,
    search_attempts: list[SearchAttemptRecord],
    raw_retrieved_count: int,
    filter_stats: Any | None = None,
    reference_utc: datetime | None = None,
) -> ComputedMetrics:
    """Compute complete demand, compensation, skill metrics and documented limitations."""
    demand = compute_demand_metrics(
        relevant_postings,
        batch_analysis,
        search_attempts,
        raw_retrieved_count=raw_retrieved_count,
        reference_utc=reference_utc,
    )
    seniority = compute_seniority_metrics(relevant_postings, parsed_request, batch_analysis)
    compensation = compute_compensation_metrics(
        relevant_postings, parsed_request, batch_analysis=batch_analysis
    )
    skills = compute_skill_metrics(relevant_postings, batch_analysis, parsed_request=parsed_request)
    demand_conf = compute_demand_confidence(demand)

    limitations: list[str] = list(compensation.limitations)
    limitations.extend(seniority.notes)
    if _is_targeted_seniority_request(parsed_request):
        if filter_stats is not None:
            prefilter_conf = int(getattr(filter_stats, "confirmed_experience_count", 0) or 0)
            if seniority.confirmed_match_count < prefilter_conf:
                limitations.append(
                    f"Batch verification reduced confirmed experience matches from {prefilter_conf} "
                    f"to {seniority.confirmed_match_count}; remaining records lacked verifiable evidence."
                )
        if seniority.confirmed_match_count == 0 and seniority.denominator_count > 0:
            if not compensation.salary_recommendation_available:
                limitations.append(
                    f"Zero analyzed postings contained confirmed seniority or experience-year markers for {seniority.requested_scope_label}; "
                    "targeted skill and salary recommendations are withheld rather than mixed with unlabelled postings."
                )
            else:
                limitations.append(
                    f"Zero analyzed postings contained confirmed seniority or experience-year markers for {seniority.requested_scope_label}; "
                    "targeted skill recommendations are withheld rather than mixed with unlabelled postings."
                )
    if relevant_postings:
        desc_lens = [len(p.description_snippet or "") for p in relevant_postings]
        if statistics.median(desc_lens) <= 500:
            limitations.append(
                "Job descriptions are limited to <=500-character provider snippets; unmentioned skills may appear later in full job ads."
            )
    if skills.failed_or_missing_postings > 0:
        denom_label = (
            "confirmed analyzed postings"
            if _is_targeted_seniority_request(parsed_request)
            else "analyzed postings"
        )
        limitations.append(
            f"{skills.failed_or_missing_postings} relevant posting(s) were not successfully analyzed; "
            f"skill percentages use {skills.denominator_analyzed_count} {denom_label} as denominator."
        )
    limitations.append(
        "Job postings reflect retrieved employer demand sample only, not total market volume, candidate supply, or actual time-to-hire."
    )

    return ComputedMetrics(
        demand=demand,
        compensation=compensation,
        skills=skills,
        seniority=seniority,
        demand_confidence=demand_conf,
        overall_limitations=limitations,
    )
