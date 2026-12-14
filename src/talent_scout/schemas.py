"""Pydantic domain schemas and deterministic normalizers."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SUPPORTED_ADZUNA_COUNTRIES = frozenset(
    {
        "at",
        "au",
        "be",
        "br",
        "ca",
        "ch",
        "de",
        "es",
        "fr",
        "gb",
        "in",
        "it",
        "mx",
        "nl",
        "nz",
        "pl",
        "ru",
        "sg",
        "us",
        "za",
    }
)

_COUNTRY_ALIASES = {
    "india": "in",
    "in": "in",
    "united states": "us",
    "united states of america": "us",
    "usa": "us",
    "u.s.": "us",
    "u.s.a.": "us",
    "us": "us",
    "uk": "gb",
    "united kingdom": "gb",
    "great britain": "gb",
    "gb": "gb",
    "canada": "ca",
    "ca": "ca",
    "australia": "au",
    "au": "au",
    "singapore": "sg",
    "sg": "sg",
    "germany": "de",
    "de": "de",
}

COUNTRY_DEFAULT_CURRENCY = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "ru": "RUB",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}


def normalize_country_code(value: str) -> str:
    """Normalize country names or codes to lowercase 2-letter Adzuna codes."""
    cleaned = (value or "").strip().lower()
    mapped = _COUNTRY_ALIASES.get(cleaned, cleaned)
    if mapped not in SUPPORTED_ADZUNA_COUNTRIES:
        raise ValueError(f"Unsupported country code: {value!r}")
    return mapped


def normalize_prediction_flag(
    value: Any,
) -> tuple[str | int | bool | None, Literal["disclosed", "predicted", "unknown"]]:
    """Classify provider salary prediction flag without treating unknowns as disclosed."""
    if value is None:
        return None, "unknown"
    if isinstance(value, bool):
        return value, ("predicted" if value else "disclosed")
    if isinstance(value, int):
        if value == 0:
            return value, "disclosed"
        if value == 1:
            return value, "predicted"
        return value, "unknown"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"0", "false", "no"}:
            return value, "disclosed"
        if norm in {"1", "true", "yes"}:
            return value, "predicted"
        return value, "unknown"
    return str(value), "unknown"


_CURRENCY_ALIASES = {
    "$": "USD",
    "usd": "USD",
    "us$": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "inr": "INR",
    "rs": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "₹": "INR",
    "gbp": "GBP",
    "£": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "eur": "EUR",
    "€": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "cad": "CAD",
    "aud": "AUD",
    "sgd": "SGD",
    "chf": "CHF",
    "brl": "BRL",
    "mxn": "MXN",
    "nzd": "NZD",
    "pln": "PLN",
    "rub": "RUB",
    "zar": "ZAR",
}

SUPPORTED_PREFERENCE_CURRENCIES = frozenset(COUNTRY_DEFAULT_CURRENCY.values()) | frozenset(
    {"AED", "CNY", "DKK", "HKD", "JPY", "KRW", "NOK", "SEK"}
)

_CANONICAL_PREFERENCE_SENIORITIES = frozenset(
    {
        "internship",
        "fresher",
        "entry",
        "junior",
        "associate",
        "mid",
        "senior",
        "lead_management",
    }
)


def normalize_currency_code(value: str | None, *, strict: bool = False) -> str | None:
    """Normalize currency symbols/names to 3-letter codes, rejecting unknowns when strict."""
    if value is None:
        return None
    trimmed = value.strip()
    if not trimmed:
        return None
    mapped = _CURRENCY_ALIASES.get(trimmed.lower(), trimmed.upper())
    if strict:
        if not re.fullmatch(r"[A-Z]{3}", mapped) or mapped not in SUPPORTED_PREFERENCE_CURRENCIES:
            raise ValueError(f"Unsupported currency code: {value!r}")
    return mapped


class UserPreferences(BaseModel):
    """Validated user hiring preferences stored across threads in LangGraph InMemoryStore."""

    model_config = ConfigDict(extra="forbid")

    preferred_currency: str | None = Field(
        default=None, description="Preferred ISO currency code (no automatic conversion)."
    )
    seniority: str | None = Field(default=None, description="Preferred seniority category.")
    min_experience_years: int | None = Field(default=None, ge=0, le=50)
    max_experience_years: int | None = Field(default=None, ge=0, le=50)
    work_mode: Literal["remote", "hybrid", "onsite"] | None = Field(
        default=None, description="Preferred remote, hybrid, or onsite arrangement."
    )
    default_timeframe_days: int | None = Field(default=None, ge=1, le=365)

    @field_validator("preferred_currency")
    @classmethod
    def _validate_currency(cls, v: str | None) -> str | None:
        return normalize_currency_code(v, strict=True)

    @field_validator("seniority")
    @classmethod
    def _validate_seniority(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        norm = normalize_requested_seniority(v)
        if norm is None:
            # Explicit "All" / empty clears seniority; explicit invalid text rejects.
            cleaned = " ".join(v.strip().lower().split())
            if cleaned in _ALL_LEVEL_VALUES:
                return None
            raise ValueError(f"Unsupported seniority preference: {v!r}")
        if norm not in _CANONICAL_PREFERENCE_SENIORITIES:
            raise ValueError(f"Unsupported seniority preference: {v!r}")
        return norm

    @model_validator(mode="after")
    def _validate_experience_order(self) -> "UserPreferences":
        if (
            self.min_experience_years is not None
            and self.max_experience_years is not None
            and self.min_experience_years > self.max_experience_years
        ):
            raise ValueError(
                f"min_experience_years ({self.min_experience_years}) cannot exceed "
                f"max_experience_years ({self.max_experience_years})."
            )
        return self


class HiringRequest(BaseModel):
    """Structured representation of a hiring manager's request."""

    role: str | None = Field(default=None, description="Specific target job role.")
    discipline: str | None = Field(
        default=None, description="Engineering or functional discipline if distinct from role."
    )
    location: str | None = Field(default=None, description="City, metro, or region.")
    country_code: str | None = Field(
        default=None, description="Lowercase 2-letter Adzuna country code."
    )
    seniority: str | None = Field(default=None, description="Requested seniority category.")
    min_experience_years: int | None = Field(default=None, ge=0, le=50)
    max_experience_years: int | None = Field(default=None, ge=0, le=50)
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    currency: str | None = Field(default=None, description="Preferred currency code.")
    timeframe_days: int = Field(default=30, ge=1, le=365)

    @field_validator("seniority")
    @classmethod
    def _validate_seniority(cls, v: str | None) -> str | None:
        return normalize_requested_seniority(v)

    @model_validator(mode="after")
    def _ensure_ordered_experience(self) -> "HiringRequest":
        if (
            self.min_experience_years is not None
            and self.max_experience_years is not None
            and self.min_experience_years > self.max_experience_years
        ):
            self.min_experience_years, self.max_experience_years = (
                self.max_experience_years,
                self.min_experience_years,
            )
        return self

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        return normalize_country_code(v)

    @field_validator("currency")
    @classmethod
    def _normalize_currency(cls, v: str | None) -> str | None:
        return normalize_currency_code(v, strict=False)


class IntakeAssessment(BaseModel):
    """Structured output produced by intake_and_assess."""

    is_clear: bool = Field(
        description="True only when role discipline and target geography are sufficiently specific."
    )
    parsed_request: HiringRequest
    clarification_questions: list[str] = Field(default_factory=list, max_length=3)
    ambiguity_reasons: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Validated search parameters for a search round."""

    primary_role: str = Field(min_length=1)
    title_variants: list[str] = Field(min_length=1)
    country_code: str = Field(min_length=2)
    location: str = Field(min_length=1)
    seniority: str | None = None
    min_experience_years: int | None = Field(default=None, ge=0, le=50)
    max_experience_years: int | None = Field(default=None, ge=0, le=50)
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=50, ge=1)
    rationale: str = ""

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)


class SearchPlanEdits(BaseModel):
    """Strict allowlist of editable SearchPlan parameters during plan approval."""

    model_config = ConfigDict(extra="forbid")

    primary_role: str | None = Field(default=None, min_length=1)
    title_variants: list[str] | None = Field(default=None, min_length=1)
    location: str | None = Field(default=None, min_length=1)
    country_code: str | None = None
    max_days_old: int | None = Field(default=None, ge=1, le=365)
    target_postings: int | None = Field(default=None, ge=1)


class JobSearchInput(BaseModel):
    """Provider-independent input schema for the search_jobs LangChain @tool."""

    what: str = Field(min_length=1, description="Job title or role keywords.")
    where: str = Field(min_length=1, description="City, state, or geographic area.")
    country_code: str = Field(
        min_length=2,
        description="2-letter country code such as 'in' or 'us'.",
    )
    page: int = Field(default=1, ge=1, description="1-indexed pagination page (Adzuna) or start page.")
    results_per_page: int = Field(
        default=50, ge=1, le=50, description="Results per page (Adzuna caps at 50)."
    )
    max_days_old: int = Field(
        default=30, ge=1, le=365, description="Maximum posting age in days."
    )

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)


class AdzunaSearchInput(JobSearchInput):
    """Backward-compatible Adzuna tool input schema alias."""


class JobPosting(BaseModel):
    """Normalized provider job posting stored directly in graph state."""

    posting_id: str
    source: Literal["adzuna", "jsearch"] = "adzuna"
    title: str
    company: str | None = None
    location_display: str = ""
    location_area: list[str] = Field(default_factory=list)
    country_code: str
    redirect_url: str = ""
    adref: str | None = None
    created_at: str | None = None
    description_snippet: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted_raw: str | int | bool | None = None
    salary_prediction_status: Literal["disclosed", "predicted", "unknown"] = "unknown"
    salary_currency: str | None = None
    salary_period: str | None = None
    contract_time: str | None = None
    contract_type: str | None = None
    is_remote: bool | None = None
    required_experience_months: int | None = None
    no_experience_required: bool | None = None
    experience_mentioned: bool | None = None
    publisher: str | None = None
    is_direct_apply: bool | None = None

    @field_validator("country_code")
    @classmethod
    def _validate_country_code(cls, v: str) -> str:
        return normalize_country_code(v)


class SearchAttemptRecord(BaseModel):
    """Audit record of one executed or rejected provider search request."""

    round_index: int
    provider: Literal["adzuna", "jsearch"] = "adzuna"
    what: str
    where: str
    country_code: str
    page: int
    results_per_page: int
    max_days_old: int
    num_pages: int = 1
    cursor_used: str | None = None
    next_cursor: str | None = None
    http_attempts_charged: int = 0
    credits_reserved: int = 0
    credits_billed: int | None = None
    credits_unverified: bool = False
    raw_returned: int = 0
    total_reported_count: int | None = None
    status_code: int | None = None
    error: str | None = None


class FilterStats(BaseModel):
    """Cumulative filtering and deduplication counters."""

    raw_count: int = 0
    duplicate_count: int = 0
    irrelevant_count: int = 0
    relevant_count: int = 0
    confirmed_experience_count: int = 0
    unknown_experience_count: int = 0
    conflicting_experience_count: int = 0
    other_explicit_experience_count: int = 0
    cross_provider_duplicate_count: int = 0
    relevant_counts_by_provider: dict[str, int] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Phase 1 retrieval summary retained on state alongside Phase 2 market brief."""

    status: Literal[
        "completed",
        "limited_evidence",
        "incomplete_request",
        "provider_error",
        "cancelled",
    ]
    parsed_request: HiringRequest | None = None
    clarification_history: list[dict[str, str]] = Field(default_factory=list)
    relevant_postings: list[JobPosting] = Field(default_factory=list)
    filter_stats: FilterStats = Field(default_factory=FilterStats)
    search_attempts: list[SearchAttemptRecord] = Field(default_factory=list)
    http_requests_used: int = 0
    providers_used: list[str] = Field(default_factory=list)
    fallback_triggered: bool = False
    fallback_trigger_reason: str | None = None
    http_requests_by_provider: dict[str, int] = Field(default_factory=dict)
    jsearch_credits_reserved: int = 0
    jsearch_credits_billed: int | None = None
    jsearch_credits_unverified: bool = False
    stop_reason: str
    run_notes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]
SeniorityCategory = Literal[
    "internship",
    "fresher",
    "entry",
    "junior",
    "associate",
    "mid",
    "senior",
    "lead_management",
    "ambiguous",
    "unknown",
]

SENIORITY_DISPLAY_LABELS: dict[str, str] = {
    "internship": "Internship",
    "fresher": "Fresher",
    "entry": "Entry-level",
    "junior": "Junior",
    "associate": "Associate",
    "mid": "Mid-level",
    "senior": "Senior",
    "lead_management": "Lead / Management",
    "ambiguous": "Ambiguous / mixed",
    "unknown": "Unknown / unstated",
}

_SENIORITY_NORMALIZATION_MAP: dict[str, str] = {
    "intern": "internship",
    "internship": "internship",
    "fresher": "fresher",
    "freshers": "fresher",
    "entry": "entry",
    "entry level": "entry",
    "entry-level": "entry",
    "trainee": "entry",
    "graduate": "entry",
    "junior": "junior",
    "jr": "junior",
    "jr.": "junior",
    "associate": "associate",
    "assoc": "associate",
    "assoc.": "associate",
    "mid": "mid",
    "mid level": "mid",
    "mid-level": "mid",
    "midlevel": "mid",
    "intermediate": "mid",
    "senior": "senior",
    "sr": "senior",
    "sr.": "senior",
    "staff": "senior",
    "principal": "senior",
    "lead": "lead_management",
    "management": "lead_management",
    "manager": "lead_management",
    "senior manager": "lead_management",
    "sr manager": "lead_management",
    "sr. manager": "lead_management",
    "senior management": "lead_management",
    "team lead": "lead_management",
    "lead / management": "lead_management",
    "lead/management": "lead_management",
    "lead or management": "lead_management",
    "head": "lead_management",
    "director": "lead_management",
    "ambiguous": "ambiguous",
    "mixed": "ambiguous",
    "unknown": "unknown",
    "unspecified": "unknown",
}

_ALL_LEVEL_VALUES = frozenset(
    {"", "all", "all levels", "all experience levels", "any", "unspecified", "none", "null"}
)
_VALID_POSTING_SENIORITY = frozenset(SENIORITY_DISPLAY_LABELS.keys())


def normalize_requested_seniority(value: str | None) -> str | None:
    """Normalize explicit user seniority labels while keeping Associate separate from Entry/Junior."""
    if value is None:
        return None
    cleaned = " ".join(value.strip().lower().split())
    if cleaned in _ALL_LEVEL_VALUES:
        return None
    if re.search(r"\b\d+\s*(?:[-–—]|to|\+)?\s*(?:\d+\s*)?(?:years?|yrs?)\b", cleaned):
        return None
    mapped = _SENIORITY_NORMALIZATION_MAP.get(cleaned)
    if mapped in {"unknown", "ambiguous"}:
        return None
    return mapped or cleaned


def normalize_posting_seniority(value: str | None) -> SeniorityCategory:
    """Normalize extracted posting seniority to a canonical SeniorityCategory."""
    if not value:
        return "unknown"
    cleaned = " ".join(value.strip().lower().split())
    mapped = _SENIORITY_NORMALIZATION_MAP.get(cleaned, cleaned)
    if mapped in _VALID_POSTING_SENIORITY:
        return mapped  # type: ignore[return-value]
    return "unknown"


class ExtractedSkill(BaseModel):
    """One skill mention extracted from untrusted job text with verbatim evidence."""

    skill: str = Field(min_length=1)
    evidence_snippet: str = Field(
        default="",
        description="Short verbatim quote from the posting title or description supporting this skill.",
    )


class PostingExtraction(BaseModel):
    """Structured extraction output for a single job posting."""

    posting_id: str = Field(min_length=1)
    skills: list[ExtractedSkill] = Field(default_factory=list)
    role_focus: str | None = None
    work_mode_mentioned: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    seniority: SeniorityCategory = "unknown"
    min_experience_years: int | None = Field(default=None, ge=0, le=50)
    max_experience_years: int | None = Field(default=None, ge=0, le=50)
    seniority_evidence: str = Field(
        default="",
        description="Short verbatim quote from title or description supporting seniority or years of experience.",
    )

    @field_validator("seniority", mode="before")
    @classmethod
    def _coerce_seniority(cls, v: Any) -> str:
        return normalize_posting_seniority(str(v) if v is not None else None)

    @model_validator(mode="after")
    def _ensure_ordered_years(self) -> "PostingExtraction":
        if (
            self.min_experience_years is not None
            and self.max_experience_years is not None
            and self.min_experience_years > self.max_experience_years
        ):
            self.min_experience_years, self.max_experience_years = (
                self.max_experience_years,
                self.min_experience_years,
            )
        return self


class BatchExtractionResult(BaseModel):
    """Batch structured extraction schema returned by Gemini."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class BatchExecutionSummary(BaseModel):
    """Audit status of one extraction batch."""

    batch_index: int
    posting_ids: list[str]
    posting_count: int = 0
    status: Literal["succeeded", "failed", "partial"]
    analyzed_count: int = 0
    rejected_unknown_ids: list[str] = Field(default_factory=list)
    duplicate_ids: list[str] = Field(default_factory=list)
    rejected_unsupported_skills: int = 0
    rejected_unverified_seniority: int = 0
    estimated_input_tokens: int = 0
    actual_input_tokens: int | None = None
    actual_output_tokens: int | None = None
    duration_seconds: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    llm_calls: int = 0
    retries: int = 0
    context_limit_failures: int = 0
    rate_limit_failures: int = 0
    oversized_posting_ids: list[str] = Field(default_factory=list)
    truncated_posting_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class BatchWorkerResult(BaseModel):
    """Typed Send worker output merged deterministically after fan-in."""

    batch_index: int
    extractions: list[PostingExtraction] = Field(default_factory=list)
    analyzed_posting_ids: list[str] = Field(default_factory=list)
    failed_posting_ids: list[str] = Field(default_factory=list)
    missing_posting_ids: list[str] = Field(default_factory=list)
    summary: BatchExecutionSummary
    error: str | None = None


class BatchAnalysisSummary(BaseModel):
    """Aggregated validated extraction output across all extraction batches."""

    extractions: list[PostingExtraction] = Field(default_factory=list)
    analyzed_posting_ids: list[str] = Field(default_factory=list)
    failed_posting_ids: list[str] = Field(default_factory=list)
    missing_posting_ids: list[str] = Field(default_factory=list)
    batch_summaries: list[BatchExecutionSummary] = Field(default_factory=list)
    total_postings: int = 0
    coverage_rate: float = 0.0
    rejected_unsupported_skills: int = 0
    rejected_unverified_seniority: int = 0
    execution_mode: Literal["sequential", "parallel_async_send"] = "sequential"
    token_count_method: str = "conservative_char_estimate_with_15pct_margin"
    max_batch_input_tokens: int = 12000
    configured_max_concurrency: int = 1
    max_observed_concurrency: int = 1
    total_estimated_input_tokens: int = 0
    total_actual_input_tokens: int | None = None
    total_actual_output_tokens: int | None = None
    total_duration_seconds: float = 0.0
    total_llm_calls: int = 0
    total_retries: int = 0
    context_limit_failures: int = 0
    rate_limit_failures: int = 0
    oversized_posting_ids: list[str] = Field(default_factory=list)
    truncated_posting_ids: list[str] = Field(default_factory=list)


class EmployerCount(BaseModel):
    """Posting count and supporting IDs for one known employer."""

    employer: str
    posting_count: int
    posting_ids: list[str] = Field(default_factory=list)


class DemandMetrics(BaseModel):
    """Pure Python demand and recency metrics."""

    provider_reported_counts_by_query: list[dict[str, Any]] = Field(default_factory=list)
    raw_retrieved_count: int = 0
    unique_relevant_count: int = 0
    successfully_analyzed_count: int = 0
    analysis_coverage_rate: float = 0.0
    distinct_known_employers: int = 0
    unknown_employer_count: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    recency_last_7_days: int = 0
    recency_8_to_30_days: int = 0
    recency_over_30_days: int = 0
    valid_date_count: int = 0
    missing_or_invalid_date_count: int = 0
    oldest_posting_date: str | None = None
    newest_posting_date: str | None = None
    reference_utc: str


class CompensationMetrics(BaseModel):
    """Pure Python compensation metrics strictly excluding predicted/unknown provenance."""

    total_relevant_postings: int = 0
    disclosed_count: int = 0
    predicted_count: int = 0
    unknown_provenance_count: int = 0
    missing_salary_count: int = 0
    invalid_salary_count: int = 0
    incompatible_currency_or_period_count: int = 0
    usable_disclosed_count: int = 0
    disclosure_rate: float = 0.0
    usable_coverage_rate: float = 0.0
    target_currency: str | None = None
    target_period: Literal["annual"] = "annual"
    median_annual: float | None = None
    p25_annual: float | None = None
    p75_annual: float | None = None
    min_annual: float | None = None
    max_annual: float | None = None
    percentile_method: str = "inclusive_linear_interpolation"
    range_aggregation_method: str = "midpoint_of_min_max_and_single_endpoint_as_point"
    hourly_annualization_hours: int = 2080
    supporting_posting_ids: list[str] = Field(default_factory=list)
    salary_recommendation_available: bool = False
    confidence: ConfidenceLevel = "Low"
    scope_label: str = "Mixed-level observations"
    population_note: str = ""
    limitations: list[str] = Field(default_factory=list)


class SkillMetric(BaseModel):
    """One normalized skill counted once per successfully analyzed posting."""

    skill: str
    posting_count: int
    percentage_of_analyzed: float
    supporting_posting_ids: list[str] = Field(default_factory=list)


class SkillMetrics(BaseModel):
    """Skill demand breakdown using successfully analyzed postings as denominator."""

    denominator_analyzed_count: int = 0
    total_relevant_postings: int = 0
    failed_or_missing_postings: int = 0
    skills: list[SkillMetric] = Field(default_factory=list)
    rejected_unverified_mentions: int = 0
    scope_note: str = ""
    confidence: ConfidenceLevel = "Low"


class SeniorityBucketCount(BaseModel):
    """Verified count and posting IDs for one observed seniority category."""

    category: SeniorityCategory
    label: str
    posting_count: int = Field(ge=0)
    percentage_of_analyzed: float = Field(ge=0.0)
    supporting_posting_ids: list[str] = Field(default_factory=list)


class SeniorityMetrics(BaseModel):
    """Deterministic seniority & experience distribution using analyzed postings as denominator."""

    requested_scope_label: str = "All experience levels (mixed/unspecified)"
    is_targeted_scope: bool = False
    target_seniority: str | None = None
    target_min_years: int | None = None
    target_max_years: int | None = None
    denominator_count: int = Field(default=0, ge=0)
    distribution: list[SeniorityBucketCount] = Field(default_factory=list)
    confirmed_match_count: int = Field(default=0, ge=0)
    unknown_experience_count: int = Field(default=0, ge=0)
    other_explicit_level_count: int = Field(default=0, ge=0)
    conflicting_count: int = Field(default=0, ge=0)
    experience_range_posting_count: int = Field(default=0, ge=0)
    observed_min_experience_years: int | None = None
    observed_max_experience_years: int | None = None
    has_evidence: bool = True
    notes: list[str] = Field(default_factory=list)


class ComputedMetrics(BaseModel):
    """Combined deterministic Phase 2 analytics artifact."""

    demand: DemandMetrics
    compensation: CompensationMetrics
    skills: SkillMetrics
    seniority: SeniorityMetrics | None = None
    demand_confidence: ConfidenceLevel = "Low"
    overall_limitations: list[str] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """Evidence-backed market insight."""

    category: Literal["demand", "compensation", "skills", "seniority", "coverage"]
    finding: str
    confidence: ConfidenceLevel
    evidence_count: int = Field(ge=0)
    denominator: int | None = Field(
        default=None,
        ge=0,
        description=(
            "For compensation, ALWAYS set to compensation.total_relevant_postings (NOT usable_disclosed_count); "
            "for skills, use skills.denominator_analyzed_count; for seniority, use seniority.denominator_count; for demand, use unique_relevant_count."
        ),
    )
    supporting_posting_ids: list[str] = Field(default_factory=list)
    metric_identity: str | None = None
    limitations: list[str] = Field(default_factory=list)


class BriefRecommendations(BaseModel):
    """Actionable recruiting recommendations backed by evidence."""

    suggested_job_title: str
    salary_band: str
    top_skills: list[str] = Field(default_factory=list)


class BriefRunNotes(BaseModel):
    """Transparent execution metadata, assumptions, and provider attribution."""

    original_request: str
    clarification_history: list[dict[str, str]] = Field(default_factory=list)
    search_attempts: list[SearchAttemptRecord] = Field(default_factory=list)
    raw_retrieved_count: int = 0
    unique_relevant_count: int = 0
    successfully_analyzed_count: int = 0
    http_requests_used: int = 0
    actual_http_requests: int = 0
    simulated_http_requests: int = 0
    retrieval_status: str = ""
    stop_reason: str = ""
    budget_limited: bool = False
    salary_coverage_summary: str = ""
    assumptions: list[str] = Field(default_factory=list)
    errors_and_limitations: list[str] = Field(default_factory=list)
    requested_scope: str = "All experience levels (mixed/unspecified)"
    report_generation_mode: Literal["accepted_llm_draft", "deterministic_fallback", "unknown"] = "unknown"
    report_fallback_reason: str | None = None
    providers_used: list[str] = Field(default_factory=list)
    fallback_triggered: bool = False
    fallback_trigger_reason: str | None = None
    http_requests_by_provider: dict[str, int] = Field(default_factory=dict)
    jsearch_credits_reserved: int = 0
    jsearch_credits_billed: int | None = None
    jsearch_credits_unverified: bool = False
    relevant_counts_by_provider: dict[str, int] = Field(default_factory=dict)
    cross_provider_duplicate_count: int = 0
    confirmed_experience_count: int = 0
    unknown_experience_count: int = 0
    conflicting_experience_count: int = 0
    provider_attribution: str = (
        "Job data provided by Adzuna (https://www.adzuna.com). "
        "Predicted salary estimates powered by Adzuna Jobsworth where flagged."
    )
    remembered_preferences_applied: list[str] = Field(default_factory=list)
    preference_precedence_notes: list[str] = Field(default_factory=list)
    batch_execution_mode: str = ""
    batch_count: int = 0
    max_observed_concurrency: int = 0
    estimated_batch_input_tokens: int = 0
    actual_batch_input_tokens: int | None = None
    actual_batch_output_tokens: int | None = None
    batch_llm_calls: int = 0
    batch_retries: int = 0
    batch_context_limit_failures: int = 0
    batch_rate_limit_failures: int = 0
    is_synthetic_fixture: bool = False


class BriefDraft(BaseModel):
    """Structured narrative draft generated by Gemini from verified metrics."""

    summary: str
    insights: list[MarketInsight] = Field(default_factory=list)
    suggested_job_title: str
    salary_band_note: str
    top_skills: list[str] = Field(default_factory=list)
    hiring_outlook: HiringOutlook
    outlook_reason: str


class MarketBrief(BaseModel):
    """Validated final market brief exported as both JSON and Markdown."""

    summary: str
    insights: list[MarketInsight] = Field(default_factory=list)
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str
    outlook_is_provisional: bool = False
    demand_metrics: DemandMetrics
    compensation_metrics: CompensationMetrics
    skill_metrics: SkillMetrics
    seniority_metrics: SeniorityMetrics | None = None
    run_notes: BriefRunNotes
    source_urls: list[dict[str, str]] = Field(default_factory=list)
