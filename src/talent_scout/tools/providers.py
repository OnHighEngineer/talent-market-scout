"""Minimal jobs provider abstraction and unified model-facing search tool."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool

from talent_scout.schemas import AdzunaSearchInput, HiringRequest, JobPosting, JobSearchInput, SearchPlan
from talent_scout.tools.adzuna import AdzunaClient, HttpBudgetExceededError, HttpBudgetTracker
from talent_scout.tools.jsearch import JSearchClient, JSearchCreditTracker


@dataclass
class ProviderResponseBundle:
    """Provider-agnostic normalized search call result."""

    provider: Literal["adzuna", "jsearch"]
    postings: list[JobPosting] = field(default_factory=list)
    total_reported_count: int | None = None
    http_attempts_used: int = 0
    num_pages: int = 1
    cursor_used: str | None = None
    next_cursor: str | None = None
    credits_reserved: int = 0
    credits_billed: int | None = None
    credits_unverified: bool = False
    status_code: int | None = None
    error: str | None = None
    fatal_auth_error: bool = False


class AdzunaProvider:
    """Thin adapter around AdzunaClient conforming to unified ProviderResponseBundle."""

    name: Literal["adzuna"] = "adzuna"

    def __init__(self, client: AdzunaClient) -> None:
        self.client = client

    def search(
        self,
        search_input: JobSearchInput,
        *,
        global_budget: HttpBudgetTracker,
        provider_budget: HttpBudgetTracker,
        **_: Any,
    ) -> ProviderResponseBundle:
        # Atomically enforce global (including shared server cap) and provider budgets before each HTTP attempt.
        class _PairedHttpBudget:
            def remaining(self) -> int:
                return min(global_budget.remaining(), provider_budget.remaining())

            def consume(self) -> int:
                if provider_budget.remaining() <= 0:
                    raise HttpBudgetExceededError(
                        f"Provider HTTP budget exhausted ({provider_budget.used}/{provider_budget.max_requests})."
                    )
                global_budget.consume()
                provider_budget.consume()
                return global_budget.used

        paired = _PairedHttpBudget()
        adz_in = AdzunaSearchInput(
            what=search_input.what,
            where=search_input.where,
            country_code=search_input.country_code,
            page=search_input.page,
            results_per_page=search_input.results_per_page,
            max_days_old=search_input.max_days_old,
        )
        res = self.client.search(adz_in, budget=paired)  # type: ignore[arg-type]
        return ProviderResponseBundle(
            provider="adzuna",
            postings=res.postings,
            total_reported_count=res.total_reported_count,
            http_attempts_used=res.http_attempts_used,
            num_pages=1,
            status_code=res.status_code,
            error=res.error,
            fatal_auth_error=res.fatal_auth_error,
        )


class JSearchProvider:
    """Thin adapter around JSearchClient returning unified ProviderResponseBundle."""

    name: Literal["jsearch"] = "jsearch"

    def __init__(self, client: JSearchClient) -> None:
        self.client = client

    def search(
        self,
        search_input: JobSearchInput,
        *,
        global_budget: HttpBudgetTracker,
        provider_budget: HttpBudgetTracker,
        credit_tracker: JSearchCreditTracker,
        plan: SearchPlan | None = None,
        parsed_request: HiringRequest | None = None,
        num_pages: int = 5,
        cursor: str | None = None,
    ) -> ProviderResponseBundle:
        res = self.client.search(
            search_input,
            plan=plan,
            parsed_request=parsed_request,
            global_budget=global_budget,
            provider_budget=provider_budget,
            credit_tracker=credit_tracker,
            num_pages=num_pages,
            cursor=cursor,
        )
        return ProviderResponseBundle(
            provider="jsearch",
            postings=res.postings,
            total_reported_count=res.total_reported_count,
            http_attempts_used=res.http_attempts_used,
            num_pages=res.num_pages,
            cursor_used=res.cursor_used,
            next_cursor=res.next_cursor,
            credits_reserved=res.credits_reserved,
            credits_billed=res.credits_billed,
            credits_unverified=res.credits_unverified,
            status_code=res.status_code,
            error=res.error,
            fatal_auth_error=res.fatal_auth_error,
        )


def make_jobs_search_tool(
    *,
    active_provider: Literal["adzuna", "jsearch"],
    adzuna_provider: AdzunaProvider,
    jsearch_provider: JSearchProvider | None,
    global_budget: HttpBudgetTracker,
    adzuna_budget: HttpBudgetTracker,
    jsearch_budget: HttpBudgetTracker,
    credit_tracker: JSearchCreditTracker,
    plan: SearchPlan,
    parsed_request: HiringRequest,
    jsearch_num_pages: int,
    jsearch_cursor: str | None,
    collector: list[JobPosting],
    attempt_log: list[dict[str, Any]],
) -> BaseTool:
    """Create one provider-independent LangChain @tool whose concrete backend is deterministically routed."""

    @tool("search_jobs", args_schema=JobSearchInput)
    def search_jobs(
        what: str,
        where: str,
        country_code: str,
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int = 30,
    ) -> str:
        """Search job postings across configured providers using validated role, geography, and date bounds."""
        validated = JobSearchInput(
            what=what,
            where=where,
            country_code=country_code,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
        )
        if active_provider == "jsearch":
            if jsearch_provider is None:
                bundle = ProviderResponseBundle(
                    provider="jsearch",
                    error="JSearch fallback selected without configured JSearch client.",
                    fatal_auth_error=True,
                )
            else:
                bundle = jsearch_provider.search(
                    validated,
                    global_budget=global_budget,
                    provider_budget=jsearch_budget,
                    credit_tracker=credit_tracker,
                    plan=plan,
                    parsed_request=parsed_request,
                    num_pages=jsearch_num_pages,
                    cursor=jsearch_cursor,
                )
        else:
            bundle = adzuna_provider.search(
                validated,
                global_budget=global_budget,
                provider_budget=adzuna_budget,
            )

        collector.extend(bundle.postings)
        attempt_log.append(
            {
                "provider": bundle.provider,
                "what": validated.what,
                "where": validated.where,
                "country_code": validated.country_code,
                "page": validated.page,
                "results_per_page": validated.results_per_page,
                "max_days_old": validated.max_days_old,
                "num_pages": bundle.num_pages,
                "cursor_used": bundle.cursor_used,
                "next_cursor": bundle.next_cursor,
                "http_attempts_charged": bundle.http_attempts_used,
                "credits_reserved": bundle.credits_reserved,
                "credits_billed": bundle.credits_billed,
                "credits_unverified": bundle.credits_unverified,
                "raw_returned": len(bundle.postings),
                "total_reported_count": bundle.total_reported_count,
                "status_code": bundle.status_code,
                "error": bundle.error,
                "fatal_auth_error": bundle.fatal_auth_error,
            }
        )
        compact = {
            "provider": bundle.provider,
            "status_code": bundle.status_code,
            "returned_count": len(bundle.postings),
            "total_reported_count": bundle.total_reported_count,
            "http_attempts_used": bundle.http_attempts_used,
            "credits_reserved": bundle.credits_reserved,
            "global_budget_remaining": global_budget.remaining(),
            "error": bundle.error,
        }
        return json.dumps(compact)

    return search_jobs
