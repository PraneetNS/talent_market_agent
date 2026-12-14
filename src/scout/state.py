"""Keep intermediate decisions and evidence available across LangGraph steps."""

import operator
from typing import Annotated, TypedDict

from .schemas import BatchAnalysis, HiringRequest, MarketBrief, Posting, SearchPlan


class ScoutState(TypedDict):
    """Share the hiring context and accumulated evidence between graph steps."""

    request: HiringRequest | None  # Gives later steps the structured hiring criteria.
    raw_input: str  # Preserves the original wording for interpretation.
    needs_clarification: bool  # Routes unclear requests to the hiring manager.
    clarifying_questions: list[str]  # Records what the hiring manager was asked.
    clarifying_answers: list[str]  # Carries the manager's answers into planning.
    search_plan: SearchPlan | None  # Defines the posting sample to collect.
    postings: list[Posting]  # Holds the evidence available for analysis.
    retry_count: int  # Lets the graph cap attempts to gather enough evidence.
    enough_postings: bool  # Determines whether collection should continue.
    batch_results: Annotated[list[BatchAnalysis], operator.add]  # Accumulates batch results.
    merged_analysis: dict | None  # Gives brief generation a market-wide view.
    brief: MarketBrief | None  # Stores the result for the caller.
    assumptions: Annotated[list[str], operator.add]  # Preserves assumptions across steps.
    errors: Annotated[list[str], operator.add]  # Preserves recoverable failures across steps.
