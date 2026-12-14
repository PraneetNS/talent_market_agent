"""Connect the hiring steps and checkpoint conversations that need clarification."""

from inspect import signature
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send

from .analysis import derive_metro_parents, is_relevant_posting
from .nodes import (
    analyse_batch_node,
    approve_plan_node,
    broaden_node,
    check_clarity_node,
    check_enough_node,
    clarify_node,
    fetch_node,
    intake_node,
    merge_analysis_node,
    plan_node,
    refine_request_node,
    start_analysis_node,
    write_brief_node,
)
from .schemas import BatchAnalysis, HiringRequest, MarketBrief, Posting, SearchPlan
from .state import ScoutState


SINGLE_BATCH_LIMIT = 200
# Descriptions are truncated to 600 characters, so 100 postings fit comfortably in context.
BATCH_SIZE = 100


def route_after_clarity(state: ScoutState) -> Literal["clarify", "plan"]:
    """Pause only when the hiring manager needs to resolve ambiguity."""
    return "clarify" if state["needs_clarification"] else "plan"


def route_after_check(state: ScoutState) -> Literal["broaden", "start_analysis"]:
    """Bound retries so a sparse search can still finish."""
    if any(error.startswith("[fatal]") for error in state["errors"]):
        return "start_analysis"
    if not state["enough_postings"] and state["retry_count"] < 2:
        return "broaden"
    return "start_analysis"


def route_after_refine(state: ScoutState) -> Literal["plan", "write_brief"]:
    """Avoid calling a jobs API without an identifiable role."""
    request = state["request"]
    return "plan" if request and request.role.strip() else "write_brief"


def fan_out_batches(state: ScoutState) -> list[Send] | Literal["merge_analysis"]:
    """Send postings that match the title and location to extraction."""
    plan = state["search_plan"]
    assert plan is not None
    metro_parents = derive_metro_parents(state["postings"], plan.location_aliases)
    postings = [
        posting for posting in state["postings"]
        if is_relevant_posting(posting, plan, metro_parents)
    ]
    if not postings:
        return "merge_analysis"
    chunk_size = len(postings) if len(postings) <= SINGLE_BATCH_LIMIT else BATCH_SIZE
    return [
        Send(
            "analyse_batch",
            {
                "batch_index": index,
                "postings": postings[start : start + chunk_size],
                "request": state["request"],
                "title_variants": plan.title_variants,
            },
        )
        for index, start in enumerate(range(0, len(postings), chunk_size), start=1)
    ]


def build_graph(store: BaseStore | None = None) -> CompiledStateGraph:
    """Compile a graph that can resume a paused run on the same thread."""
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake_node)
    graph.add_node("check_clarity", check_clarity_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("refine_request", refine_request_node)
    graph.add_node("plan", plan_node)
    graph.add_node("approve_plan", approve_plan_node)
    graph.add_node("fetch", fetch_node)
    graph.add_node("check_enough", check_enough_node)
    graph.add_node("broaden", broaden_node)
    graph.add_node("start_analysis", start_analysis_node)
    graph.add_node("analyse_batch", analyse_batch_node)
    graph.add_node("merge_analysis", merge_analysis_node)
    graph.add_node("write_brief", write_brief_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "check_clarity")
    graph.add_conditional_edges("check_clarity", route_after_clarity)
    graph.add_edge("clarify", "refine_request")
    graph.add_conditional_edges("refine_request", route_after_refine)
    graph.add_edge("plan", "approve_plan")
    graph.add_edge("approve_plan", "fetch")
    graph.add_edge("fetch", "check_enough")
    graph.add_conditional_edges("check_enough", route_after_check)
    graph.add_edge("broaden", "fetch")
    graph.add_conditional_edges("start_analysis", fan_out_batches, ["analyse_batch", "merge_analysis"])
    graph.add_edge("analyse_batch", "merge_analysis")
    graph.add_edge("merge_analysis", "write_brief")
    graph.add_edge("write_brief", END)

    # Register only the Pydantic types that can be stored in the graph's state.
    state_models = (BatchAnalysis, HiringRequest, MarketBrief, Posting, SearchPlan)
    if "allowed_msgpack_modules" in signature(JsonPlusSerializer).parameters:
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[(model.__module__, model.__name__) for model in state_models]
        )
        checkpointer = MemorySaver(serde=serializer)
    else:
        # Earlier checkpoints predate explicit MessagePack type registration.
        checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer, store=store)
