"""Connect the hiring steps and checkpoint conversations that need clarification."""

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .nodes import (
    analyse_placeholder_node,
    broaden_node,
    check_clarity_node,
    check_enough_node,
    clarify_node,
    fetch_node,
    intake_node,
    plan_node,
    refine_request_node,
)
from .state import ScoutState


def route_after_clarity(state: ScoutState) -> Literal["clarify", "plan"]:
    """Pause only when the hiring manager needs to resolve ambiguity."""
    return "clarify" if state["needs_clarification"] else "plan"


def route_after_check(state: ScoutState) -> Literal["broaden", "analyse"]:
    """Bound retries so a sparse search can still finish."""
    if not state["enough_postings"] and state["retry_count"] < 2:
        return "broaden"
    return "analyse"


def build_graph() -> CompiledStateGraph:
    """Compile a graph that can resume a paused run on the same thread."""
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake_node)
    graph.add_node("check_clarity", check_clarity_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("refine_request", refine_request_node)
    graph.add_node("plan", plan_node)
    graph.add_node("fetch", fetch_node)
    graph.add_node("check_enough", check_enough_node)
    graph.add_node("broaden", broaden_node)
    graph.add_node("analyse", analyse_placeholder_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "check_clarity")
    graph.add_conditional_edges("check_clarity", route_after_clarity)
    graph.add_edge("clarify", "refine_request")
    graph.add_edge("refine_request", "plan")
    graph.add_edge("plan", "fetch")
    graph.add_edge("fetch", "check_enough")
    graph.add_conditional_edges("check_enough", route_after_check)
    graph.add_edge("broaden", "fetch")
    graph.add_edge("analyse", END)
    return graph.compile(checkpointer=MemorySaver())
