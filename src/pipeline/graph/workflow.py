"""LangGraph workflow. Assembles agents into a stateful, compiled pipeline."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from pipeline.agents.reviewer import create_reviewer
from pipeline.agents.strategist import create_strategist
from pipeline.agents.writer import create_writer
from pipeline.config import Settings
from pipeline.graph.state import FinalNode, PipelineState, ReviewResult, Strategy
from pipeline.llm import get_llm


def _make_review_router(
    max_revisions: int = 3, max_model_calls: int = 19
) -> Callable[[PipelineState], str]:
    """Create a routing function that respects the configured max_revisions."""

    def route(state: PipelineState) -> str:
        review = state.get("review")
        if review and review.approved:
            return "approved"
        if state.get("revision_count", 0) >= max_revisions:
            return "max_revisions"
        # One strategy call, then a writer/reviewer pair per draft.
        if model_calls(state) + 2 > max_model_calls:
            return "budget_exhausted"
        return "revise"

    return route


def model_calls(state: PipelineState) -> int:
    return 3 + 2 * state.get("revision_count", 0)


def _finish(status: str) -> FinalNode:
    def finish(state: PipelineState) -> PipelineState:
        return {
            "final_content": state["draft"] if status == "approved" else "",
            "status": status,
            "trace": [*state.get("trace", []), f"finalize: {status}"],
        }

    return finish


def _human_review(state: PipelineState) -> PipelineState:
    approved = interrupt({"draft": state["draft"], "score": state["review"].score})
    return _finish("approved" if approved is True else "human_rejected")(state)


def create_pipeline(
    settings: Settings | None = None,
) -> CompiledStateGraph[PipelineState, Any, Any, Any]:
    """Build and compile the multi-agent content pipeline.

    Returns a compiled LangGraph that can be invoked with::

        result = await pipeline.ainvoke({
            "topic": "...",
            "brand_context": "...",
            "revision_count": 0,
            "trace": [],
        })
    """
    settings = settings or Settings()
    llm = get_llm(settings)

    graph = StateGraph(PipelineState)

    # --- Nodes ---
    graph.add_node("strategist", create_strategist(llm))
    graph.add_node("writer", create_writer(llm))
    graph.add_node("reviewer", create_reviewer(llm, settings.review_score_threshold))
    graph.add_node("finalize", _human_review if settings.enable_hitl else _finish("approved"))
    graph.add_node("rejected", _finish("rejected"))
    graph.add_node("budget_exhausted", _finish("budget_exhausted"))

    # --- Edges ---
    graph.add_edge(START, "strategist")
    graph.add_edge("strategist", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        _make_review_router(settings.max_revisions, settings.max_model_calls),
        {
            "approved": "finalize",
            "revise": "writer",
            "max_revisions": "rejected",
            "budget_exhausted": "budget_exhausted",
        },
    )
    for terminal in ("finalize", "rejected", "budget_exhausted"):
        graph.add_edge(terminal, END)

    # --- Compile ---
    if not settings.enable_hitl:
        return graph.compile()
    serializer = JsonPlusSerializer(allowed_msgpack_modules=[Strategy, ReviewResult])
    return graph.compile(checkpointer=MemorySaver(serde=serializer))
