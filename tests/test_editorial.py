from unittest.mock import AsyncMock

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from pipeline.agents.reviewer import create_reviewer
from pipeline.graph import workflow
from pipeline.graph.state import ReviewResult


@pytest.mark.parametrize(
    "verdict,score,draft", [(False, 9, "texto"), (True, 4, "texto"), (True, 9, " ")]
)
async def test_editorial_gate(sample_state, verdict, score, draft):
    result = ReviewResult(approved=verdict, score=score, feedback="revisar")
    llm = AsyncMock()
    llm.with_structured_output = lambda schema: RunnableLambda(lambda prompt: result)
    node = create_reviewer(llm)
    update = await node({**sample_state, "draft": draft})
    assert not update["review"].approved
    assert "final_content" not in update


@pytest.fixture
def graph_factory(monkeypatch, sample_strategy):
    def build(settings, approved):
        calls = []

        def strategy(state):
            calls.append("strategy")
            return {"strategy": sample_strategy}

        def writer(state):
            calls.append("writer")
            return {"draft": "Texto", "revision_count": calls.count("writer") - 1}

        def reviewer(state):
            calls.append("review")
            return {
                "review": ReviewResult(approved=approved, score=9 if approved else 4, feedback="ok")
            }

        monkeypatch.setattr(workflow, "get_llm", lambda settings: None)
        monkeypatch.setattr(workflow, "create_strategist", lambda llm: strategy)
        monkeypatch.setattr(workflow, "create_writer", lambda llm: writer)
        monkeypatch.setattr(workflow, "create_reviewer", lambda llm, threshold: reviewer)
        return workflow.create_pipeline(settings), calls

    return build


@pytest.mark.parametrize(
    "budget,revisions,status,count",
    [
        (4, 3, "budget_exhausted", 3),
        (5, 3, "budget_exhausted", 5),
        (7, 1, "rejected", 5),
    ],
)
async def test_never_finalize_rejected_draft(
    graph_factory, settings, budget, revisions, status, count
):
    settings.max_model_calls = budget
    settings.max_revisions = revisions
    graph, calls = graph_factory(settings, False)
    result = await graph.ainvoke({"topic": "Exemplo"})
    assert result["status"] == status
    assert result["final_content"] == ""
    assert len(calls) == workflow.model_calls(result) == count


@pytest.mark.parametrize("decision", [True, False, "sim"])
async def test_explicit_human_decision(graph_factory, settings, decision):
    settings.enable_hitl = True
    graph, calls = graph_factory(settings, True)
    config = {"configurable": {"thread_id": "demo"}}
    pending = await graph.ainvoke({"topic": "Exemplo"}, config)
    assert pending["__interrupt__"] and not pending.get("final_content")
    result = await graph.ainvoke(Command(resume=decision), config)
    assert result["final_content"] == ("Texto" if decision is True else "")
    assert len(calls) == 3
