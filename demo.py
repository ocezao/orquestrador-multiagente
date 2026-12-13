"""Executa o grafo e os agentes reais com respostas locais e determinísticas."""

import asyncio
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from pipeline.config import Settings
from pipeline.graph import workflow
from pipeline.graph.state import ReviewResult, Strategy


class ModeloLocal(RunnableLambda):
    def __init__(self):
        self.chamadas = []
        super().__init__(self.escrever)

    def escrever(self, prompt):
        self.chamadas.append("redação")
        return AIMessage(
            content="O prazo é de dez dias." if len(self.chamadas) > 2 else "Em breve."
        )

    def with_structured_output(self, schema):
        def responder(prompt):
            if schema is Strategy:
                self.chamadas.append("planejamento")
                return Strategy(
                    target_audience="Leitor",
                    key_messages=["Prazo de dez dias"],
                    tone="direto",
                    content_type="nota",
                    platform="site",
                )
            assert schema is ReviewResult
            aprovado = "O prazo é de dez dias." in prompt.to_string()
            self.chamadas.append("revisão")
            return ReviewResult(
                approved=aprovado,
                score=9 if aprovado else 4,
                feedback="Indicar o prazo.",
            )

        return RunnableLambda(responder)


async def executar(limite, decisao=None):
    modelo = ModeloLocal()
    ajustes = Settings(
        max_model_calls=limite,
        max_revisions=2,
        review_score_threshold=7,
        enable_hitl=decisao is not None,
    )
    with patch.object(workflow, "get_llm", return_value=modelo):
        grafo = workflow.create_pipeline(ajustes)
    config = {"configurable": {"thread_id": "demo"}}
    estado = await grafo.ainvoke({"topic": "Prazo", "brand_context": "Exemplo"}, config)
    if decisao is not None:
        assert estado.get("__interrupt__") and not estado.get("final_content")
        estado = await grafo.ainvoke(Command(resume=decisao), config)
    assert len(modelo.chamadas) == workflow.model_calls(estado) <= limite
    entrega = estado["final_content"] or "sem entrega"
    print(f"{len(modelo.chamadas)}/{limite} | {estado['status']} | {entrega}")
    return estado["status"], estado["final_content"]


async def main():
    for limite, decisao, status in [
        (4, None, "budget_exhausted"),
        (5, None, "approved"),
        (5, False, "human_rejected"),
        (5, True, "approved"),
    ]:
        resultado = await executar(limite, decisao)
        esperado = "O prazo é de dez dias." if status == "approved" else ""
        assert resultado == (status, esperado)


if __name__ == "__main__":
    asyncio.run(main())
