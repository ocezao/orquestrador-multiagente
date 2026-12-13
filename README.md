# Orquestrador multiagente

[![Validação em main](https://github.com/ocezao/orquestrador-multiagente/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ocezao/orquestrador-multiagente/actions/workflows/ci.yml)

Pipeline editorial em Python que distribui uma solicitação entre planejamento, redação e revisão. A adaptação limita o número de chamadas ao modelo e evita que um texto reprovado seja entregue como resultado final ao encerrar o ciclo.

[Orçamento e revisão](https://github.com/ocezao/orquestrador-multiagente/commit/dd8b6cc58d0a8f2831bf9ef2e6eae6f7d2a23e1c) · [Grafo com modelo local](https://github.com/ocezao/orquestrador-multiagente/commit/6792d7c1695a982b0d58f8afc1340c5f4d2f7732) · [Testes](tests/test_editorial.py) · [Execução de referência](https://github.com/ocezao/orquestrador-multiagente/actions/runs/49121215958)

## Vale começar uma revisão que não pode terminar?

A base já separava planejamento, redação e revisão. Nesta adaptação, o grafo só volta à redação se também puder pagar a próxima revisão. Isso evita consumir a última chamada com um rascunho que ninguém poderá avaliar.

Depois de instalar as dependências, execute `python demo.py`. A [demonstração](demo.py) mantém o grafo, os três agentes e seus validadores. Um modelo local de respostas fixas gera “Em breve.” no primeiro rascunho e inclui o prazo solicitado na segunda tentativa.

| Limite | Decisão humana | Chamadas lógicas | Estado final | Entrega |
| ---: | --- | ---: | --- | --- |
| 4 | Desativada | 3 | `budget_exhausted` | Vazia |
| 5 | Desativada | 5 | `approved` | O prazo é de dez dias. |
| 5 | Recusa | 5 | `human_rejected` | Vazia |
| 5 | Confirmação | 5 | `approved` | O prazo é de dez dias. |

O [grafo](src/pipeline/graph/workflow.py) guarda o ponto de interrupção em memória e declara os tipos de estratégia e parecer que podem ser reconstruídos na retomada. Os testes conferem inclusive que uma resposta textual como `"sim"` não vale como aprovação booleana.

## Arquitetura

O LangGraph controla as transições. Os agentes usam LangChain, e os modelos Pydantic validam estratégia e parecer. FastAPI oferece geração síncrona e acompanhamento por eventos SSE. O módulo de cache semântico usa NumPy e Redis e está disponível separadamente do caminho principal de geração.

```mermaid
flowchart TD
    A[Tema e contexto] --> B[Estrategista]
    B --> C[Redator]
    C --> D[Revisor]
    D -->|Reprovado| E{Há revisões e chamadas disponíveis?}
    E -->|Sim| C
    E -->|Não| F[Encerrar sem texto final]
    D -->|Aprovado| G{Requer aprovação humana?}
    G -->|Não| H[Entregar conteúdo]
    G -->|Sim| I[Interromper e guardar estado]
    I -->|Aceite explícito| H
    I -->|Recusa| F
```

## Decisões implementadas

- Cada execução começa com três chamadas lógicas, uma por agente. Uma revisão adicional consome mais duas. Com orçamento 5, um texto reprovado pode receber uma nova rodada. Com 4, o fluxo encerra a tentativa antes de iniciar uma rodada incompleta.
- O resultado exige parecer positivo, nota mínima e texto preenchido. O limite de revisões retorna `rejected` e o de chamadas retorna `budget_exhausted`. Em ambos, `final_content` fica vazio. A API informa o estado e `model_calls`.
- O modo de revisão humana interrompe o grafo antes da entrega, guarda o estado em memória e só aceita o booleano `True`. O rascunho fica disponível para a revisão. O grafo retorna o texto ao chamador, sem publicação em plataformas externas.

## Instalação e configuração

Use Python 3.12 em um terminal POSIX.

```sh
git clone https://github.com/ocezao/orquestrador-multiagente.git
cd orquestrador-multiagente
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
python -m pytest -q
python demo.py
uvicorn pipeline.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Defina `PIPELINE_LLM_API_KEY`, `PIPELINE_LLM_PROVIDER` e `PIPELINE_LLM_MODEL` para gerar conteúdo real. A instalação básica inclui o adaptador OpenAI. Os extras `google` e `anthropic` são opcionais. Ajuste `PIPELINE_MAX_MODEL_CALLS`, `PIPELINE_MAX_REVISIONS` e `PIPELINE_REVIEW_SCORE_THRESHOLD`. Os padrões são 7, 3 e 7, respectivamente. O modo HTTP usa `PIPELINE_ENABLE_HITL=false`. Para subir a API com o Redis local, use `docker compose up --build`.

## Exemplos

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Como organizar um inventário de livros","brand_context":"Biblioteca comunitária"}'
```

Para uma decisão humana, use o grafo diretamente. A API HTTP retorna 409 quando esse modo está habilitado, pois a retomada exige a mesma instância e o mesmo identificador de conversa.

```python
import asyncio
from uuid import uuid4
from langgraph.types import Command
from pipeline.config import Settings
from pipeline.graph.workflow import create_pipeline

async def main():
    graph = create_pipeline(Settings(enable_hitl=True))
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = await graph.ainvoke({"topic": "Catálogo de livros"}, config)
    if result.get("__interrupt__"):
        print(result["__interrupt__"][0].value["draft"])
        accepted = input("Aprovar? [s/N] ").strip().lower() == "s"
        result = await graph.ainvoke(Command(resume=accepted), config)
    print(result["status"], result.get("final_content", ""))

asyncio.run(main())
```

## Testes e limites

Em Python 3.11 e 3.12, passaram 27 testes por versão com pytest, incluindo execução do grafo com agentes simulados, limite de orçamento, reprovação e retomada com decisão humana. Ruff e mypy passaram nos módulos da aplicação. O build com `uv build` gerou wheel e distribuição de fontes. A suíte usa Redis simulado e cobre o descarte de entradas expiradas, textuais ou com dimensão incompatível. O custo de provedores, a execução de contêineres e a qualidade editorial dos modelos externos ficaram fora da medição.

O orçamento conta invocações lógicas dos agentes. Retentativas internas do SDK, tokens e valores faturados podem variar. O checkpoint se perde ao reiniciar o processo. Mantenha o serviço na rede de confiança e inclua autenticação antes de expor as rotas.

## Origem, licença e manutenção

Adaptação independente de [Maanik23/agentic-content-pipeline](https://github.com/Maanik23/agentic-content-pipeline), a partir do [commit 01db068](https://github.com/Maanik23/agentic-content-pipeline/commit/01db068bf32e97192121716d75a7a191079d00e9). O histórico da branch de origem e o aviso de copyright de Maanik Garg estão preservados. Distribuição sob a [licença MIT](LICENSE). Ao redistribuir cópias ou partes substanciais, inclua o aviso de copyright e o texto da licença.

**Mantenedor da adaptação** — Cesar Augusto Machado · [GitHub](https://github.com/ocezao) · [LinkedIn](https://www.linkedin.com/in/cesarmachadoia/)

Desenvolvimento assistido por IA. As mudanças desta versão estão descritas acima e registradas nos commits posteriores à base original.
