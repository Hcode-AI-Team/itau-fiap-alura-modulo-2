# Sobre o Projeto — Governance Gateway (Aula 04)

**Curso:** FIAP / Itaú — AI Agents
**Aula:** 04 — LangGraph Multi-Agentes com Padrão Supervisor
**Status:** Projeto educacional funcional (simulação + integração real com OpenAI)

---

## 1. Visão Geral

O **Governance Gateway** é um sistema de **auditoria bancária com IA** que demonstra, de forma prática, como aplicar **defesa em camadas** (defense in depth) em agentes de LLM. O projeto simula o contexto de uma instituição financeira (Banco Votorantim) onde requisições de diferentes departamentos passam por um pipeline de governança antes de serem respondidas por um modelo de linguagem.

A evolução do projeto ao longo do curso é:

| Aula | Tema principal | Entrega |
|------|----------------|---------|
| 01 | Router-Gateway + FinOps | Roteamento de modelos por tier e custo |
| 03 | Intent Guardrail, Safety Settings, Structured Output | Defesa em camadas (entrada e saída) |
| **04** | **LangGraph Multi-Agentes** | **Orquestração declarativa via StateGraph + Supervisor** |

Esta entrega (Aula 04) **migra o fluxo imperativo** (`for` loop) da Aula 03 para uma arquitetura **orientada a grafo**, com estado compartilhado, checkpointing e roteamento dinâmico entre nós.

---

## 2. O Que o Projeto Faz

Para cada requisição recebida (`user_request`, `department`, `complexity`), o sistema:

1. **Intent Guardrail (entrada)** — Valida a intenção do usuário em 2 camadas:
   - Camada 1: pattern matching via regex (custo zero)
   - Camada 2: classificação via LLM econômico (`gpt-4o-mini`)
2. **Router** — Seleciona o modelo ideal (`gpt-4o` vs `gpt-4o-mini`) com base em:
   - Tier do departamento (`platinum`, `standard`, `budget`)
   - Score de complexidade da requisição
3. **Gateway** — Executa a chamada ao LLM com **Structured Output** (JSON validado por Pydantic)
4. **Safety (saída)** — Valida o conteúdo da resposta contra regras de negócio
5. **Telemetry (FinOps)** — Calcula custos reais (ou custos evitados, em caso de bloqueio)

Se a requisição é bloqueada pelo Guardrail, o pipeline atalha direto para Telemetry e contabiliza o **custo evitado**, demonstrando o ROI da camada de governança.

---

## 3. Arquitetura — LangGraph StateGraph

O coração da Aula 04 é o `StateGraph` definido em `src/graph.py`, orquestrado pelo padrão **Supervisor**:

```
                    ┌──────────────┐
                    │    START     │
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐
        ┌──────────▶│  SUPERVISOR  │◀──────────┐
        │           └──────┬───────┘           │
        │                  │                   │
        │    (Command API - roteamento dinâmico)
        │                  │                   │
        │    ┌─────────────┼──────────────┐    │
        ▼    ▼             ▼              ▼    │
  ┌──────────┐      ┌──────────┐    ┌──────────┐
  │GUARDRAIL │      │  ROUTER  │    │TELEMETRY │──▶ END
  └────┬─────┘      └────┬─────┘    └──────────┘
       │                 ▼
       │           ┌──────────┐
       │           │ GATEWAY  │
       │           └────┬─────┘
       │                ▼
       │           ┌──────────┐
       └──────────▶│  SAFETY  │
                   └──────────┘
```

**Componentes-chave:**

- **`GovernanceState`** (`src/state.py`) — Estado Pydantic compartilhado entre todos os nós, com reducer `add_messages` para audit trail.
- **Supervisor Node** — Usa `Command(goto=...)` do LangGraph para despachar dinamicamente para o próximo nó com base no estado atual.
- **Nós especializados** (`src/nodes.py`) — Cada etapa (guardrail, router, gateway, safety, telemetry) é um nó isolado, criado via factory functions (injeção de dependências por closure).
- **Checkpointer** — `MemorySaver` habilita recuperação de estado, replay e, futuramente, human-in-the-loop.

---

## 4. Estrutura do Repositório

```
aula-4-the-governance-gateway/
├── main.py                    # Ponto de entrada (python main.py)
├── .env.example               # Template de variáveis (OPENAI_API_KEY, USE_MOCK)
├── requirements.txt           # Dependências (langgraph, langchain-openai, pydantic, ...)
├── pytest.ini                 # Configuração dos testes
│
├── config/                    # Configurações declarativas (YAML)
│   ├── model_policy.yaml      # Política de roteamento + pricing
│   ├── safety_settings.yaml   # Regras de validação de saída
│   └── intent_guardrail.yaml  # Padrões de ameaça (regex + LLM)
│
├── prompts/                   # Templates Jinja2 + few-shot examples
│   ├── audit_master.jinja2
│   ├── intent_classifier.jinja2
│   └── user_intent.yaml
│
├── src/                       # Código Python
│   ├── main.py                # Orquestração da demonstração
│   ├── graph.py               # Construção do StateGraph (LangGraph)
│   ├── state.py               # GovernanceState (Pydantic)
│   ├── nodes.py               # Factory functions dos nós do grafo
│   ├── guardrail.py           # Intent Guardrail (2 camadas)
│   ├── router.py              # Lógica de roteamento por tier
│   ├── gateway.py             # Abstração de chamadas ao LLM
│   ├── telemetry.py           # Cálculo de custos (FinOps)
│   ├── models.py              # Schemas Pydantic (AuditResponse, etc.)
│   ├── exceptions.py          # Exceções customizadas
│   └── logger.py              # Logging estruturado
│
├── tests/                     # Testes unitários (pytest)
│   ├── test_graph.py          # Testes end-to-end do grafo
│   ├── test_guardrail.py
│   ├── test_gateway.py
│   ├── test_router.py
│   ├── test_telemetry.py
│   └── test_models.py
│
└── doc/                       # Tutoriais e lab
    ├── AULA-04-TUTORIAL.md    # Passo a passo da aula
    └── AULA-04-LAB.md         # Desafio prático (Spending Controls)
```

---

## 5. Como Executar

### Pré-requisitos

- Python 3.8+
- (Opcional) Chave da OpenAI para modo real

### Passos

```bash
# 1. Criar e ativar ambiente virtual
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Configurar variáveis de ambiente
cp .env.example .env
# Editar .env:
#   OPENAI_API_KEY=sk-...
#   USE_MOCK=true   (simulação) ou false (API real)

# 4. Rodar a demonstração
python main.py

# 5. Rodar os testes
pytest tests/ -v
```

### Modos de operação

| `USE_MOCK` | Comportamento | Quando usar |
|------------|---------------|-------------|
| `true` | Simulação local (sem chamadas à API, sem custo) | Desenvolvimento, testes, demo offline |
| `false` | Chamadas reais à OpenAI (`gpt-4o` e `gpt-4o-mini`) | Validação end-to-end com custos reais |

---

## 6. Principais Conceitos Demonstrados

### Segurança (Defensive Engineering)
- **Input validation** via Intent Guardrail (regex + LLM)
- **System prompt protection** via templates Jinja2 com instruções defensivas
- **Output validation** via Safety Settings + Structured Output (Pydantic)
- **Data minimization** via sanitização de logs
- **Audit logging** via `add_messages` reducer do LangGraph

### Orquestração (LangGraph)
- **StateGraph** com estado Pydantic compartilhado
- **Padrão Supervisor** com `Command` API para roteamento dinâmico
- **Factory functions** para nós (injeção de dependências)
- **Checkpointing** com `MemorySaver`

### FinOps
- Roteamento inteligente entre modelos caros/baratos
- Cálculo preciso de custos via `tiktoken`
- Métricas de **custo evitado** (quando o guardrail bloqueia antes do LLM caro)

---

## 7. Documentação Complementar

| Documento | Conteúdo |
|-----------|----------|
| `README.md` | Documentação histórica detalhada (base na Aula 03) |
| `doc/AULA-04-TUTORIAL.md` | Passo a passo da migração para LangGraph |
| `doc/AULA-04-LAB.md` | Lab prático: adicionar nó de Spending Controls |
| `LAB-DESAFIO.md` | Desafio da Aula 03 (Spending Controls + nova categoria de ameaça) |
| `MIGRATION.md` | Notas da migração Vertex AI → OpenAI |

---

## 8. Licença e Autoria

Projeto **educacional**, desenvolvido para a disciplina de AI Agents do curso FIAP / Itaú. Não recomendado para uso direto em produção sem ajustes adicionais (rate limiting, retry robusto, observabilidade, secrets management, etc.).
