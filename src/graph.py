"""
Construção do Grafo LangGraph - Aula 04: Multi-Agentes

Define e compila o StateGraph que orquestra o fluxo de governança.
Usa o padrão Supervisor com Command API para roteamento dinâmico.

Arquitetura do Grafo:
    START -> supervisor -> guardrail -> supervisor
                       -> router -> gateway -> safety -> supervisor
                       -> telemetry -> END

Padrão Supervisor:
- O supervisor_node analisa o estado e despacha para o próximo nó via Command
- Após guardrail e safety, o fluxo retorna ao supervisor para decisão
- router -> gateway -> safety é um pipeline linear (audit pipeline)
- telemetry é o nó final antes de END

Checkpointing:
- MemorySaver para desenvolvimento (in-memory)
- Habilita recuperação de estado, human-in-the-loop e replay

Diagrama:
    ┌─────────────────────────────────────────────────────────┐
    │                                                         │
    │   START ──► SUPERVISOR ──► GUARDRAIL ──► SUPERVISOR     │
    │                │                            │           │
    │                │ (BLOCKED)                   │ (ALLOWED) │
    │                ▼                            ▼           │
    │            TELEMETRY ──► END     ROUTER ──► GATEWAY     │
    │                                    ──► SAFETY           │
    │                                    ──► SUPERVISOR       │
    │                                        │               │
    │                                        ▼               │
    │                                    TELEMETRY ──► END   │
    └─────────────────────────────────────────────────────────┘
"""

import os
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import GovernanceState
from .guardrail import IntentGuardrail
from .router import ModelRouter
from .telemetry import CostEstimator
from .nodes import (
    create_supervisor_node,
    create_guardrail_node,
    create_router_node,
    create_gateway_node,
    create_safety_node,
    create_telemetry_node,
)
from .logger import get_logger

logger = get_logger(__name__)


def build_governance_graph(use_mock: bool = True):
    """
    Constrói e compila o grafo de governança com LangGraph.
    
    Padrão Supervisor:
    - supervisor_node usa Command API para roteamento dinâmico
    - Nós regulares retornam dicts com atualizações de estado
    - Edges definem as transições possíveis entre nós
    
    Args:
        use_mock: Se True, usa simulação (sem chamadas à API).
                  Se False, usa ChatOpenAI real (requer OPENAI_API_KEY).
    
    Returns:
        Grafo compilado com checkpointer (CompiledStateGraph)
    """
    logger.info(f"Construindo grafo de governança (mock={use_mock})")
    
    # ========================================================================
    # Inicializar Dependências
    # ========================================================================
    
    # Guardrail: Layer 2 usa gpt-4o-mini via ChatOpenAI (se modo real)
    guardrail_llm = None
    if not use_mock:
        try:
            from langchain_openai import ChatOpenAI
            guardrail_llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.1,
                max_tokens=256,
            )
            logger.info("ChatOpenAI inicializado para Guardrail Layer 2")
        except Exception as e:
            logger.warning(f"Não foi possível inicializar ChatOpenAI: {e}")
    
    guardrail = IntentGuardrail(llm=guardrail_llm)
    router = ModelRouter()
    cost_estimator = CostEstimator()
    
    logger.info("Dependências inicializadas: IntentGuardrail, ModelRouter, CostEstimator")
    
    # ========================================================================
    # Criar Nós (Factory Pattern)
    # ========================================================================
    
    supervisor_node = create_supervisor_node()
    guardrail_node = create_guardrail_node(guardrail)
    router_node = create_router_node(router)
    gateway_node = create_gateway_node(use_mock=use_mock)
    safety_node = create_safety_node()
    telemetry_node = create_telemetry_node(cost_estimator)
    
    logger.info("Nós criados: supervisor, guardrail, router, gateway, safety, telemetry")
    
    # ========================================================================
    # Construir Grafo (StateGraph)
    # ========================================================================
    
    builder = StateGraph(GovernanceState)
    
    # Adicionar nós
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("router", router_node)
    builder.add_node("gateway", gateway_node)
    builder.add_node("safety", safety_node)
    builder.add_node("telemetry", telemetry_node)
    
    # ========================================================================
    # Definir Edges (Transições)
    # ========================================================================
    
    # START -> supervisor (ponto de entrada)
    builder.add_edge(START, "supervisor")
    
    # supervisor usa Command API, não precisa de edges explícitas
    # (Command(goto=...) define o próximo nó dinamicamente)
    
    # guardrail -> supervisor (retorna ao supervisor para decisão)
    builder.add_edge("guardrail", "supervisor")
    
    # Audit Pipeline: router -> gateway -> safety -> supervisor
    builder.add_edge("router", "gateway")
    builder.add_edge("gateway", "safety")
    builder.add_edge("safety", "supervisor")
    
    # telemetry -> END (nó final)
    builder.add_edge("telemetry", END)
    
    logger.info("Edges definidas: START->supervisor, guardrail->supervisor, "
                "router->gateway->safety->supervisor, telemetry->END")
    
    # ========================================================================
    # Compilar com Checkpointer
    # ========================================================================
    
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    
    logger.info("Grafo compilado com sucesso (checkpointer=MemorySaver)")
    
    return graph
