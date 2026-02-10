"""
Estado do Grafo - Aula 04: LangGraph Multi-Agentes

Define o GovernanceState usando Pydantic BaseModel com Annotated reducers.
Este estado é compartilhado entre todos os nós do grafo e persiste via checkpointing.

Por que Pydantic em vez de TypedDict?
- Validação automática de tipos e valores a cada transição de estado
- Valores default nativos via Field(default=...)
- Consistência com AuditResponse, IntentClassification, GuardrailResult já existentes
- Serialização facilitada com .model_dump() para checkpointing e logs

Campos do Estado:
- Entrada: user_request, department, complexity
- Guardrail: guardrail_result, guardrail_decision
- Audit: selected_model, audit_response, safety_passed
- Telemetry: cost_info
- Orquestração: current_agent, error
- Mensagens: messages (audit trail com add_messages reducer)
"""

from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages

from .models import GuardrailResult, AuditResponse


class GovernanceState(BaseModel):
    """
    Estado central do grafo de governança.
    
    Cada nó do grafo lê campos relevantes do estado e retorna
    um dicionário parcial com as atualizações. O LangGraph
    mescla automaticamente as atualizações no estado.
    
    O campo 'messages' usa o reducer add_messages, que acumula
    mensagens em vez de sobrescrever, criando um audit trail
    completo da execução do grafo.
    """
    
    # --- Audit Trail (LangGraph messages) ---
    messages: Annotated[list, add_messages] = Field(
        default_factory=list,
        description="Histórico de mensagens do grafo (audit trail)"
    )
    
    # --- Entrada (preenchido na invocação) ---
    user_request: str = Field(
        default="",
        description="Requisição original do usuário"
    )
    department: str = Field(
        default="",
        description="Departamento solicitante (ex: legal_dept, hr_dept, it_ops)"
    )
    complexity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Score de complexidade da requisição (0.0 a 1.0)"
    )
    
    # --- Guardrail (preenchido pelo guardrail_node) ---
    guardrail_result: Optional[GuardrailResult] = Field(
        default=None,
        description="Resultado completo do Intent Guardrail"
    )
    guardrail_decision: Optional[Literal["ALLOWED", "BLOCKED", "REQUIRES_REVIEW"]] = Field(
        default=None,
        description="Decisão do guardrail (ALLOWED, BLOCKED, REQUIRES_REVIEW)"
    )
    
    # --- Audit Pipeline (preenchido por router, gateway, safety nodes) ---
    selected_model: Optional[str] = Field(
        default=None,
        description="Modelo selecionado pelo router (ex: gpt-4o, gpt-4o-mini)"
    )
    audit_response: Optional[AuditResponse] = Field(
        default=None,
        description="Resposta estruturada do auditor (AuditResponse)"
    )
    safety_passed: bool = Field(
        default=False,
        description="Se a resposta passou na validação de output guardrail"
    )
    safety_reason: str = Field(
        default="",
        description="Motivo da decisão do output guardrail"
    )
    
    # --- Telemetria (preenchido pelo telemetry_node) ---
    cost_info: Optional[dict] = Field(
        default=None,
        description="Informações de custo (tokens, custo USD, custo evitado)"
    )
    
    # --- Orquestração (usado pelo supervisor_node) ---
    current_agent: str = Field(
        default="supervisor",
        description="Agente atualmente ativo no grafo"
    )
    error: Optional[str] = Field(
        default=None,
        description="Mensagem de erro, se houver"
    )
