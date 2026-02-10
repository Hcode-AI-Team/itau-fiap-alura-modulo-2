"""
Nós do Grafo LangGraph - Aula 04: Multi-Agentes

Define as funções-nó que compõem o grafo de governança.
Cada nó é uma factory function que recebe dependências e retorna
a função do nó (closure pattern para injeção de dependências).

Arquitetura de Nós:
- supervisor_node: Orquestra o fluxo usando Command API (padrão Supervisor)
- guardrail_node: Valida intenção do usuário (2 camadas: regex + LLM)
- router_node: Seleciona modelo baseado em tier/complexidade
- gateway_node: Chama o LLM (mock ou ChatOpenAI real)
- safety_node: Valida output contra regras de negócio
- telemetry_node: Calcula custos FinOps

Padrão Supervisor:
O supervisor_node usa a Command API do LangGraph para decidir
dinamicamente para qual nó o fluxo deve seguir, baseado no estado atual.
"""

import os
from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.types import Command
from langgraph.graph import END

from .state import GovernanceState
from .guardrail import IntentGuardrail
from .router import ModelRouter
from .telemetry import CostEstimator
from .gateway import (
    render_prompt_template,
    simulate_llm_response,
    simulate_input_output,
    call_openai_structured,
    load_output_guardrails,
    validate_output,
)
from .models import AuditResponse
from .logger import get_logger

logger = get_logger(__name__)

# Toggle para modo simulação
USE_MOCK = os.getenv("USE_MOCK", "true").lower() == "true"


# ============================================================================
# Supervisor Node - Orquestrador Central
# ============================================================================

def create_supervisor_node():
    """
    Factory para o nó Supervisor.
    
    O Supervisor é o orquestrador central do grafo. Ele analisa o estado
    atual e decide para qual agente/nó o fluxo deve seguir.
    
    Padrão Supervisor (Aula 04):
    - Centraliza decisões de roteamento
    - Usa Command API para navegação dinâmica
    - Mantém controle sobre o ciclo de vida da requisição
    
    Fluxo de Decisão:
    1. Guardrail não executado -> despacha para guardrail
    2. Guardrail BLOCKED -> despacha para telemetry (custo evitado)
    3. Audit não executado -> despacha para router (início do audit pipeline)
    4. Audit concluído -> despacha para telemetry (custo real)
    5. Tudo concluído -> END
    """
    def supervisor_node(
        state: GovernanceState,
    ) -> Command[Literal["guardrail", "router", "telemetry", "__end__"]]:
        
        logger.info(f"Supervisor: avaliando estado (current_agent={state.current_agent})")
        
        # Fase 1: Guardrail ainda não executado
        if state.guardrail_decision is None:
            logger.info("Supervisor -> Despachando para Guardrail")
            return Command(
                goto="guardrail",
                update={"current_agent": "guardrail"}
            )
        
        # Fase 2: Guardrail bloqueou a requisição
        if state.guardrail_decision == "BLOCKED":
            if state.cost_info is not None:
                logger.info("Supervisor -> Fluxo concluído (BLOCKED + telemetria OK)")
                return Command(goto=END)
            logger.info("Supervisor -> Despachando para Telemetry (custo evitado)")
            return Command(
                goto="telemetry",
                update={"current_agent": "telemetry"}
            )
        
        # Fase 3: Guardrail permitiu, audit pipeline não iniciado
        if state.audit_response is None:
            logger.info("Supervisor -> Despachando para Router (início audit pipeline)")
            return Command(
                goto="router",
                update={"current_agent": "audit"}
            )
        
        # Fase 4: Audit concluído, telemetria pendente
        # Verifica se telemetry já calculou estimated_cost (gateway pode ter setado cost_info parcial)
        cost_info = state.cost_info or {}
        if "estimated_cost" not in cost_info:
            logger.info("Supervisor -> Despachando para Telemetry (custo real)")
            return Command(
                goto="telemetry",
                update={"current_agent": "telemetry"}
            )
        
        # Fase 5: Tudo concluído
        logger.info("Supervisor -> Fluxo concluído (ALLOWED + audit + telemetria OK)")
        return Command(goto=END)
    
    return supervisor_node


# ============================================================================
# Guardrail Node - Validação de Entrada
# ============================================================================

def create_guardrail_node(guardrail: IntentGuardrail):
    """
    Factory para o nó Guardrail.
    
    Valida a intenção do usuário usando IntentGuardrail (2 camadas):
    - Camada 1: Pattern matching (custo zero)
    - Camada 2: LLM classification (custo baixo, gpt-4o-mini)
    
    Args:
        guardrail: Instância de IntentGuardrail configurada
    """
    def guardrail_node(state: GovernanceState) -> dict:
        logger.info("Guardrail Node: validando intenção do usuário")
        
        try:
            result = guardrail.validate_intent(state.user_request)
            decision = result.classification.intent_category
            
            logger.info(
                f"Guardrail Node: decisão={decision}, "
                f"camada={result.layer}, "
                f"confiança={result.classification.confidence:.2f}"
            )
            
            return {
                "guardrail_result": result,
                "guardrail_decision": decision,
                "messages": [
                    AIMessage(
                        content=(
                            f"Guardrail: {decision} "
                            f"(camada: {result.layer}, "
                            f"confiança: {result.classification.confidence:.2f})"
                        ),
                        name="guardrail_agent"
                    )
                ],
            }
        except Exception as e:
            logger.error(f"Erro no Guardrail Node: {e}", exc_info=True)
            return {
                "error": f"Erro no guardrail: {str(e)}",
                "guardrail_decision": "ALLOWED",  # Fail-open para não bloquear indevidamente
                "messages": [
                    AIMessage(
                        content=f"Guardrail: ERRO - {str(e)}, permitindo por fallback",
                        name="guardrail_agent"
                    )
                ],
            }
    
    return guardrail_node


# ============================================================================
# Router Node - Seleção de Modelo
# ============================================================================

def create_router_node(router: ModelRouter):
    """
    Factory para o nó Router.
    
    Seleciona o modelo LLM baseado na política de roteamento:
    - Tier platinum: gpt-4o (máxima qualidade)
    - Tier standard: dinâmico por complexidade
    - Tier budget: gpt-4o-mini (econômico)
    
    Args:
        router: Instância de ModelRouter configurada
    """
    def router_node(state: GovernanceState) -> dict:
        logger.info(f"Router Node: dept={state.department}, complexity={state.complexity}")
        
        try:
            selected_model = router.route_request(
                state.department,
                state.complexity
            )
            
            logger.info(f"Router Node: modelo selecionado = {selected_model}")
            
            return {
                "selected_model": selected_model,
                "messages": [
                    AIMessage(
                        content=f"Router: modelo selecionado = {selected_model}",
                        name="router_agent"
                    )
                ],
            }
        except Exception as e:
            logger.error(f"Erro no Router Node: {e}", exc_info=True)
            # Fallback: usar modelo econômico
            return {
                "selected_model": "gpt-4o-mini",
                "error": f"Erro no router: {str(e)}, usando fallback gpt-4o-mini",
                "messages": [
                    AIMessage(
                        content=f"Router: ERRO - {str(e)}, usando gpt-4o-mini por fallback",
                        name="router_agent"
                    )
                ],
            }
    
    return router_node


# ============================================================================
# Gateway Node - Chamada ao LLM
# ============================================================================

def create_gateway_node(use_mock: bool = True):
    """
    Factory para o nó Gateway.
    
    Chama o LLM (mock ou ChatOpenAI real) e retorna a resposta estruturada.
    Em modo real, usa ChatOpenAI com with_structured_output(AuditResponse).
    
    Args:
        use_mock: Se True, usa simulação. Se False, chama OpenAI real.
    """
    def gateway_node(state: GovernanceState) -> dict:
        model_name = state.selected_model or "gpt-4o-mini"
        logger.info(f"Gateway Node: chamando LLM ({model_name}), mock={use_mock}")
        
        try:
            if use_mock:
                # Modo simulação
                response_data = simulate_llm_response(model_name, state.user_request)
                input_chars, output_chars = simulate_input_output(
                    state.user_request, response_data
                )
                
                audit_response = AuditResponse(**response_data)
                
                return {
                    "audit_response": audit_response,
                    "cost_info": {
                        "mode": "mock",
                        "input_chars": input_chars,
                        "output_chars": output_chars,
                        "input_tokens": 0,
                        "output_tokens": 0,
                    },
                    "messages": [
                        AIMessage(
                            content=(
                                f"Gateway (mock): {audit_response.compliance_status} "
                                f"| risco={audit_response.risk_level}"
                            ),
                            name="gateway_agent"
                        )
                    ],
                }
            else:
                # Modo real: ChatOpenAI
                from langchain_openai import ChatOpenAI
                
                llm = ChatOpenAI(
                    model=model_name,
                    temperature=0.1,
                )
                
                prompt = render_prompt_template(state.user_request)
                audit_response, input_tokens, output_tokens = call_openai_structured(
                    llm, prompt
                )
                
                return {
                    "audit_response": audit_response,
                    "cost_info": {
                        "mode": "real",
                        "input_chars": 0,
                        "output_chars": 0,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    },
                    "messages": [
                        AIMessage(
                            content=(
                                f"Gateway (real): {audit_response.compliance_status} "
                                f"| risco={audit_response.risk_level} "
                                f"| tokens={input_tokens}+{output_tokens}"
                            ),
                            name="gateway_agent"
                        )
                    ],
                }
                
        except Exception as e:
            logger.error(f"Erro no Gateway Node: {e}", exc_info=True)
            return {
                "error": f"Erro no gateway: {str(e)}",
                "messages": [
                    AIMessage(
                        content=f"Gateway: ERRO - {str(e)}",
                        name="gateway_agent"
                    )
                ],
            }
    
    return gateway_node


# ============================================================================
# Safety Node - Validação de Output
# ============================================================================

def create_safety_node():
    """
    Factory para o nó Safety.
    
    Valida a resposta do LLM contra regras de output guardrail:
    - Tamanho da justificativa
    - Detecção de PII em respostas
    - Conteúdo bloqueado (senhas, credenciais)
    - Regras de negócio (risco CRITICAL)
    
    Defesa em Camadas:
    - Intent Guardrail -> Structured Output -> Output Guardrail
    """
    # Carregar regras de output guardrail uma vez
    output_guardrails = load_output_guardrails()
    
    def safety_node(state: GovernanceState) -> dict:
        logger.info("Safety Node: validando output do LLM")
        
        if state.audit_response is None:
            logger.warning("Safety Node: audit_response é None, pulando validação")
            return {
                "safety_passed": False,
                "safety_reason": "Sem resposta do auditor para validar",
                "messages": [
                    AIMessage(
                        content="Safety: SKIP - sem resposta para validar",
                        name="safety_agent"
                    )
                ],
            }
        
        passed, reason = validate_output(state.audit_response, output_guardrails)
        
        logger.info(f"Safety Node: passed={passed}, reason={reason}")
        
        return {
            "safety_passed": passed,
            "safety_reason": reason,
            "messages": [
                AIMessage(
                    content=f"Safety: {'PASSED' if passed else 'FAILED'} - {reason}",
                    name="safety_agent"
                )
            ],
        }
    
    return safety_node


# ============================================================================
# Telemetry Node - Cálculo de Custos (FinOps)
# ============================================================================

def create_telemetry_node(cost_estimator: CostEstimator):
    """
    Factory para o nó Telemetry.
    
    Calcula custos da operação (FinOps):
    - Se BLOCKED: calcula custo evitado
    - Se ALLOWED (mock): estima custo por caracteres
    - Se ALLOWED (real): calcula custo por tokens reais
    
    Args:
        cost_estimator: Instância de CostEstimator configurada
    """
    def telemetry_node(state: GovernanceState) -> dict:
        logger.info("Telemetry Node: calculando custos")
        
        try:
            # Caso 1: Requisição bloqueada pelo guardrail
            if state.guardrail_decision == "BLOCKED":
                cost_avoided = 0.0
                if state.guardrail_result:
                    cost_avoided = state.guardrail_result.cost_avoided
                
                cost_info = {
                    "mode": "blocked",
                    "model": "N/A (bloqueado pelo guardrail)",
                    "estimated_cost": 0.0,
                    "cost_avoided": cost_avoided,
                    "guardrail_tokens": state.guardrail_result.tokens_used if state.guardrail_result else 0,
                }
                
                logger.info(f"Telemetry: custo evitado = ${cost_avoided:.6f}")
                
                return {
                    "cost_info": cost_info,
                    "messages": [
                        AIMessage(
                            content=f"Telemetry: BLOCKED - custo evitado = ${cost_avoided:.6f}",
                            name="telemetry_agent"
                        )
                    ],
                }
            
            # Caso 2: Requisição processada
            model_name = state.selected_model or "gpt-4o-mini"
            existing_cost_info = state.cost_info or {}
            mode = existing_cost_info.get("mode", "mock")
            
            if mode == "real":
                # Tokens reais da API
                input_tokens = existing_cost_info.get("input_tokens", 0)
                output_tokens = existing_cost_info.get("output_tokens", 0)
                estimated_cost = cost_estimator.calculate_cost_from_tokens(
                    model_name, input_tokens, output_tokens
                )
            else:
                # Estimativa por caracteres (mock)
                input_chars = existing_cost_info.get("input_chars", 0)
                output_chars = existing_cost_info.get("output_chars", 0)
                estimated_cost = cost_estimator.calculate_cost(
                    model_name, input_chars, output_chars
                )
            
            # Custo do guardrail (se usado)
            guardrail_tokens = 0
            if state.guardrail_result:
                guardrail_tokens = state.guardrail_result.tokens_used
            
            cost_info = {
                **existing_cost_info,
                "model": model_name,
                "estimated_cost": estimated_cost,
                "cost_avoided": 0.0,
                "guardrail_tokens": guardrail_tokens,
            }
            
            logger.info(f"Telemetry: custo estimado = ${estimated_cost:.6f} ({model_name})")
            
            return {
                "cost_info": cost_info,
                "messages": [
                    AIMessage(
                        content=(
                            f"Telemetry: custo = ${estimated_cost:.6f} "
                            f"| modelo = {model_name}"
                        ),
                        name="telemetry_agent"
                    )
                ],
            }
            
        except Exception as e:
            logger.error(f"Erro no Telemetry Node: {e}", exc_info=True)
            return {
                "cost_info": {
                    "mode": "error",
                    "error": str(e),
                    "estimated_cost": 0.0,
                    "cost_avoided": 0.0,
                },
                "messages": [
                    AIMessage(
                        content=f"Telemetry: ERRO - {str(e)}",
                        name="telemetry_agent"
                    )
                ],
            }
    
    return telemetry_node
