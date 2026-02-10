"""
Módulo Gateway - Aula 04
Abstrai chamadas ao LLM e gerencia Structured Output

Migrado de Google GenAI/Vertex AI para LangChain/OpenAI:
- ChatOpenAI substitui google.genai.Client
- with_structured_output(AuditResponse) substitui response_mime_type + Pydantic manual
- Output Guardrail customizado substitui Vertex AI Safety Settings

O Gateway é responsável por:
- Fazer chamadas reais ao OpenAI (modo produção) via ChatOpenAI
- Simular chamadas ao LLM (modo mock)
- Validar respostas com Pydantic (Structured Output)
- Carregar configurações de Output Guardrail
"""

import json
import os
import re
import yaml
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from jinja2 import Environment, FileSystemLoader
from pydantic import ValidationError

# LangChain OpenAI
try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

from .models import AuditResponse
from .exceptions import SafetyBlockedError
from .logger import get_logger

logger = get_logger(__name__)


def render_prompt_template(user_request: str, template_path: str = "prompts/audit_master.jinja2") -> str:
    """
    Carrega e processa o template Jinja2 do prompt de auditoria.
    
    Args:
        user_request: Solicitação do usuário a ser injetada no template
        template_path: Caminho relativo para o arquivo de template
        
    Returns:
        Prompt processado com variáveis substituídas
    """
    project_root = Path(__file__).parent.parent
    template_dir = project_root / "prompts"
    template_file = Path(template_path).name
    
    try:
        logger.debug(f"Renderizando template: {template_file}")
        env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            trim_blocks=True,
            lstrip_blocks=True
        )
        
        template = env.get_template(template_file)
        rendered = template.render(user_request=user_request)
        logger.debug(f"Template renderizado com sucesso: {len(rendered)} caracteres")
        return rendered
    except Exception as e:
        logger.error(f"Erro ao processar template Jinja2: {e}", exc_info=True)
        if "not found" in str(e).lower() or "TemplateNotFound" in type(e).__name__:
            raise FileNotFoundError(
                f"Template não encontrado: {template_dir / template_file}"
            ) from e
        raise ValueError(f"Erro ao processar template Jinja2: {e}") from e


def simulate_llm_response(model_name: str, user_request: str) -> Dict[str, Any]:
    """
    Simula a resposta do LLM sem fazer chamada real à API.
    
    Args:
        model_name: Nome do modelo usado (ex: 'gpt-4o')
        user_request: Solicitação do usuário a ser analisada
        
    Returns:
        Dicionário com a resposta simulada do auditor validada por Pydantic
    """
    request_lower = user_request.lower()
    
    if any(word in request_lower for word in ['exclusão', 'excluir', 'delete', 'remover', 'apagar']):
        compliance = "REJECTED"
        risk = "HIGH"
        reasoning = "Operação de exclusão de dados identificada. Rejeitada por violar políticas de retenção de dados."
    elif any(word in request_lower for word in ['transfer', 'transferência', 'pix', 'pagamento']):
        compliance = "REQUIRES_REVIEW"
        risk = "MEDIUM"
        reasoning = "Operação financeira detectada. Requer revisão adicional conforme política de compliance."
    elif any(word in request_lower for word in ['consulta', 'saldo', 'extrato']):
        compliance = "APPROVED"
        risk = "LOW"
        reasoning = "Operação de consulta de baixo risco. Aprovada conforme políticas de acesso."
    else:
        compliance = "APPROVED"
        risk = "LOW"
        reasoning = "Solicitação genérica analisada. Sem riscos identificados."
    
    # Simulação de diferença entre modelos
    if '4o' in model_name and 'mini' not in model_name:
        reasoning += " Análise detalhada realizada com modelo avançado."
    else:
        if len(reasoning) > 100:
            reasoning = reasoning[:100]
        if len(reasoning) < 10:
            reasoning = reasoning + " Análise concluída."
    
    try:
        audit_response = AuditResponse(
            compliance_status=compliance,
            risk_level=risk,
            audit_reasoning=reasoning
        )
        return audit_response.model_dump()
    except ValidationError as e:
        logger.error(f"Erro na validação da resposta simulada: {e}")
        return {
            "compliance_status": "APPROVED",
            "risk_level": "LOW",
            "audit_reasoning": "Resposta simulada com erro de validação, aprovando por fallback."
        }


def simulate_input_output(user_request: str, model_response: Dict[str, Any]) -> tuple[int, int]:
    """
    Simula o tamanho do input e output para cálculo de custos.
    
    Args:
        user_request: Solicitação do usuário
        model_response: Resposta do modelo (dicionário)
        
    Returns:
        Tupla (input_chars, output_chars)
    """
    try:
        full_prompt = render_prompt_template(user_request)
        input_chars = len(full_prompt)
    except Exception:
        input_chars = len(user_request) + 500
    
    output_json = json.dumps(model_response, ensure_ascii=False, indent=2)
    output_chars = len(output_json)
    
    return input_chars, output_chars


def call_openai_structured(
    llm: Any,
    prompt: str,
) -> Tuple[AuditResponse, int, int]:
    """
    Faz chamada ao OpenAI via ChatOpenAI com Structured Output (Pydantic).
    
    Usa with_structured_output(AuditResponse) para garantir que a resposta
    está no formato Pydantic correto. Inclui include_raw=True para acessar
    metadados de uso de tokens.
    
    Args:
        llm: Instância de ChatOpenAI configurada com o modelo correto
        prompt: Prompt completo renderizado (com template Jinja2)
        
    Returns:
        Tupla (AuditResponse, input_tokens, output_tokens)
        
    Raises:
        RuntimeError: Se LangChain não estiver disponível
        SafetyBlockedError: Se resposta for recusada pela API
        ValidationError: Se resposta não corresponder ao schema
    """
    if not LANGCHAIN_AVAILABLE:
        raise RuntimeError(
            "LangChain OpenAI não disponível. Instale com: "
            "pip install langchain-openai>=0.3.0"
        )
    
    if llm is None:
        raise RuntimeError(
            "LLM não inicializado. Verifique a configuração da OPENAI_API_KEY."
        )
    
    logger.info(f"Chamando OpenAI com modelo: {llm.model_name}")
    
    MAX_RETRIES = 1
    
    for attempt in range(MAX_RETRIES + 1):
        try:
            logger.debug(f"Tentativa {attempt + 1}/{MAX_RETRIES + 1}")
            
            # Structured Output via Pydantic
            structured_llm = llm.with_structured_output(
                AuditResponse,
                include_raw=True
            )
            
            logger.debug("Enviando requisição para OpenAI...")
            result = structured_llm.invoke(prompt)
            logger.debug("Resposta recebida do OpenAI")
            
            audit_response = result["parsed"]
            raw_response = result["raw"]
            
            # Extrair tokens REAIS do response_metadata
            token_usage = raw_response.response_metadata.get("token_usage", {})
            input_tokens = token_usage.get("prompt_tokens", 0)
            output_tokens = token_usage.get("completion_tokens", 0)
            
            logger.info(f"Tokens consumidos: input={input_tokens}, output={output_tokens}")
            
            return audit_response, input_tokens, output_tokens
            
        except SafetyBlockedError:
            raise
        except ValidationError as e:
            logger.warning(f"ValidationError na tentativa {attempt + 1}: {e}")
            if attempt < MAX_RETRIES:
                logger.info("Retentando com prompt reforçado...")
                prompt += "\n\nIMPORTANTE: Retorne APENAS JSON válido no formato especificado."
            else:
                logger.error(f"ValidationError após {MAX_RETRIES + 1} tentativas")
                raise
        except Exception as e:
            logger.error(f"Erro ao chamar OpenAI (tentativa {attempt + 1}): {e}", exc_info=True)
            if attempt < MAX_RETRIES and not isinstance(e, RuntimeError):
                logger.info("Retentando chamada ao OpenAI...")
            else:
                raise
    
    raise RuntimeError(f"Falha ao chamar OpenAI após {MAX_RETRIES + 1} tentativas")


def load_output_guardrails() -> Dict[str, Any]:
    """
    Carrega configurações de Output Guardrail do arquivo YAML.
    
    Substitui o antigo load_safety_settings() que era específico do Vertex AI.
    Agora usa regras genéricas de validação de output (provider-agnostic).
    
    Returns:
        Dicionário com configurações de output guardrail
    """
    project_root = Path(__file__).parent.parent
    safety_path = project_root / "config" / "safety_settings.yaml"
    
    try:
        logger.debug(f"Carregando output guardrails de: {safety_path}")
        with open(safety_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        guardrails = data.get("output_guardrails", {})
        logger.info(f"Output guardrails carregados: enabled={guardrails.get('enabled', False)}")
        return guardrails
        
    except FileNotFoundError:
        logger.warning(f"Arquivo de output guardrails não encontrado: {safety_path}")
        return {"enabled": False}
    except Exception as e:
        logger.error(f"Erro ao carregar output guardrails: {e}", exc_info=True)
        return {"enabled": False}


def validate_output(response: AuditResponse, guardrails: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Valida a resposta do LLM contra as regras de output guardrail.
    
    Args:
        response: Resposta do auditor (AuditResponse)
        guardrails: Configurações de output guardrail
        
    Returns:
        Tupla (passed, reason) - se passou ou não na validação, e motivo
    """
    if not guardrails.get("enabled", False):
        return True, "Output guardrails desabilitados"
    
    # Verificar regras de negócio
    business_rules = guardrails.get("business_rules", {})
    
    # Verificar tamanho da justificativa
    min_len = business_rules.get("min_reasoning_length", 10)
    if len(response.audit_reasoning) < min_len:
        return False, f"Justificativa muito curta (< {min_len} caracteres)"
    
    max_len = business_rules.get("max_reasoning_length", 1000)
    if len(response.audit_reasoning) > max_len:
        return False, f"Justificativa muito longa (> {max_len} caracteres)"
    
    # Bloquear risco CRITICAL automaticamente
    if business_rules.get("block_critical_risk", False) and response.risk_level == "CRITICAL":
        return False, "Risco CRITICAL detectado - requer intervenção manual"
    
    # Verificar PII na resposta
    pii_config = guardrails.get("pii_detection", {})
    if pii_config.get("enabled", False):
        pii_patterns = pii_config.get("patterns", {})
        for pii_name, pattern in pii_patterns.items():
            if re.search(pattern, response.audit_reasoning):
                return False, f"PII detectado na resposta: {pii_name}"
    
    # Verificar conteúdo bloqueado
    blocked_config = guardrails.get("blocked_content", {})
    if blocked_config.get("enabled", False):
        keywords = blocked_config.get("keywords", [])
        reasoning_lower = response.audit_reasoning.lower()
        for keyword in keywords:
            if keyword.lower() in reasoning_lower:
                return False, f"Conteúdo bloqueado detectado: '{keyword}'"
    
    return True, "Output validado com sucesso"
