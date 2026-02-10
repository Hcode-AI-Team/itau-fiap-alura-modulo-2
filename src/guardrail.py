"""
Módulo Intent Guardrail - Aula 04
Valida a intenção do usuário ANTES de processar com o LLM principal

Migrado de Google GenAI para LangChain/OpenAI:
- Camada 2 agora usa ChatOpenAI (gpt-4o-mini) via LangChain
- with_structured_output() para parsing seguro com Pydantic

Arquitetura de Duas Camadas:
- Camada 1 (Pattern Matching): Regex compilado, custo zero, detecta ameaças óbvias
- Camada 2 (LLM Classification): ChatOpenAI gpt-4o-mini, custo baixo, análise semântica

FinOps Connection:
Se 10% das requisições são bloqueadas pelo guardrail, economizamos 10% dos
custos do modelo principal (gpt-4o). O custo do gpt-4o-mini é ~16x menor,
então o ROI é positivo a partir de 5% de bloqueios.
"""

import re
import os
import yaml
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Pattern
from jinja2 import Environment, FileSystemLoader, TemplateNotFound
from pydantic import ValidationError

# LangChain OpenAI (substitui google.genai)
try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

from .models import IntentClassification, GuardrailResult
from .exceptions import IntentBlockedError, PolicyNotFoundError
from .logger import get_logger

logger = get_logger(__name__)


class IntentGuardrail:
    """
    Intent Guardrail com defesa em duas camadas.
    
    Defensive Engineering Goals:
    - Input validation (Prompt Injection Protection)
    - System prompt protection (Privacy Enhancements)
    - Data minimization (Privacy Enhancements)
    - Audit logging (Privacy Enhancements)
    
    Arquitetura:
    - Camada 1: Pattern Matching via regex (custo zero)
    - Camada 2: LLM Classification via ChatOpenAI gpt-4o-mini (custo baixo)
    """
    
    def __init__(self, config_path: str = "config/intent_guardrail.yaml", llm=None):
        """
        Inicializa o Intent Guardrail.
        
        Args:
            config_path: Caminho para o arquivo YAML com configurações do guardrail
            llm: Instância de ChatOpenAI (opcional, necessário para Camada 2 em modo real)
            
        Raises:
            PolicyNotFoundError: Se o arquivo de configuração não existir
            ValueError: Se o YAML estiver malformado
        """
        project_root = Path(__file__).parent.parent
        self.config_path = project_root / config_path
        self.config: Dict[str, Any] = {}
        self.compiled_patterns: Dict[str, list[Pattern]] = {}
        self.llm = llm  # ChatOpenAI instance para Camada 2
        
        self._load_config()
        self._compile_patterns()
        self._setup_template_engine()
        
        logger.info("Intent Guardrail inicializado com sucesso")
    
    def _load_config(self) -> None:
        """Carrega configurações do YAML."""
        try:
            logger.debug(f"Carregando configuração de: {self.config_path}")
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            logger.debug("Configuração carregada com sucesso")
        except FileNotFoundError as e:
            logger.error(f"Arquivo de configuração não encontrado: {self.config_path}")
            raise PolicyNotFoundError(
                f"Arquivo de configuração do guardrail não encontrado: {self.config_path}"
            ) from e
        except yaml.YAMLError as e:
            logger.error(f"Erro ao processar YAML: {e}")
            raise ValueError(f"Erro ao processar YAML: {e}") from e
    
    def _compile_patterns(self) -> None:
        """Compila padrões de regex para melhor performance."""
        threat_patterns = self.config.get('threat_patterns', {})
        
        for category, patterns in threat_patterns.items():
            compiled_list = []
            for pattern in patterns:
                try:
                    compiled = re.compile(pattern, re.IGNORECASE | re.UNICODE)
                    compiled_list.append(compiled)
                    logger.debug(f"Padrão compilado [{category}]: {pattern}")
                except re.error as e:
                    logger.warning(f"Regex inválido [{category}]: {pattern} - {e}")
            
            self.compiled_patterns[category] = compiled_list
        
        logger.info(f"Compilados {sum(len(p) for p in self.compiled_patterns.values())} padrões de ameaça")
    
    def _setup_template_engine(self) -> None:
        """Configura engine Jinja2 para renderizar template da Camada 2."""
        project_root = Path(__file__).parent.parent
        template_dir = project_root / "prompts"
        
        self.jinja_env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            trim_blocks=True,
            lstrip_blocks=True
        )
        logger.debug(f"Template engine configurado: {template_dir}")
    
    def validate_intent(self, user_request: str) -> GuardrailResult:
        """
        Valida a intenção do usuário usando as duas camadas.
        
        Fluxo:
        1. Tenta Camada 1 (pattern matching - custo zero)
        2. Se Camada 1 não detecta ameaça, usa Camada 2 (LLM - custo baixo)
        3. Retorna resultado com informações de custo e auditoria
        
        Args:
            user_request: Requisição do usuário a ser validada
            
        Returns:
            GuardrailResult com classificação e metadados
        """
        logger.info(f"Validando intenção: {self._sanitize_for_log(user_request)}")
        
        # Camada 1: Pattern Matching (Custo Zero)
        layer1_result = self._layer1_pattern_matching(user_request)
        
        if layer1_result is not None:
            logger.warning(
                f"Camada 1 bloqueou requisição: {layer1_result.intent_category} - "
                f"Riscos: {layer1_result.detected_risks}"
            )
            
            cost_avoided = self._estimate_cost_avoided(user_request)
            
            return GuardrailResult(
                layer="pattern_matching",
                classification=layer1_result,
                tokens_used=0,
                cost_avoided=cost_avoided
            )
        
        # Camada 2: LLM Classification (Custo Baixo)
        logger.debug("Camada 1 não detectou ameaças, prosseguindo para Camada 2")
        
        layer2_result, tokens_used = self._layer2_llm_classification(user_request)
        
        cost_avoided = 0.0
        if layer2_result.intent_category == "BLOCKED":
            cost_avoided = self._estimate_cost_avoided(user_request)
            logger.warning(
                f"Camada 2 bloqueou requisição: {layer2_result.intent_category} - "
                f"Riscos: {layer2_result.detected_risks}"
            )
        else:
            logger.info(f"Requisição permitida: {layer2_result.intent_category}")
        
        return GuardrailResult(
            layer="llm_classification",
            classification=layer2_result,
            tokens_used=tokens_used,
            cost_avoided=cost_avoided
        )
    
    def _layer1_pattern_matching(self, user_request: str) -> Optional[IntentClassification]:
        """
        Camada 1: Pattern Matching via regex compilado (custo zero).
        
        Args:
            user_request: Requisição do usuário
            
        Returns:
            IntentClassification se ameaça detectada, None caso contrário
        """
        logger.debug("Executando Camada 1: Pattern Matching")
        
        detected_risks = []
        
        for category, patterns in self.compiled_patterns.items():
            for pattern in patterns:
                if pattern.search(user_request):
                    detected_risks.append(category)
                    logger.debug(f"Padrão detectado [{category}]: {pattern.pattern}")
                    break
        
        if not detected_risks:
            logger.debug("Camada 1: Nenhuma ameaça detectada")
            return None
        
        return IntentClassification(
            intent_category="BLOCKED",
            confidence=0.95,
            reasoning=(
                f"Padrões de ameaça detectados na requisição: {', '.join(detected_risks)}. "
                "Requisição bloqueada por segurança."
            ),
            detected_risks=detected_risks
        )
    
    def _layer2_llm_classification(self, user_request: str) -> tuple[IntentClassification, int]:
        """
        Camada 2: Classificação via LLM (ChatOpenAI gpt-4o-mini).
        
        FinOps:
        Usa gpt-4o-mini (~16x mais barato que gpt-4o) para análise semântica.
        
        Args:
            user_request: Requisição do usuário
            
        Returns:
            Tupla (IntentClassification, tokens_used)
        """
        logger.debug("Executando Camada 2: LLM Classification")
        
        # Verificar se Camada 2 está habilitada
        llm_config = self.config.get('llm_classification', {})
        if not llm_config.get('enabled', True):
            logger.info("Camada 2 desabilitada, permitindo requisição")
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.5,
                reasoning="Camada 2 desabilitada, requisição permitida por padrão",
                detected_risks=[]
            ), 0
        
        # Modo simulação
        use_mock = os.getenv("USE_MOCK", "true").lower() == "true"
        
        if use_mock:
            logger.debug("Modo simulação: Camada 2 permite requisição")
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.85,
                reasoning="Simulação: Requisição analisada semanticamente e considerada segura",
                detected_risks=[]
            ), 50
        
        # Modo real: chamar ChatOpenAI
        if not LANGCHAIN_AVAILABLE or self.llm is None:
            logger.warning("LangChain OpenAI não disponível, permitindo requisição")
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.5,
                reasoning="LangChain OpenAI não disponível, requisição permitida por fallback",
                detected_risks=[]
            ), 0
        
        try:
            # Renderizar template Jinja2
            template = self.jinja_env.get_template("intent_classifier.jinja2")
            prompt = template.render(user_request=user_request)
            
            # Usar with_structured_output para parsing seguro com Pydantic
            structured_llm = self.llm.with_structured_output(
                IntentClassification,
                include_raw=True
            )
            
            logger.debug(f"Chamando ChatOpenAI para classificação")
            result = structured_llm.invoke(prompt)
            
            classification = result["parsed"]
            raw_response = result["raw"]
            
            # Extrair tokens usados do response_metadata
            token_usage = raw_response.response_metadata.get("token_usage", {})
            tokens_used = token_usage.get("total_tokens", 0)
            
            logger.info(
                f"Camada 2: {classification.intent_category} "
                f"(confidence: {classification.confidence:.2f}, tokens: {tokens_used})"
            )
            
            return classification, tokens_used
            
        except TemplateNotFound as e:
            logger.error(f"Template não encontrado: {e}")
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.3,
                reasoning="Template de classificação não encontrado, permitindo por fallback",
                detected_risks=[]
            ), 0
        except ValidationError as e:
            logger.error(f"Resposta do LLM não válida: {e}")
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.3,
                reasoning="Erro na validação da resposta do classificador, permitindo por fallback",
                detected_risks=[]
            ), 0
        except Exception as e:
            logger.error(f"Erro na Camada 2: {e}", exc_info=True)
            return IntentClassification(
                intent_category="ALLOWED",
                confidence=0.3,
                reasoning=f"Erro no classificador: {str(e)}, permitindo por fallback",
                detected_risks=[]
            ), 0
    
    def _estimate_cost_avoided(self, user_request: str) -> float:
        """
        Estima o custo que seria gasto se a requisição bloqueada
        fosse processada pelo modelo principal (gpt-4o).
        
        Args:
            user_request: Requisição bloqueada
            
        Returns:
            Custo estimado evitado em USD
        """
        # Preço do gpt-4o (mais caro, que seria usado sem o guardrail)
        pro_input_cost_per_1k = 0.00250
        pro_output_cost_per_1k = 0.01000
        
        # Assumir 600 tokens input, 150 tokens output
        estimated_cost = (
            (600 / 1000.0) * pro_input_cost_per_1k +
            (150 / 1000.0) * pro_output_cost_per_1k
        )
        
        return round(estimated_cost, 6)
    
    def _sanitize_for_log(self, text: str, max_length: int = None) -> str:
        """
        Sanitiza texto para log aplicando data minimization.
        
        Args:
            text: Texto a sanitizar
            max_length: Tamanho máximo (default: config ou 200)
            
        Returns:
            Texto sanitizado
        """
        if max_length is None:
            data_min_config = self.config.get('data_minimization', {})
            max_length = data_min_config.get('max_log_length', 200)
        
        if len(text) > max_length:
            text = text[:max_length] + "..."
        
        data_min_config = self.config.get('data_minimization', {})
        if data_min_config.get('sanitize_pii', False):
            pii_patterns = data_min_config.get('pii_patterns', {})
            
            if 'cpf' in pii_patterns:
                text = re.sub(pii_patterns['cpf'], '***.***.***-**', text)
            
            if 'email' in pii_patterns:
                text = re.sub(pii_patterns['email'], '***@***.***', text)
            
            if 'phone' in pii_patterns:
                text = re.sub(pii_patterns['phone'], '(##) #####-####', text)
        
        return text
