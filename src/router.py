"""
Módulo de Roteamento de Modelos - Aula 04
Implementa a lógica de decisão baseada em Tier e Complexidade

Migrado de Gemini (Vertex AI) para OpenAI:
- gemini-2.5-pro   -> gpt-4o       (modelo premium)
- gemini-2.5-flash -> gpt-4o-mini  (modelo econômico)

Arquitetura:
- Router: Decide qual modelo usar baseado em política configurável
- Gateway: Abstrai a chamada ao modelo (agora via ChatOpenAI / LangGraph)
- Policy: Configuração YAML que define regras de roteamento

Benefícios do padrão Router-Gateway:
- FinOps: Otimização de custos sem alterar código
- Flexibilidade: Mudanças de política não requerem deploy
- Testabilidade: Fácil testar diferentes cenários de roteamento
- Auditoria: Mudanças em políticas são rastreáveis no Git
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import ValidationError

from .models import ModelPolicy, DepartmentConfig
from .exceptions import (
    PolicyValidationError,
    PolicyNotFoundError,
    DepartmentNotFoundError,
    InvalidComplexityError
)
from .logger import get_logger

logger = get_logger(__name__)


class ModelRouter:
    """
    Roteador de modelos LLM baseado em política configurável.
    
    Lógica de Roteamento:
    - Tier 'platinum': Sempre gpt-4o (máxima qualidade, maior custo)
    - Tier 'standard': Decisão dinâmica por complexidade (equilíbrio)
    - Tier 'budget': Sempre gpt-4o-mini (menor custo, boa qualidade)
    
    Impacto Financeiro (OpenAI):
    - gpt-4o:      $2.50/1M input, $10.00/1M output
    - gpt-4o-mini: $0.15/1M input, $0.60/1M output
    - Diferença: gpt-4o é ~16x mais caro que gpt-4o-mini!
    """
    
    def __init__(self, policy_path: str = "config/model_policy.yaml"):
        """
        Inicializa o roteador carregando a política do YAML.
        
        Args:
            policy_path: Caminho para o arquivo YAML com política de roteamento
        """
        project_root = Path(__file__).parent.parent
        self.policy_path = project_root / policy_path
        self.policy: Optional[ModelPolicy] = None
        self.departments: Dict[str, DepartmentConfig] = {}
        self._load_policy()
    
    def _load_policy(self) -> None:
        """
        Carrega e valida a política de roteamento do arquivo YAML.
        
        Raises:
            PolicyNotFoundError: Se o arquivo de política não existir
            PolicyValidationError: Se o YAML estiver malformado ou inválido
        """
        try:
            logger.debug(f"Carregando política de: {self.policy_path}")
            with open(self.policy_path, 'r', encoding='utf-8') as f:
                policy_data = yaml.safe_load(f)
            logger.debug("YAML carregado com sucesso")
        except FileNotFoundError as e:
            logger.error(f"Arquivo de política não encontrado: {self.policy_path}")
            raise PolicyNotFoundError(
                f"Arquivo de política não encontrado: {self.policy_path}"
            ) from e
        except yaml.YAMLError as e:
            logger.error(f"Erro ao processar YAML: {e}")
            raise ValueError(f"Erro ao processar YAML: {e}") from e
        
        try:
            logger.debug("Validando política com Pydantic")
            self.policy = ModelPolicy(**policy_data)
            self.departments = self.policy.departments
            logger.info(f"Política validada: {len(self.departments)} departamentos configurados")
        except ValidationError as e:
            logger.error(f"Erro de validação Pydantic: {e}")
            raise PolicyValidationError(
                f"Erro ao validar política: {e}. "
                "Verifique se o YAML está no formato correto."
            ) from e
        except Exception as e:
            logger.error(f"Erro inesperado ao validar política: {e}", exc_info=True)
            raise PolicyValidationError(
                f"Erro inesperado ao validar política: {e}"
            ) from e
    
    def route_request(self, department: str, complexity_score: float) -> str:
        """
        Determina qual modelo usar baseado no departamento e complexidade.
        
        Lógica de decisão por tier:
        - Tier 'platinum': Sempre usa gpt-4o
        - Tier 'standard': Usa gpt-4o-mini se complexidade < threshold, senão gpt-4o
        - Tier 'budget': Sempre usa gpt-4o-mini
        
        Args:
            department: Nome do departamento (ex: 'legal_dept')
            complexity_score: Score de complexidade (0.0 a 1.0)
            
        Returns:
            Nome do modelo a ser usado (ex: 'gpt-4o')
            
        Raises:
            DepartmentNotFoundError: Se o departamento não estiver na política
            InvalidComplexityError: Se complexity_score estiver fora do range válido
        """
        logger.debug(f"Roteando requisição: dept={department}, complexity={complexity_score}")
        
        if department not in self.departments:
            logger.warning(f"Departamento não encontrado: {department}")
            raise DepartmentNotFoundError(
                f"Departamento '{department}' não encontrado na política"
            )
        
        if not 0.0 <= complexity_score <= 1.0:
            logger.warning(f"Complexity score inválido: {complexity_score}")
            raise InvalidComplexityError(
                f"complexity_score deve estar entre 0.0 e 1.0, recebido: {complexity_score}"
            )
        
        dept_config = self.departments[department]
        tier = dept_config.tier
        threshold = dept_config.complexity_threshold
        
        # Tier Platinum: Sempre usa gpt-4o (máxima qualidade)
        if tier == 'platinum':
            model = 'gpt-4o'
            logger.info(f"Tier platinum selecionado: {model}")
            return model
        
        # Tier Budget: Sempre usa gpt-4o-mini (otimização de custos)
        if tier == 'budget':
            model = 'gpt-4o-mini'
            logger.info(f"Tier budget selecionado: {model}")
            return model
        
        # Tier Standard: Decisão dinâmica baseada em complexidade
        if tier == 'standard':
            if threshold is None:
                logger.error(f"Tier standard sem threshold: {department}")
                raise PolicyValidationError(
                    f"Departamento '{department}' (tier standard) requer complexity_threshold"
                )
            
            if complexity_score < threshold:
                model = 'gpt-4o-mini'
                logger.info(f"Tier standard (complexidade baixa): {model}")
            else:
                model = 'gpt-4o'
                logger.info(f"Tier standard (complexidade alta): {model}")
            return model
        
        # Fallback: Tier não mapeado
        logger.error(f"Tier não suportado: {tier} para {department}")
        raise PolicyValidationError(
            f"Tier '{tier}' não suportado para departamento '{department}'"
        )
