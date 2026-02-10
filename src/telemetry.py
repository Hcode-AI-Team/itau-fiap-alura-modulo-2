"""
Módulo de Telemetria e FinOps - Aula 04
Responsável por calcular custos de operação baseado em uso de tokens

Migrado para OpenAI (gpt-4o / gpt-4o-mini):
- Encoding atualizado para o200k_base (GPT-4o)
- Pricing carregado do YAML (model_policy.yaml) com valores OpenAI
- Suporta tokens reais da API e estimativa via tiktoken

Arquitetura:
- Desacopla cálculo de custos do código de roteamento
- Permite diferentes estratégias de pricing sem alterar código
- Facilita análise de custos e otimização (FinOps)

Uso:
    estimator = CostEstimator()
    cost = estimator.calculate_cost('gpt-4o', 1000, 500)
    # Retorna custo em USD com 6 casas decimais
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import ValidationError

# Importação condicional: tiktoken para contagem precisa, fallback para aproximação
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    import warnings
    warnings.warn(
        "tiktoken não instalado. Usando aproximação de tokens (menos precisa). "
        "Instale com: pip install tiktoken"
    )

from .models import ModelPolicy, PricingModel
from .exceptions import (
    PolicyValidationError,
    PolicyNotFoundError,
    ModelNotFoundError
)
from .logger import get_logger

logger = get_logger(__name__)


class CostEstimator:
    """
    Calculadora de custos para operações com modelos LLM.
    
    FinOps (Financial Operations) - Aula 04:
    Monitora custos em tempo real e compara modelos OpenAI.
    
    Comparativo Prático:
    - gpt-4o-mini: ~$0.15/1M input, ~$0.60/1M output
    - gpt-4o:      ~$2.50/1M input, ~$10.00/1M output
    Diferença: gpt-4o é ~16x mais caro que gpt-4o-mini!
    """
    
    # ------------------------------------------------------------------------
    # Configuração de Tokenização
    # ------------------------------------------------------------------------
    # IMPORTANTE - Aula 01: Por que tokenização precisa?
    # 
    # 1. Custos são cobrados por TOKEN, não por caractere
    # 2. 1 token ≠ 1 caractere (varia por idioma e modelo)
    # 3. Aproximação "4 chars = 1 token" pode errar em ±30%
    # 4. Erro na contagem = erro no cálculo de custos = FinOps impreciso
    #
    # Solução: Usar tiktoken (encoding do modelo Gemini) para contagem precisa
    # Fallback: Aproximação quando tiktoken não disponível (apenas para demo)
    
    # Encoding para modelos GPT-4o da OpenAI
    # o200k_base é o encoding nativo dos modelos GPT-4o e GPT-4o-mini
    # Em produção, a API OpenAI retorna tokens reais na resposta (usage)
    _ENCODING_NAME = "o200k_base"
    
    # Aproximação de fallback (usada apenas se tiktoken não disponível)
    # Baseada em média empírica: português/inglês ≈ 3.5-4.5 chars/token
    CHARS_PER_TOKEN_FALLBACK = 4
    
    def __init__(self, policy_path: str = "config/model_policy.yaml"):
        """
        Inicializa o estimador carregando a política de preços do YAML.
        
        🏗️ Estrutura ADK - Aula 01:
        A política está em config/ seguindo o padrão ADK (Agent Development Kit):
        - config/: Configurações (políticas, safety settings)
        - prompts/: Templates de prompts (versionamento)
        - tools/: Ferramentas do agente (será usado nas aulas futuras)
        
        Esta separação permite:
        - Mudanças sem alterar código
        - Versionamento de configurações
        - Auditoria de mudanças (Git)
        
        Args:
            policy_path: Caminho para o arquivo YAML com política de preços
        """
        # Resolver caminho relativo à raiz do projeto
        project_root = Path(__file__).parent.parent
        self.policy_path = project_root / policy_path
        self.policy: Optional[ModelPolicy] = None
        self.pricing: Dict[str, PricingModel] = {}
        
        # Inicializar encoder de tokens (tiktoken)
        self._init_token_encoder()
        
        self._load_pricing()
    
    def _init_token_encoder(self) -> None:
        """
        Inicializa o encoder de tokens para contagem precisa.
        
        🎯 Aula 01 - Tokenização Precisa:
        Usa tiktoken para contar tokens com precisão, essencial para
        cálculo correto de custos (FinOps). Sem isso, erros de ±30%
        são comuns, tornando a análise financeira imprecisa.
        
        Em produção com Vertex AI, a API retorna usage_metadata com
        tokens reais, mas tiktoken permite estimativa antes da chamada.
        """
        self.token_encoder = None
        
        if TIKTOKEN_AVAILABLE:
            try:
                # Cl100k_base é o encoding usado por modelos modernos
                # É uma boa aproximação para Gemini (encoding exato seria específico)
                self.token_encoder = tiktoken.get_encoding(self._ENCODING_NAME)
                logger.info("Token encoder inicializado (tiktoken)")
            except Exception as e:
                logger.warning(f"Erro ao inicializar tiktoken: {e}. Usando fallback.")
                self.token_encoder = None
        else:
            logger.warning(
                "tiktoken não disponível. Usando aproximação de fallback. "
                "Para precisão, instale: pip install tiktoken"
            )
    
    def _load_pricing(self) -> None:
        """
        Carrega e valida a seção de pricing do arquivo YAML de política.
        
        Este método carrega o YAML, valida com Pydantic e extrai a seção
        'pricing' com preços por modelo (input/output separados).
        
        🏗️ Validação Pydantic - Aula 03:
        A validação robusta com Pydantic será expandida na Aula 03 para
        validar respostas JSON do LLM. Aqui validamos a configuração,
        lá validaremos o output do modelo.
        
        Raises:
            FileNotFoundError: Se o arquivo de política não existir
            ValueError: Se o YAML estiver malformado ou inválido
            ValidationError: Se a estrutura não corresponder ao schema Pydantic
        """
        try:
            logger.debug(f"Carregando política de preços de: {self.policy_path}")
            with open(self.policy_path, 'r', encoding='utf-8') as f:
                policy_data = yaml.safe_load(f)
            logger.debug("YAML de preços carregado com sucesso")
        except FileNotFoundError as e:
            logger.error(f"Arquivo de política não encontrado: {self.policy_path}")
            raise PolicyNotFoundError(
                f"Arquivo de política não encontrado: {self.policy_path}"
            ) from e
        except yaml.YAMLError as e:
            logger.error(f"Erro ao processar YAML: {e}")
            raise ValueError(f"Erro ao processar YAML: {e}") from e
        
        # Validação com Pydantic
        try:
            logger.debug("Validando política de preços com Pydantic")
            self.policy = ModelPolicy(**policy_data)
            self.pricing = self.policy.pricing
            logger.info(f"Política de preços validada: {len(self.pricing)} modelos configurados")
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
    
    def _count_tokens(self, text: str) -> int:
        """
        Conta tokens em um texto usando método preciso ou aproximação.
        
        🎯 Aula 01 - FinOps Preciso:
        Esta função é crítica para cálculo correto de custos. Erros aqui
        se propagam para toda a análise financeira.
        
        Métodos (em ordem de precisão):
        1. tiktoken (preciso): Usa encoding real do modelo
        2. Aproximação (fallback): 4 chars ≈ 1 token (pode errar ±30%)
        
        📊 Exemplo de impacto:
        - Texto: "Preciso revisar o contrato" (30 chars)
        - tiktoken: ~8 tokens
        - Aproximação: 30/4 = 7.5 tokens
        - Erro: ~6% (aceitável para demo, inaceitável para produção)
        
        Args:
            text: Texto para contar tokens
            
        Returns:
            Número de tokens (preciso se tiktoken disponível, aproximado caso contrário)
        """
        if self.token_encoder is not None:
            # Método preciso: usa encoding real
            try:
                tokens = self.token_encoder.encode(text)
                return len(tokens)
            except Exception as e:
                logger.warning(f"Erro ao contar tokens com tiktoken: {e}. Usando fallback.")
        
        # Método de fallback: aproximação por caracteres
        # Aproximação conservadora: assume 4 chars/token (média para português/inglês)
        # Nota: Esta aproximação pode errar em ±30% dependendo do conteúdo
        char_count = len(text)
        tokens_approx = max(1, char_count // self.CHARS_PER_TOKEN_FALLBACK)
        
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"Tokenização por aproximação: {char_count} chars → ~{tokens_approx} tokens "
                f"(precisão: ±30% estimado)"
            )
        
        return tokens_approx
    
    def calculate_cost(
        self, 
        model_name: str, 
        input_chars: int, 
        output_chars: int
    ) -> float:
        """
        Calcula o custo total de uma operação com o modelo.
        
        🎯 Aula 01 - FinOps em Tempo Real:
        Este é o coração da demonstração: calcular custos em tempo real
        para comparar modelos e otimizar gastos.
        
        📊 Fórmula de Custo:
        Custo = (input_tokens / 1000) * preço_input_por_1k + 
                (output_tokens / 1000) * preço_output_por_1k
        
        💡 Exemplo Prático (Aula 01):
        Requisição: 1000 tokens input, 500 tokens output
        - Flash: (1000/1000)*$0.075 + (500/1000)*$0.30 = $0.225
        - Pro:   (1000/1000)*$1.25 + (500/1000)*$5.00 = $3.75
        Diferença: Pro é 16.7x mais caro!
        
        📚 Conexão Aula 03:
        Na Aula 03, quando integrarmos com Vertex AI real, a API retornará
        usage_metadata com tokens exatos. Por enquanto, estimamos com tiktoken.
        
        Args:
            model_name: Nome do modelo (ex: 'gemini-1.5-pro-001')
            input_chars: Número de caracteres no input (será convertido para tokens)
            output_chars: Número de caracteres no output (será convertido para tokens)
            
        Returns:
            Custo total em USD com 6 casas decimais
            
        Raises:
            KeyError: Se o modelo não estiver na política de preços
        """
        logger.debug(f"Calculando custo: model={model_name}, input={input_chars} chars, output={output_chars} chars")
        
        if model_name not in self.pricing:
            logger.warning(f"Modelo não encontrado na política: {model_name}")
            raise ModelNotFoundError(
                f"Modelo '{model_name}' não encontrado na política de preços"
            )
        
        # Obtém preços do modelo da política validada
        model_pricing = self.pricing[model_name]
        
        # ------------------------------------------------------------------------
        # Passo 1: Converter caracteres para tokens (preciso)
        # ------------------------------------------------------------------------
        # IMPORTANTE: Convertemos chars → tokens ANTES de calcular custo
        # porque preços são por TOKEN, não por caractere
        input_text = " " * input_chars  # Placeholder: em produção seria o texto real
        output_text = " " * output_chars  # Placeholder: em produção seria o texto real
        
        # Nota: Para cálculo preciso, precisaríamos do texto real, não apenas chars
        # Na Aula 03, quando tivermos a resposta real da API, usaremos o texto completo
        input_tokens = self._count_tokens(input_text)
        output_tokens = self._count_tokens(output_text)
        
        logger.debug(f"Tokens calculados: input={input_tokens}, output={output_tokens}")
        
        # ------------------------------------------------------------------------
        # Passo 2: Calcular custos (preços no YAML são por 1k tokens)
        # ------------------------------------------------------------------------
        # Exemplo: 500 tokens = 0.5 * preço_por_1k
        # Usa os atributos do modelo Pydantic validado
        input_cost = (input_tokens / 1000.0) * model_pricing.input_per_1k_tokens
        output_cost = (output_tokens / 1000.0) * model_pricing.output_per_1k_tokens
        
        # ------------------------------------------------------------------------
        # Passo 3: Custo total = input + output
        # ------------------------------------------------------------------------
        total_cost = input_cost + output_cost
        
        # ------------------------------------------------------------------------
        # Passo 4: Retornar com 6 casas decimais (precisão para microtransações)
        # ------------------------------------------------------------------------
        # 6 casas decimais permitem rastrear custos de requisições individuais
        # mesmo quando muito pequenos (ex: $0.000123 USD)
        cost_rounded = round(total_cost, 6)
        logger.info(f"Custo calculado: ${cost_rounded:.6f} USD para {model_name}")
        return cost_rounded
    
    def calculate_cost_from_tokens(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        """
        Calcula custo usando tokens REAIS retornados pela API do Vertex AI.
        
        🎯 Aula 03 - Tokens Reais da API:
        Diferente de calculate_cost() que estima tokens a partir de caracteres,
        este método usa os tokens EXATOS retornados pelo Vertex AI na resposta
        da API (via usage_metadata).
        
        Vantagens dos Tokens Reais:
        - Precisão 100%: Sem aproximações ou estimativas
        - FinOps confiável: Custos calculados correspondem à cobrança real
        - Sem dependência de tiktoken: API já retorna a contagem
        
        📊 Quando usar cada método:
        - calculate_cost(): Estimativa ANTES da chamada (planejamento)
        - calculate_cost_from_tokens(): Cálculo APÓS chamada (custo real)
        
        💡 Uso em Produção:
        Este método deve ser usado para faturamento, análise de custos e
        dashboards de FinOps, pois reflete o custo real cobrado pelo GCP.
        
        Args:
            model_name: Nome do modelo (ex: 'gemini-2.5-pro')
            input_tokens: Tokens REAIS de input (do usage_metadata.prompt_token_count)
            output_tokens: Tokens REAIS de output (do usage_metadata.candidates_token_count)
            
        Returns:
            Custo total em USD com 6 casas decimais
            
        Raises:
            ModelNotFoundError: Se o modelo não estiver na política de preços
        """
        logger.debug(f"Calculando custo real: model={model_name}, input={input_tokens} tokens, output={output_tokens} tokens")
        
        if model_name not in self.pricing:
            logger.warning(f"Modelo não encontrado na política: {model_name}")
            raise ModelNotFoundError(
                f"Modelo '{model_name}' não encontrado na política de preços"
            )
        
        # Obtém preços do modelo da política validada
        model_pricing = self.pricing[model_name]
        
        # ------------------------------------------------------------------------
        # Cálculo Direto: Tokens → Custo (sem estimativa)
        # ------------------------------------------------------------------------
        # Como os tokens já são valores exatos da API, não precisamos converter
        # de caracteres para tokens. Basta aplicar a fórmula de preço.
        input_cost = (input_tokens / 1000.0) * model_pricing.input_per_1k_tokens
        output_cost = (output_tokens / 1000.0) * model_pricing.output_per_1k_tokens
        
        total_cost = input_cost + output_cost
        cost_rounded = round(total_cost, 6)
        
        logger.info(f"Custo real calculado: ${cost_rounded:.6f} USD para {model_name} (input={input_tokens}, output={output_tokens} tokens)")
        return cost_rounded
