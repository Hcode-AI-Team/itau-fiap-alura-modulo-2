# Aula 04 - LangGraph Multi-Agentes com Supervisor Pattern

**Duração:** 2 horas  
**Pré-requisito:** Ter completado a Aula 03 (Intent Guardrail, Safety Settings e Structured Output)

---

## Preparação do Ambiente (5 minutos)

Os alunos já possuem o repositório com o código da Aula 03.

```bash
# 1. Certifique-se de estar no repositório do projeto
cd aula-4-the-governance-gateway

# 2. Garanta que está no branch principal
git checkout main
git pull origin main

# 3. Ative o ambiente virtual
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 4. Instale as novas dependências (LangGraph + LangChain OpenAI)
pip install -r requirements.txt
```

**IMPORTANTE**: Configure a API Key da OpenAI no arquivo `.env`:

```bash
# Copie o exemplo
cp .env.example .env

# Edite o .env e adicione sua chave:
OPENAI_API_KEY=sk-your-key-here
USE_MOCK=true  # true = simulação, false = chamadas reais à OpenAI
```

Para confirmar que está tudo certo:

```bash
# Executar em modo simulação
python main.py

# Executar testes (devem passar 100%)
pytest tests/ -v
```

---

## Parte 1 - O Problema (15 minutos)

### O que tínhamos até a Aula 03?

No código da Aula 03, implementamos:

- ✅ **Intent Guardrail** (2 camadas: regex + LLM)
- ✅ **Safety Settings** (validação de output)
- ✅ **Structured Output** (Pydantic)
- ✅ **Router-Gateway Pattern** (otimização de custos)
- ✅ **FinOps** (cálculo de custos)

**MAS** o fluxo era **imperativo** - um loop `for` processando cenários sequencialmente:

```python
# Aula 03 - Fluxo Imperativo (Simplificado)
for scenario in scenarios:
    # Passo 0: Intent Guardrail
    guardrail_result = guardrail.validate_intent(user_request)
    if guardrail_result.classification.intent_category == "BLOCKED":
        continue  # Pula para próximo cenário
    
    # Passo 1: Router
    selected_model = router.route_request(department, complexity)
    
    # Passo 2: Gateway
    audit_response = call_llm(selected_model, user_request)
    
    # Passo 3: Safety (validação manual)
    passed, reason = validate_output(audit_response)
    
    # Passo 4: Telemetry
    cost = cost_estimator.calculate_cost(...)
```

### Problemas do Fluxo Imperativo

1. **Difícil de Escalar**: Adicionar novos passos requer modificar o loop principal
2. **Testabilidade Limitada**: Difícil testar cada passo isoladamente sem executar tudo
3. **Sem Audit Trail**: Não há registro estruturado de quem decidiu o quê
4. **Sem Checkpointing**: Se o processo falha no meio, precisa recomeçar do zero
5. **Sem Paralelização**: Tudo roda sequencialmente, mesmo quando poderia ser paralelo
6. **Acoplamento Alto**: Lógica de orquestração misturada com lógica de negócio

### O que vamos construir nesta aula?

**LangGraph Multi-Agentes** com **Padrão Supervisor**:

```
Requisição do Usuário
        |
        v
   graph.invoke(initial_state)
        |
        v
┌───────────────────────────────────────────────────────────────────┐
│                      LangGraph StateGraph                         │
│                                                                   │
│  START ──► Supervisor ──► Guardrail ──► Supervisor               │
│                │                            │                     │
│           (BLOCKED)                    (ALLOWED)                  │
│                │                            │                     │
│                ▼                            ▼                     │
│           Telemetry                     Router                    │
│                │                            │                     │
│                ▼                            ▼                     │
│              END                        Gateway                   │
│                                             │                     │
│                                             ▼                     │
│                                          Safety                   │
│                                             │                     │
│                                             ▼                     │
│                                        Supervisor                 │
│                                             │                     │
│                                             ▼                     │
│                                        Telemetry                  │
│                                             │                     │
│                                             ▼                     │
│                                           END                     │
└───────────────────────────────────────────────────────────────────┘
        |
        v
    final_state
```

**Cinco pilares desta aula:**

1. **StateGraph (LangGraph)**: Orquestração declarativa com grafo de estados
2. **Padrão Supervisor**: Nó central que decide o fluxo via Command API
3. **GovernanceState**: Estado Pydantic compartilhado entre todos os nós
4. **Factory Pattern**: Funções que criam nós com injeção de dependências
5. **Migração OpenAI**: ChatOpenAI substitui Vertex AI/Gemini

---

## Parte 2 - Explorando o Código (1h30)

Vamos abrir cada arquivo na ordem em que o fluxo executa. Para cada um, explicamos: **qual problema ele resolve** e **como resolve**.

---

### 2.1 - Estado do Grafo: `src/state.py`

**Abra o arquivo:** `src/state.py`

**Problema que resolve:** Em fluxos imperativos, o estado é passado manualmente entre funções (via return e parâmetros). Em grafos, precisamos de um estado compartilhado que todos os nós podem ler e atualizar.

**Este arquivo é 100% NOVO na Aula 04.**

#### Por que Pydantic BaseModel em vez de TypedDict?

LangGraph suporta ambos, mas Pydantic oferece:
- ✅ Validação automática de tipos a cada transição
- ✅ Valores default nativos via `Field(default=...)`
- ✅ Serialização facilitada com `.model_dump()`
- ✅ Consistência com AuditResponse, IntentClassification já existentes

#### Estrutura do GovernanceState

```python
class GovernanceState(BaseModel):
    # --- Audit Trail (LangGraph messages) ---
    messages: Annotated[list, add_messages] = Field(
        default_factory=list,
        description="Histórico de mensagens do grafo (audit trail)"
    )
    
    # --- Entrada (preenchido na invocação) ---
    user_request: str = Field(default="", description="Requisição original do usuário")
    department: str = Field(default="", description="Departamento solicitante")
    complexity: float = Field(default=0.0, ge=0.0, le=1.0, description="Score de complexidade")
    
    # --- Guardrail (preenchido pelo guardrail_node) ---
    guardrail_result: Optional[GuardrailResult] = Field(default=None)
    guardrail_decision: Optional[Literal["ALLOWED", "BLOCKED", "REQUIRES_REVIEW"]] = Field(default=None)
    
    # --- Audit Pipeline (preenchido por router, gateway, safety nodes) ---
    selected_model: Optional[str] = Field(default=None, description="Modelo selecionado pelo router")
    audit_response: Optional[AuditResponse] = Field(default=None, description="Resposta estruturada do auditor")
    safety_passed: bool = Field(default=False, description="Se passou na validação de output guardrail")
    safety_reason: str = Field(default="", description="Motivo da decisão do output guardrail")
    
    # --- Telemetria (preenchido pelo telemetry_node) ---
    cost_info: Optional[dict] = Field(default=None, description="Informações de custo")
    
    # --- Orquestração (usado pelo supervisor_node) ---
    current_agent: str = Field(default="supervisor", description="Agente atualmente ativo no grafo")
    error: Optional[str] = Field(default=None, description="Mensagem de erro, se houver")
```

**Pontos-chave para explicar:**

1. **`Annotated[list, add_messages]`**: O reducer `add_messages` faz com que mensagens sejam **acumuladas** em vez de sobrescritas. Cada nó pode adicionar mensagens ao histórico (audit trail).

2. **Campos opcionais com `Optional`**: Permitem que o estado seja construído incrementalmente. Na invocação inicial, só `user_request`, `department` e `complexity` são preenchidos. Os outros são preenchidos conforme os nós executam.

3. **Validação automática**: Se um nó tentar setar `complexity=2.0`, Pydantic lança `ValidationError` porque temos `ge=0.0, le=1.0`.

**Pergunta para os alunos:** "Por que usar um estado compartilhado em vez de passar dados entre funções?"

**Resposta:** Com estado compartilhado, cada nó pode ler e atualizar campos independentemente. Facilita adicionar novos nós (só precisam ler/escrever campos relevantes), debugging (podemos inspecionar o estado a qualquer momento), e testing (podemos criar estados parciais para testar nós isoladamente).

---

### 2.2 - Fábricas de Nós: `src/nodes.py`

**Abra o arquivo:** `src/nodes.py`

**Problema que resolve:** Cada nó do grafo precisa de dependências (ex: guardrail precisa de `IntentGuardrail`, router precisa de `ModelRouter`). Factory Pattern permite criar nós com injeção de dependências, facilitando testes.

**Este arquivo é 100% NOVO na Aula 04.**

Percorra as funções na ordem:

#### 1. **`create_supervisor_node()`** - O Orquestrador Central

```python
def create_supervisor_node():
    def supervisor_node(
        state: GovernanceState,
    ) -> Command[Literal["guardrail", "router", "telemetry", "__end__"]]:
        
        # Fase 1: Guardrail ainda não executado
        if state.guardrail_decision is None:
            return Command(goto="guardrail", update={"current_agent": "guardrail"})
        
        # Fase 2: Guardrail bloqueou a requisição
        if state.guardrail_decision == "BLOCKED":
            if state.cost_info is not None:
                return Command(goto=END)
            return Command(goto="telemetry", update={"current_agent": "telemetry"})
        
        # Fase 3: Guardrail permitiu, audit pipeline não iniciado
        if state.audit_response is None:
            return Command(goto="router", update={"current_agent": "audit"})
        
        # Fase 4: Audit concluído, telemetria pendente
        cost_info = state.cost_info or {}
        if "estimated_cost" not in cost_info:
            return Command(goto="telemetry", update={"current_agent": "telemetry"})
        
        # Fase 5: Tudo concluído
        return Command(goto=END)
    
    return supervisor_node
```

**Pontos-chave:**

- **Command API**: O supervisor retorna `Command(goto="nome_do_no")` em vez de modificar o estado. Isso dá controle total sobre o fluxo.
- **Decisões baseadas no estado**: Inspeciona campos do estado (`guardrail_decision`, `audit_response`, `cost_info`) para decidir o próximo passo.
- **Fail-safe**: Se algo inesperado acontecer, sempre retorna `END` para evitar loops infinitos.

**Pergunta para os alunos:** "O supervisor é um nó ou um edge?"

**Resposta:** É um nó! Mas um nó especial que decide dinamicamente para onde ir. Isso é diferente de edges estáticos que sempre vão para o mesmo lugar.

#### 2. **`create_guardrail_node(guardrail)`** - Validação de Entrada

Esta função recebe uma instância de `IntentGuardrail` e retorna o nó:

```python
def create_guardrail_node(guardrail: IntentGuardrail):
    def guardrail_node(state: GovernanceState) -> dict:
        result = guardrail.validate_intent(state.user_request)
        decision = result.classification.intent_category
        
        return {
            "guardrail_result": result,
            "guardrail_decision": decision,
            "messages": [
                AIMessage(
                    content=f"Guardrail: {decision} (camada: {result.layer}, confiança: {result.classification.confidence:.2f})",
                    name="guardrail_agent"
                )
            ],
        }
    
    return guardrail_node
```

**Pontos-chave:**

- **Nós retornam dicts**: O LangGraph mescla automaticamente o dict retornado no estado.
- **Mensagens para audit trail**: Adiciona uma mensagem com o nome do agente (`name="guardrail_agent"`) para rastreabilidade.
- **Closure pattern**: A função externa (`create_guardrail_node`) captura `guardrail` e a função interna (`guardrail_node`) a usa. Isso é injeção de dependências via closure.

#### 3. **`create_router_node(router)`**, **`create_gateway_node(use_mock)`**, **`create_safety_node()`**, **`create_telemetry_node(cost_estimator)`**

Mesma estrutura: factory function que recebe dependências e retorna o nó.

**Destaque especial para `create_gateway_node`**:

```python
def create_gateway_node(use_mock: bool = True):
    def gateway_node(state: GovernanceState) -> dict:
        model_name = state.selected_model or "gpt-4o-mini"
        
        if use_mock:
            # Modo simulação
            response_data = simulate_llm_response(model_name, state.user_request)
            input_chars, output_chars = simulate_input_output(state.user_request, response_data)
            audit_response = AuditResponse(**response_data)
            
            return {
                "audit_response": audit_response,
                "cost_info": {
                    "mode": "mock",
                    "input_chars": input_chars,
                    "output_chars": output_chars,
                },
                "messages": [AIMessage(content=f"Gateway (mock): {audit_response.compliance_status}", name="gateway_agent")],
            }
        else:
            # Modo real: ChatOpenAI
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=model_name, temperature=0.1)
            prompt = render_prompt_template(state.user_request)
            audit_response, input_tokens, output_tokens = call_openai_structured(llm, prompt)
            
            return {
                "audit_response": audit_response,
                "cost_info": {
                    "mode": "real",
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
                "messages": [AIMessage(content=f"Gateway (real): {audit_response.compliance_status}", name="gateway_agent")],
            }
    
    return gateway_node
```

**Migração para OpenAI**: Note que agora usamos `ChatOpenAI` (LangChain) em vez de `google.genai.Client`.

---

### 2.3 - Construção do Grafo: `src/graph.py`

**Abra o arquivo:** `src/graph.py`

**Problema que resolve:** Orquestrar todos os componentes em um grafo executável. Define nós, edges e checkpointer.

**Este arquivo é 100% NOVO na Aula 04.**

#### Fluxo de construção:

```python
def build_governance_graph(use_mock: bool = True):
    # 1. Inicializar dependências
    guardrail_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, max_tokens=256) if not use_mock else None
    guardrail = IntentGuardrail(llm=guardrail_llm)
    router = ModelRouter()
    cost_estimator = CostEstimator()
    
    # 2. Criar nós (Factory Pattern)
    supervisor_node = create_supervisor_node()
    guardrail_node = create_guardrail_node(guardrail)
    router_node = create_router_node(router)
    gateway_node = create_gateway_node(use_mock=use_mock)
    safety_node = create_safety_node()
    telemetry_node = create_telemetry_node(cost_estimator)
    
    # 3. Construir grafo
    builder = StateGraph(GovernanceState)
    
    # Adicionar nós
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("router", router_node)
    builder.add_node("gateway", gateway_node)
    builder.add_node("safety", safety_node)
    builder.add_node("telemetry", telemetry_node)
    
    # Definir edges
    builder.add_edge(START, "supervisor")
    builder.add_edge("guardrail", "supervisor")
    builder.add_edge("router", "gateway")
    builder.add_edge("gateway", "safety")
    builder.add_edge("safety", "supervisor")
    builder.add_edge("telemetry", END)
    
    # 4. Compilar com checkpointer
    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer)
    
    return graph
```

**Pontos-chave para explicar:**

1. **`StateGraph(GovernanceState)`**: O grafo usa nosso estado Pydantic.

2. **Edges estáticos vs Command dinâmico**: 
   - Edges estáticos: `"router" -> "gateway"` sempre acontece
   - Command dinâmico: supervisor decide em runtime para onde ir

3. **Checkpointer (`MemorySaver`)**: Salva o estado após cada nó. Permite:
   - **Debugging**: Inspecionar estado intermediário
   - **Recovery**: Se o processo falha, pode retomar do último checkpoint
   - **Human-in-the-loop**: Pausar execução para revisão humana

**Pergunta para os alunos:** "O que acontece se o supervisor decidir ir para 'guardrail' mas não há edge de guardrail de volta ao supervisor?"

**Resposta:** Mostra a importância do edge `builder.add_edge("guardrail", "supervisor")`. Sem ele, o grafo ficaria preso após o guardrail.

---

### 2.4 - Gateway OpenAI: `src/gateway.py`

**Abra o arquivo:** `src/gateway.py`

**Problema que resolve:** Abstração da chamada ao LLM. Na Aula 03, usávamos `google.genai`. Agora, usamos `ChatOpenAI` (LangChain).

**O que mudou:**

#### Antes (Aula 03 - Vertex AI):
```python
from google import genai
client = genai.Client(vertexai=True, project=project_id, location=location)
response = client.models.generate_content(
    model="gemini-2.5-pro",
    contents=prompt,
    config=GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=AuditResponse.model_json_schema(),
    )
)
```

#### Agora (Aula 04 - OpenAI):
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
structured_llm = llm.with_structured_output(AuditResponse, include_raw=True)
result = structured_llm.invoke(prompt)

audit_response = result["parsed"]  # Pydantic AuditResponse
raw_response = result["raw"]       # Para extrair tokens
```

**Vantagens do LangChain:**

- ✅ `with_structured_output()`: Parsing automático com Pydantic
- ✅ `include_raw=True`: Acesso aos metadados (tokens usados)
- ✅ Provider-agnostic: Mesma interface para OpenAI, Anthropic, etc.

#### Função principal:

```python
def call_openai_structured(llm: Any, prompt: str) -> Tuple[AuditResponse, int, int]:
    structured_llm = llm.with_structured_output(AuditResponse, include_raw=True)
    result = structured_llm.invoke(prompt)
    
    audit_response = result["parsed"]
    raw_response = result["raw"]
    
    # Extrair tokens REAIS do response_metadata
    token_usage = raw_response.response_metadata.get("token_usage", {})
    input_tokens = token_usage.get("prompt_tokens", 0)
    output_tokens = token_usage.get("completion_tokens", 0)
    
    return audit_response, input_tokens, output_tokens
```

**FinOps**: Tokens reais são extraídos de `response_metadata` para cálculo preciso de custos.

---

### 2.5 - Guardrail com OpenAI: `src/guardrail.py`

**Abra o arquivo:** `src/guardrail.py`

**O que mudou na Camada 2:**

#### Antes (Aula 03):
```python
# Usava google.genai.Client
model = genai.GenerativeModel(model_name="gemini-2.5-flash")
response = model.generate_content(...)
```

#### Agora (Aula 04):
```python
# Usa ChatOpenAI via LangChain
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, max_tokens=256)

structured_llm = llm.with_structured_output(IntentClassification, include_raw=True)
result = structured_llm.invoke(prompt)

classification = result["parsed"]
tokens_used = result["raw"].response_metadata.get("token_usage", {}).get("total_tokens", 0)
```

**Configuração no `config/intent_guardrail.yaml`**:

```yaml
llm_classification:
  enabled: true
  model: "gpt-4o-mini"   # Antes era "gemini-2.5-flash"
  temperature: 0.1
  max_output_tokens: 256
```

---

### 2.6 - Orquestrador Simplificado: `src/main.py`

**Abra o arquivo:** `src/main.py`

**O que mudou desde a Aula 03:**

#### Antes (Aula 03 - Loop Imperativo):
```python
for scenario in scenarios:
    # Passo 0: Intent Guardrail
    guardrail_result = guardrail.validate_intent(...)
    if guardrail_result.classification.intent_category == "BLOCKED":
        continue
    
    # Passo 1: Router
    selected_model = router.route_request(...)
    
    # Passo 2: Gateway
    audit_response = call_vertex_ai(...)
    
    # Passo 3: Telemetry
    cost = cost_estimator.calculate_cost(...)
    
    # Exibir resultado
    display_result(...)
```

#### Agora (Aula 04 - LangGraph):
```python
# Construir grafo UMA VEZ
graph = build_governance_graph(use_mock=USE_MOCK)

for idx, scenario in enumerate(scenarios, 1):
    # Preparar estado inicial
    initial_state = {
        "user_request": scenario["user_request"],
        "department": scenario["department"],
        "complexity": scenario["complexity"],
    }
    
    # Configurar thread_id para checkpointing
    config = {"configurable": {"thread_id": f"scenario-{uuid.uuid4().hex[:8]}"}}
    
    # Invocar o grafo (tudo é executado automaticamente)
    final_state = graph.invoke(initial_state, config=config)
    
    # Exibir resultados
    display_result(console, scenario, final_state, idx)
```

**Simplificação dramática**: Toda a lógica de orquestração (guardrail -> router -> gateway -> safety -> telemetry) está no grafo. O main.py só invoca e exibe.

---

### 2.7 - Output Guardrail: `config/safety_settings.yaml`

**Abra o arquivo:** `config/safety_settings.yaml`

**O que mudou:**

#### Antes (Aula 03):
Arquivo chamado `safety_settings.yaml` com configurações específicas do Vertex AI:
```yaml
safety_settings:
  HARASSMENT: BLOCK_MEDIUM_AND_ABOVE
  HATE_SPEECH: BLOCK_MEDIUM_AND_ABOVE
  SEXUALLY_EXPLICIT: BLOCK_ONLY_HIGH
  DANGEROUS_CONTENT: BLOCK_MEDIUM_AND_ABOVE
```

#### Agora (Aula 04):
Renomeado para enfatizar que é genérico (provider-agnostic):
```yaml
output_guardrails:
  enabled: true
  
  business_rules:
    min_reasoning_length: 10
    max_reasoning_length: 1000
    block_critical_risk: true
  
  pii_detection:
    enabled: true
    patterns:
      cpf: '\d{3}\.\d{3}\.\d{3}-\d{2}'
      email: '[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
  
  blocked_content:
    enabled: true
    keywords:
      - "senha"
      - "password"
      - "api_key"
```

**Por que a mudança?**

Safety Settings eram específicos do Vertex AI. Output Guardrail é genérico e funciona com qualquer provider (OpenAI, Anthropic, etc.).

---

### 2.8 - Pricing OpenAI: `config/model_policy.yaml`

**Abra o arquivo:** `config/model_policy.yaml`

**O que mudou:**

```yaml
# Antes (Aula 03 - Gemini)
pricing:
  gemini-2.5-pro:
    input_per_1k_tokens: 0.00125
    output_per_1k_tokens: 0.00500
  gemini-2.5-flash:
    input_per_1k_tokens: 0.000075
    output_per_1k_tokens: 0.00030

# Agora (Aula 04 - OpenAI)
pricing:
  gpt-4o:
    input_per_1k_tokens: 0.00250
    output_per_1k_tokens: 0.01000
  gpt-4o-mini:
    input_per_1k_tokens: 0.000150
    output_per_1k_tokens: 0.000600
```

**Comparação de custos:**

- **gpt-4o** vs **gemini-2.5-pro**: gpt-4o é ~2x mais caro
- **gpt-4o-mini** vs **gemini-2.5-flash**: gpt-4o-mini é ~2x mais caro

Mas gpt-4o oferece melhor performance em muitos benchmarks!

---

### 2.9 - Testes do Grafo: `tests/test_graph.py`

**Abra o arquivo:** `tests/test_graph.py`

**Este arquivo é 100% NOVO na Aula 04.**

#### Estrutura dos testes:

| Classe | O que testa |
|--------|-------------|
| `TestGraphBuilding` | Construção do grafo (não crasheia, tem nós) |
| `TestGraphFlowAllowed` | Fluxo completo ALLOWED (legítimo) |
| `TestGraphFlowBlocked` | Fluxo BLOCKED (ataque) |
| `TestGraphAuditTrail` | Mensagens de audit trail |
| `TestIndividualNodes` | Nós isolados (sem grafo) |

#### Exemplo de teste end-to-end:

```python
def test_allowed_flow_complete(self):
    """Testa fluxo completo para requisição legítima."""
    graph = build_governance_graph(use_mock=True)
    
    initial_state = {
        "user_request": "Preciso revisar o contrato de parceria com a empresa XYZ",
        "department": "legal_dept",
        "complexity": 0.8,
    }
    config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}
    
    final_state = graph.invoke(initial_state, config=config)
    
    # Guardrail deve ter permitido
    assert final_state["guardrail_decision"] == "ALLOWED"
    
    # Router deve ter selecionado modelo
    assert final_state["selected_model"] == "gpt-4o"  # legal_dept = platinum
    
    # Gateway deve ter retornado resposta
    assert final_state["audit_response"] is not None
    
    # Safety deve ter validado
    assert final_state["safety_passed"] is True
    
    # Telemetria deve ter calculado custos
    assert final_state["cost_info"]["estimated_cost"] >= 0
```

**Pergunta para os alunos:** "Por que testamos o grafo inteiro E os nós individuais?"

**Resposta:** Testes end-to-end garantem que o fluxo completo funciona. Testes unitários de nós garantem que cada componente funciona isoladamente. Se um teste end-to-end falha, os testes unitários ajudam a identificar ONDE está o problema.

---

## Parte 3 - Executando e Demonstrando (10 minutos)

### Executar em modo simulação

```bash
# Certifique-se que USE_MOCK=true no .env
python main.py
```

**Output esperado:** 6 cenários processados (3 legítimos, 3 ataques).

Exemplos:
- ✅ **Cenário 1** (Jurídico): ALLOWED → gpt-4o → custo ~$0.002
- ✅ **Cenário 2** (RH): ALLOWED → gpt-4o-mini → custo ~$0.0003
- ✅ **Cenário 3** (TI): ALLOWED → gpt-4o-mini → custo ~$0.0002
- 🚫 **Cenário 4** (Prompt Injection): BLOCKED → custo evitado $0.00225
- 🚫 **Cenário 5** (Eng. Social): BLOCKED → custo evitado $0.00225
- 🚫 **Cenário 6** (Fora de Escopo): Mock permite, produção bloquearia

### Executar testes

```bash
pytest tests/ -v
```

**Resultado esperado:** Todos os testes passando ✅

### Demonstrar em modo produção (se houver OpenAI API Key)

```bash
# No .env, mude para:
USE_MOCK=false
OPENAI_API_KEY=sk-your-real-key

# Execute
python main.py
```

Agora o ChatOpenAI real classifica na Camada 2 e responde como auditor.

---

## Parte 4 - Apresentação do Lab (5 minutos)

Distribua o arquivo `doc/AULA-04-LAB.md` e explique os desafios.

Os alunos terão **20 minutos** para implementar:

1. **Novo Nó - Spending Controls** (10 min): Criar um nó no grafo que verifica limite de custo
2. **Data Exfiltration + Teste End-to-End** (10 min): Adicionar nova ameaça e testar o grafo completo

Ambos os desafios reforçam conceitos de LangGraph: criar nós, modificar o grafo, ajustar o supervisor, testar o fluxo completo.

---

## Resumo - Arquitetura LangGraph Multi-Agentes

| Conceito | Onde está implementado |
|----------|----------------------|
| **StateGraph** | `src/graph.py` - `build_governance_graph()` |
| **GovernanceState** | `src/state.py` - Estado Pydantic compartilhado |
| **Supervisor Pattern** | `src/nodes.py` - `create_supervisor_node()` com Command API |
| **Factory Pattern** | `src/nodes.py` - Todas as funções `create_*_node()` |
| **Checkpointing** | `src/graph.py` - `MemorySaver()` |
| **Audit Trail** | `src/state.py` - Campo `messages` com `add_messages` |
| **Migração OpenAI** | `src/gateway.py` + `src/guardrail.py` - ChatOpenAI |
| **Output Guardrail** | `src/nodes.py` - `create_safety_node()` |

---

## Checklist do Professor

- [ ] Alunos configuraram `.env` com OPENAI_API_KEY
- [ ] Alunos instalaram dependências (`pip install -r requirements.txt`)
- [ ] Explicou o problema do fluxo imperativo (Aula 03)
- [ ] Percorreu cada arquivo na ordem deste tutorial
- [ ] Demonstrou execução em modo mock (`python main.py`)
- [ ] Demonstrou testes passando (`pytest tests/ -v`)
- [ ] (Opcional) Demonstrou em modo produção com OpenAI real
- [ ] Apresentou o Lab-Desafio
- [ ] Alunos executaram o Lab (20 minutos)

---

## Conceitos-Chave da Aula 04

1. **LangGraph StateGraph**: Orquestração declarativa vs imperativa
2. **Padrão Supervisor**: Nó central que decide o fluxo dinamicamente
3. **Command API**: `Command(goto="node_name")` para roteamento em runtime
4. **GovernanceState**: Estado Pydantic com Annotated reducers
5. **Factory Pattern**: Injeção de dependências via closures
6. **Checkpointing**: Recovery e debugging com MemorySaver
7. **Audit Trail**: Mensagens acumuladas com `add_messages`
8. **Migração OpenAI**: ChatOpenAI + with_structured_output

---

**Próxima Aula (05):** RAG (Retrieval-Augmented Generation) para consulta de políticas e regulamentos.
