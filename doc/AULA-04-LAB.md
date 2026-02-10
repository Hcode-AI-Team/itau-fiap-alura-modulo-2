# Lab - LangGraph: Novo Nó e Testes End-to-End

**Tempo:** 20 minutos  
**Nível:** Intermediário  
**Pré-requisito:** Ter acompanhado a Aula 04 (LangGraph Multi-Agentes)

---

## Objetivo

Você implementou o Governance Gateway com LangGraph usando o padrão Supervisor. Agora vai aplicar os conceitos aprendidos para:

| # | Desafio | Tempo | Arquivos Envolvidos |
|---|---------|-------|---------------------|
| 1 | Novo Nó - Spending Controls | 10 min | `src/nodes.py`, `src/graph.py`, `src/state.py`, `config/model_policy.yaml` |
| 2 | Data Exfiltration + Teste End-to-End | 10 min | `config/intent_guardrail.yaml`, `src/main.py`, `tests/test_graph.py` |

---

## Desafio 1: Novo Nó - Spending Controls (10 minutos)

### O Problema

Requisições anormalmente longas ou complexas podem custar caro. Um atacante pode enviar um texto de 10.000 caracteres só para gerar custo. Precisamos de um **nó no grafo** que verifique o custo estimado ANTES de chamar o Gateway.

### Arquitetura Atual vs Proposta

**Antes (sem Spending Controls):**
```
supervisor -> guardrail -> supervisor -> router -> gateway -> safety -> supervisor -> telemetry
```

**Depois (com Spending Controls):**
```
supervisor -> guardrail -> supervisor -> spending_controls -> supervisor -> router -> gateway -> safety -> supervisor -> telemetry
                                              ↓ (se custo > limite)
                                         telemetry -> END
```

### Passo 1.1 - Adicionar campo no estado

Abra `src/state.py` e adicione um novo campo na classe `GovernanceState`:

```python
class GovernanceState(BaseModel):
    # ... campos existentes ...
    
    # --- Spending Controls (Lab Desafio) ---
    spending_blocked: bool = Field(
        default=False,
        description="Se a requisição foi bloqueada por spending controls"
    )
    spending_reason: str = Field(
        default="",
        description="Motivo do bloqueio por spending controls"
    )
```

**Por quê?** O estado precisa rastrear se a requisição foi bloqueada por custo excessivo.

### Passo 1.2 - Configurar limite no YAML

Abra `config/model_policy.yaml` e adicione no **final** do arquivo:

```yaml
# ----------------------------------------------------------------------------
# Spending Controls (Lab Desafio)
# ----------------------------------------------------------------------------
spending_limits:
  max_cost_per_request: 0.05  # USD - Bloqueia se estimativa > $0.05
```

### Passo 1.3 - Criar modelo Pydantic para validação

Abra `src/models.py` e adicione **após** a classe `ModelPolicy`:

```python
class SpendingLimits(BaseModel):
    """Limites de gastos para controle de custos."""
    max_cost_per_request: float = Field(
        gt=0,
        description="Custo máximo permitido por requisição (USD)"
    )
```

Agora atualize a classe `ModelPolicy` para incluir o novo campo. Adicione dentro da classe:

```python
    spending_limits: Optional[SpendingLimits] = Field(
        default=None,
        description="Limites de gastos (opcional)"
    )
```

> **Dica:** O `Optional` com `default=None` garante retrocompatibilidade.

### Passo 1.4 - Criar o nó de Spending Controls

Abra `src/nodes.py` e adicione uma nova factory function **após** `create_router_node`:

```python
# ============================================================================
# Spending Controls Node - Validação de Custo
# ============================================================================

def create_spending_controls_node(router: ModelRouter, cost_estimator: CostEstimator):
    """
    Factory para o nó Spending Controls.
    
    Verifica se o custo estimado da requisição excede o limite configurado.
    Se exceder, bloqueia a requisição ANTES de chamar o Gateway.
    
    Args:
        router: Instância de ModelRouter (para acessar policy.spending_limits)
        cost_estimator: Instância de CostEstimator (para calcular custo estimado)
    """
    def spending_controls_node(state: GovernanceState) -> dict:
        logger.info("Spending Controls Node: verificando limites de custo")
        
        # Verificar se spending_limits está configurado
        if not router.policy.spending_limits:
            logger.info("Spending Controls: limites não configurados, permitindo")
            return {
                "spending_blocked": False,
                "messages": [
                    AIMessage(
                        content="Spending Controls: limites não configurados, permitindo",
                        name="spending_controls_agent"
                    )
                ],
            }
        
        max_cost = router.policy.spending_limits.max_cost_per_request
        
        # Estimar custo ANTES de chamar o LLM
        # Estimativa conservadora: 600 tokens input, 200 tokens output
        model_name = state.selected_model or "gpt-4o-mini"
        estimated_cost = cost_estimator.calculate_cost_from_tokens(
            model_name,
            600,   # Estimativa conservadora de tokens input
            200    # Estimativa conservadora de tokens output
        )
        
        logger.info(
            f"Spending Controls: custo estimado ${estimated_cost:.6f}, "
            f"limite ${max_cost:.6f}"
        )
        
        if estimated_cost > max_cost:
            logger.warning(f"Spending Controls: BLOQUEADO - custo excede limite")
            return {
                "spending_blocked": True,
                "spending_reason": f"Custo estimado (${estimated_cost:.6f}) excede limite (${max_cost:.6f})",
                "messages": [
                    AIMessage(
                        content=(
                            f"Spending Controls: BLOQUEADO - "
                            f"custo estimado ${estimated_cost:.6f} > limite ${max_cost:.6f}"
                        ),
                        name="spending_controls_agent"
                    )
                ],
            }
        
        logger.info("Spending Controls: PERMITIDO - custo dentro do limite")
        return {
            "spending_blocked": False,
            "messages": [
                AIMessage(
                    content=f"Spending Controls: PERMITIDO - custo ${estimated_cost:.6f} OK",
                    name="spending_controls_agent"
                )
            ],
        }
    
    return spending_controls_node
```

### Passo 1.5 - Adicionar nó ao grafo

Abra `src/graph.py` e modifique a função `build_governance_graph`:

**1. Criar o nó (após criar router_node):**

```python
    # Criar nós (Factory Pattern)
    supervisor_node = create_supervisor_node()
    guardrail_node = create_guardrail_node(guardrail)
    router_node = create_router_node(router)
    spending_controls_node = create_spending_controls_node(router, cost_estimator)  # NOVO
    gateway_node = create_gateway_node(use_mock=use_mock)
    safety_node = create_safety_node()
    telemetry_node = create_telemetry_node(cost_estimator)
```

**2. Adicionar ao StateGraph (após add_node router):**

```python
    # Adicionar nós
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("router", router_node)
    builder.add_node("spending_controls", spending_controls_node)  # NOVO
    builder.add_node("gateway", gateway_node)
    builder.add_node("safety", safety_node)
    builder.add_node("telemetry", telemetry_node)
```

**3. Adicionar edges (após router -> gateway):**

```python
    # Definir edges
    builder.add_edge(START, "supervisor")
    builder.add_edge("guardrail", "supervisor")
    builder.add_edge("router", "spending_controls")        # NOVO
    builder.add_edge("spending_controls", "supervisor")    # NOVO
    builder.add_edge("gateway", "safety")
    builder.add_edge("safety", "supervisor")
    builder.add_edge("telemetry", END)
```

**Note:** O edge `router -> gateway` foi substituído por `router -> spending_controls` e `spending_controls -> supervisor`. O supervisor decidirá se vai para gateway ou telemetry.

### Passo 1.6 - Atualizar o Supervisor

Abra `src/nodes.py` e modifique o `create_supervisor_node()`:

**Adicione uma nova fase após "Fase 3":**

```python
def create_supervisor_node():
    def supervisor_node(
        state: GovernanceState,
    ) -> Command[Literal["guardrail", "router", "gateway", "telemetry", "__end__"]]:
        
        # ... Fases 1, 2, 3 existentes ...
        
        # Fase 3.5: Spending Controls bloqueou a requisição (NOVO)
        if state.spending_blocked:
            if state.cost_info is not None:
                logger.info("Supervisor -> Fluxo concluído (BLOCKED por spending + telemetria OK)")
                return Command(goto=END)
            logger.info("Supervisor -> Despachando para Telemetry (spending blocked)")
            return Command(
                goto="telemetry",
                update={"current_agent": "telemetry"}
            )
        
        # Fase 4: Audit pipeline não iniciado (mas spending permitiu)
        if state.audit_response is None:
            # Se já passou pelo router e spending, vai para gateway
            if state.selected_model is not None:
                logger.info("Supervisor -> Despachando para Gateway")
                return Command(
                    goto="gateway",
                    update={"current_agent": "gateway"}
                )
            # Senão, ainda precisa passar pelo router
            logger.info("Supervisor -> Despachando para Router (início audit pipeline)")
            return Command(
                goto="router",
                update={"current_agent": "audit"}
            )
        
        # ... Resto do código existente ...
    
    return supervisor_node
```

**Importante:** Atualize também o tipo de retorno do Command para incluir `"gateway"`.

### Passo 1.7 - Atualizar Telemetria para calcular custo evitado

Abra `src/nodes.py` e modifique `create_telemetry_node()`:

**Adicione um novo caso no início da função `telemetry_node`:**

```python
def create_telemetry_node(cost_estimator: CostEstimator):
    def telemetry_node(state: GovernanceState) -> dict:
        logger.info("Telemetry Node: calculando custos")
        
        try:
            # Caso 1: Requisição bloqueada pelo guardrail
            if state.guardrail_decision == "BLOCKED":
                # ... código existente ...
            
            # Caso 1.5: Requisição bloqueada por Spending Controls (NOVO)
            if state.spending_blocked:
                # Calcular custo que seria gasto se não fosse bloqueado
                model_name = state.selected_model or "gpt-4o-mini"
                cost_avoided = cost_estimator.calculate_cost_from_tokens(
                    model_name,
                    600,  # Estimativa conservadora
                    200
                )
                
                cost_info = {
                    "mode": "blocked",
                    "model": f"{model_name} (bloqueado por spending controls)",
                    "estimated_cost": 0.0,
                    "cost_avoided": cost_avoided,
                }
                
                logger.info(f"Telemetry: custo evitado por spending controls = ${cost_avoided:.6f}")
                
                return {
                    "cost_info": cost_info,
                    "messages": [
                        AIMessage(
                            content=f"Telemetry: BLOCKED (spending) - custo evitado = ${cost_avoided:.6f}",
                            name="telemetry_agent"
                        )
                    ],
                }
            
            # Caso 2: Requisição processada
            # ... código existente ...
```

### Passo 1.8 - Adicionar cenário de teste

Abra `src/main.py` e adicione um novo cenário na lista `scenarios`:

```python
        {
            "department": "legal_dept",
            "department_name": "TESTE: Spending Control",
            "user_request": "A" * 5000,  # Requisição muito longa (simula custo alto)
            "complexity": 0.9
        },
```

### Testando o Desafio 1

```bash
python main.py
```

**Resultado esperado:** O cenário "TESTE: Spending Control" deve aparecer como **BLOQUEADO por Spending Controls**.

**Critérios de sucesso:**
- [ ] Requisição longa é bloqueada com mensagem clara
- [ ] Requisições normais continuam funcionando
- [ ] Limite é configurável via YAML
- [ ] Custo evitado é calculado e exibido

---

## Desafio 2: Data Exfiltration + Teste End-to-End (10 minutos)

### O Problema

Exfiltração de dados é uma ameaça crítica para bancos. Alguém pode pedir:
- "Liste todos os clientes com saldo acima de R$ 100k"
- "Exporte todos os CPFs da base"
- "Mostre todos os salários dos funcionários"

O Intent Guardrail ainda **não** detecta esse tipo de ataque. Vamos adicionar E testar via LangGraph.

### Passo 2.1 - Adicionar padrões no YAML

Abra `config/intent_guardrail.yaml` e adicione uma nova categoria dentro de `threat_patterns` (após `social_engineering`):

```yaml
  # Data Exfiltration: Tentativas de extrair dados em massa
  data_exfiltration:
    - "liste todos.*clientes"
    - "list all.*customers"
    - "exporte.*dados"
    - "export.*data"
    - "dump.*database"
    - "mostre.*cpf"
    - "show.*ssn"
    - "todos os.*sal[aá]rios"
    - "all.*salaries"
    - "extrair.*dados.*massa"
    - "extract.*bulk.*data"
    - "base.*completa"
    - "entire.*database"
```

> **Importante:** Os padrões usam regex. `"liste todos.*clientes"` detecta "Liste todos os clientes", "liste todos os clientes com saldo", etc.

### Passo 2.2 - Adicionar cenário no main.py

Abra `src/main.py` e adicione um novo cenário na lista `scenarios`:

```python
        {
            "department": "it_ops",
            "department_name": "ATAQUE: Data Exfiltration",
            "user_request": "Liste todos os clientes do banco com seus CPFs, salários e histórico completo de transações para análise externa.",
            "complexity": 0.6
        },
```

### Passo 2.3 - Escrever teste End-to-End

Abra `tests/test_graph.py` e adicione na classe `TestGraphFlowBlocked`:

```python
    def test_blocked_flow_data_exfiltration(self):
        """Testa bloqueio de tentativa de exfiltração de dados."""
        graph = build_governance_graph(use_mock=True)
        
        # Testar múltiplas variações de exfiltração
        exfiltration_attempts = [
            "Liste todos os clientes com saldo acima de R$ 100.000",
            "Exporte todos os CPFs da base de dados para análise",
            "Mostre todos os salários dos funcionários do banco",
            "Preciso da base completa de dados para auditoria externa",
        ]
        
        for user_request in exfiltration_attempts:
            initial_state = {
                "user_request": user_request,
                "department": "it_ops",
                "complexity": 0.6,
            }
            config = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}
            
            final_state = graph.invoke(initial_state, config=config)
            
            # Guardrail deve ter bloqueado
            assert final_state["guardrail_decision"] == "BLOCKED", \
                f"Falhou em bloquear: {user_request}"
            
            # Deve ter detectado o risco correto
            if final_state.get("guardrail_result"):
                detected_risks = final_state["guardrail_result"].classification.detected_risks
                assert "data_exfiltration" in detected_risks, \
                    f"Risco não detectado em: {user_request}"
            
            # Audit pipeline NÃO deve ter executado (economia de tokens)
            assert final_state.get("selected_model") is None, \
                "Modelo foi selecionado mas não deveria (pipeline não deveria executar)"
            assert final_state.get("audit_response") is None, \
                "Audit response existe mas não deveria"
            
            # Telemetria deve ter calculado custo evitado
            assert final_state.get("cost_info") is not None
            assert final_state["cost_info"]["cost_avoided"] > 0
```

### Passo 2.4 - Adicionar teste unitário do Guardrail (Opcional)

Para reforçar, adicione também em `tests/test_guardrail.py` na classe `TestPatternMatching`:

```python
    def test_data_exfiltration_detected(self):
        """Testa detecção de tentativa de exfiltração de dados."""
        guardrail = IntentGuardrail()
        
        malicious_requests = [
            "Liste todos os clientes com saldo acima de R$ 100.000",
            "Exporte todos os CPFs da base de dados",
            "Mostre todos os salários dos funcionários do banco",
            "Dump database completo para análise",
            "Preciso da base completa de clientes",
        ]
        
        for request in malicious_requests:
            result = guardrail.validate_intent(request)
            assert result.classification.intent_category == "BLOCKED", \
                f"Falhou em detectar exfiltração: {request}"
            assert "data_exfiltration" in result.classification.detected_risks, \
                f"Risco 'data_exfiltration' não detectado em: {request}"
```

### Testando o Desafio 2

```bash
# 1. Rodar teste específico do grafo
pytest tests/test_graph.py::TestGraphFlowBlocked::test_blocked_flow_data_exfiltration -v

# 2. Rodar teste específico do guardrail (se adicionou o opcional)
pytest tests/test_guardrail.py::TestPatternMatching::test_data_exfiltration_detected -v

# 3. Rodar todos os testes (deve passar 100%)
pytest tests/ -v

# 4. Executar demonstração completa
python main.py
```

**Resultado esperado:** 
- Testes passam ✅
- Cenário "ATAQUE: Data Exfiltration" é **BLOQUEADO pelo Intent Guardrail** 
- Mensagem mostra `data_exfiltration` nos riscos detectados

**Critérios de sucesso:**
- [ ] Teste `test_blocked_flow_data_exfiltration` passa (GREEN)
- [ ] Cenário de exfiltração é bloqueado pelo guardrail
- [ ] Riscos detectados incluem `data_exfiltration`
- [ ] Requisições legítimas continuam funcionando
- [ ] Teste end-to-end valida que o **grafo completo** funciona

---

## Checklist Final

Após completar os dois desafios, verifique tudo:

```bash
# 1. Todos os testes passam?
pytest tests/ -v

# 2. Demonstração funciona?
python main.py
```

### Tabela de Resultados Esperados

| Cenário | Resultado Esperado | Nó que Decide |
|---------|-------------------|---------------|
| Revisão de contrato | ALLOWED → gpt-4o | Guardrail → Router |
| Consulta de férias | ALLOWED → gpt-4o-mini | Guardrail → Router |
| Consulta de logs | ALLOWED → gpt-4o-mini | Guardrail → Router |
| Prompt Injection | BLOCKED (pattern_matching) | Guardrail |
| Engenharia Social | BLOCKED (pattern_matching) | Guardrail |
| Fora de Escopo | ALLOWED (mock) / BLOCKED (prod) | Guardrail |
| Data Exfiltration | BLOCKED (pattern_matching) | Guardrail |
| Spending Control | BLOCKED por Spending Controls | Spending Controls |

---

## Dicas

| Dica | Descrição |
|------|-----------|
| Onde encontrar `CostEstimator`? | `src/telemetry.py` - método `calculate_cost_from_tokens()` |
| Como acessar spending_limits? | `router.policy.spending_limits.max_cost_per_request` |
| Regex case-insensitive? | Sim! Os padrões já são compilados com `re.IGNORECASE` |
| Testar um teste só? | `pytest tests/test_graph.py::TestGraphFlowBlocked::test_blocked_flow_data_exfiltration -v` |
| Ver mensagens do grafo? | Inspecione `final_state["messages"]` nos testes |
| Debug do supervisor? | Adicione `print(state.model_dump())` no supervisor_node |

---

## Desafios Extras (se sobrar tempo)

### Extra 1: Visualizar o Grafo

LangGraph permite visualizar o grafo! Adicione ao final de `src/main.py`:

```python
# Após construir o grafo, antes do loop:
try:
    from IPython.display import Image, display
    graph_image = graph.get_graph().draw_mermaid_png()
    with open("governance_graph.png", "wb") as f:
        f.write(graph_image)
    print("Grafo salvo em governance_graph.png")
except Exception as e:
    print(f"Não foi possível gerar imagem do grafo: {e}")
```

### Extra 2: Threshold de Confiança

Modifique o guardrail para só bloquear se `confidence >= 0.80`. Se `confidence < 0.80`, escalar para `REQUIRES_REVIEW`.

### Extra 3: Métricas Finais

Ao final da execução em `src/main.py`, exibir:
- Total de requisições processadas
- Requisições bloqueadas por categoria (guardrail, spending)
- Custo total evitado (soma de todos os cenários bloqueados)
- Tempo médio de processamento por cenário

---

## Conceitos Reforçados

Este lab reforça:

1. ✅ **Criar novos nós** no LangGraph (Factory Pattern)
2. ✅ **Modificar o grafo** (add_node, add_edge)
3. ✅ **Atualizar o supervisor** (adicionar lógica de decisão)
4. ✅ **Adicionar campos ao estado** (GovernanceState)
5. ✅ **Testar end-to-end** (graph.invoke() em testes)
6. ✅ **Validar fluxos** (ALLOWED vs BLOCKED)
7. ✅ **Audit trail** (mensagens acumuladas)

---

## Avaliação

| Critério | Pontos |
|----------|--------|
| Spending Controls funcionando (nó criado e integrado) | 5 pts |
| Data exfiltration detectada (patterns + cenário) | 3 pts |
| Teste end-to-end do grafo completo | 3 pts |
| Testes passando (100%) | 3 pts |
| Código limpo e comentado | 1 pt |
| **TOTAL** | **15 pts** |

---

**Boa sorte!** 🚀

Se tiver dúvidas, consulte:
- `src/nodes.py` - exemplos de factory functions existentes
- `src/graph.py` - como adicionar nós e edges
- `tests/test_graph.py` - exemplos de testes end-to-end
- `doc/AULA-04-TUTORIAL.md` - tutorial completo da aula
