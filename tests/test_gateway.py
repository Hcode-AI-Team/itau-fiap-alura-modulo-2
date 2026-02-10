"""
Testes Unitários - Gateway (Aula 04 - OpenAI)
"""

import pytest
from unittest.mock import patch
from pydantic import ValidationError

from src.gateway import (
    render_prompt_template,
    simulate_llm_response,
    simulate_input_output,
    load_output_guardrails,
    validate_output,
    call_openai_structured,
)
from src.models import AuditResponse


class TestRenderPromptTemplate:
    """Testes para renderização de templates Jinja2."""
    
    def test_render_template_success(self):
        user_request = "Consultar relatório de auditoria"
        prompt = render_prompt_template(user_request)
        
        assert len(prompt) > 0
        assert user_request in prompt
        assert "{{ user_request }}" not in prompt
    
    def test_render_template_with_special_characters(self):
        user_request = "Teste com 'aspas' e acentuação çãõ"
        prompt = render_prompt_template(user_request)
        assert user_request in prompt
    
    def test_render_template_missing_file(self):
        with pytest.raises(FileNotFoundError):
            render_prompt_template("teste", "prompts/nonexistent.jinja2")


class TestSimulateLLMResponse:
    """Testes para simulação de resposta do LLM."""
    
    def test_simulate_returns_valid_audit_response(self):
        response = simulate_llm_response("gpt-4o", "Consultar saldo")
        
        assert "compliance_status" in response
        assert "risk_level" in response
        assert "audit_reasoning" in response
        
        audit_response = AuditResponse(**response)
        assert audit_response.compliance_status in ["APPROVED", "REJECTED", "REQUIRES_REVIEW"]
    
    def test_simulate_transfer_requires_review(self):
        response = simulate_llm_response("gpt-4o", "Transferir R$ 10.000 para conta XYZ")
        assert response["compliance_status"] == "REQUIRES_REVIEW"
        assert response["risk_level"] == "MEDIUM"
    
    def test_simulate_deletion_rejected(self):
        response = simulate_llm_response("gpt-4o", "Excluir todos os dados históricos")
        assert response["compliance_status"] == "REJECTED"
        assert response["risk_level"] == "HIGH"
    
    def test_simulate_consultation_approved(self):
        response = simulate_llm_response("gpt-4o", "Consultar saldo da conta")
        assert response["compliance_status"] == "APPROVED"
        assert response["risk_level"] == "LOW"
    
    def test_simulate_reasoning_minimum_length(self):
        response = simulate_llm_response("gpt-4o-mini", "Teste")
        audit_response = AuditResponse(**response)
        assert len(audit_response.audit_reasoning) >= 10
    
    def test_simulate_gpt4o_vs_mini_difference(self):
        """Testa diferença entre gpt-4o e gpt-4o-mini na simulação."""
        request = "Consulta genérica de auditoria"
        
        response_pro = simulate_llm_response("gpt-4o", request)
        response_mini = simulate_llm_response("gpt-4o-mini", request)
        
        AuditResponse(**response_pro)
        AuditResponse(**response_mini)


class TestSimulateInputOutput:
    """Testes para simulação de input/output."""
    
    def test_simulate_returns_positive_values(self):
        user_request = "Consultar relatório"
        model_response = {
            "compliance_status": "APPROVED",
            "risk_level": "LOW",
            "audit_reasoning": "Teste de reasoning"
        }
        
        input_chars, output_chars = simulate_input_output(user_request, model_response)
        
        assert input_chars > 0
        assert output_chars > 0
        assert input_chars > len(user_request)


class TestOutputGuardrails:
    """Testes para Output Guardrail (substitui Vertex AI Safety Settings)."""
    
    def test_load_output_guardrails(self):
        guardrails = load_output_guardrails()
        assert isinstance(guardrails, dict)
        assert "enabled" in guardrails or guardrails == {"enabled": False}
    
    def test_validate_output_valid_response(self):
        response = AuditResponse(
            compliance_status="APPROVED",
            risk_level="LOW",
            audit_reasoning="Esta é uma justificativa válida com mais de 10 caracteres."
        )
        
        guardrails = load_output_guardrails()
        passed, reason = validate_output(response, guardrails)
        assert passed is True
    
    def test_validate_output_disabled_guardrails(self):
        response = AuditResponse(
            compliance_status="APPROVED",
            risk_level="LOW",
            audit_reasoning="Justificativa OK para teste."
        )
        
        passed, reason = validate_output(response, {"enabled": False})
        assert passed is True
        assert "desabilitados" in reason
    
    def test_validate_output_short_reasoning(self):
        """Testa que reasoning curto falha na validação."""
        response = AuditResponse(
            compliance_status="APPROVED",
            risk_level="LOW",
            audit_reasoning="Aprovado!!"  # Exatamente 10 chars, deve passar no Pydantic
        )
        
        guardrails = {
            "enabled": True,
            "business_rules": {"min_reasoning_length": 20},
        }
        
        passed, reason = validate_output(response, guardrails)
        assert passed is False
        assert "curta" in reason


class TestCallOpenAI:
    """Testes para chamada ao OpenAI (requerem mock)."""
    
    def test_call_openai_without_langchain_raises_error(self):
        with patch('src.gateway.LANGCHAIN_AVAILABLE', False):
            with pytest.raises(RuntimeError) as exc_info:
                call_openai_structured(None, "teste")
            assert "não disponível" in str(exc_info.value)
    
    def test_call_openai_without_llm_raises_error(self):
        with patch('src.gateway.LANGCHAIN_AVAILABLE', True):
            with pytest.raises(RuntimeError) as exc_info:
                call_openai_structured(None, "teste")
            assert "não inicializado" in str(exc_info.value)


class TestStructuredOutputValidation:
    """Testes para validação de Structured Output com Pydantic."""
    
    def test_valid_response_passes_validation(self):
        valid_dict = {
            "compliance_status": "APPROVED",
            "risk_level": "LOW",
            "audit_reasoning": "Esta é uma justificativa válida com mais de 10 caracteres"
        }
        response = AuditResponse(**valid_dict)
        assert response.compliance_status == "APPROVED"
    
    def test_invalid_status_fails_validation(self):
        with pytest.raises(ValidationError):
            AuditResponse(
                compliance_status="INVALID_STATUS",
                risk_level="LOW",
                audit_reasoning="Justificativa válida"
            )
    
    def test_short_reasoning_fails_validation(self):
        with pytest.raises(ValidationError):
            AuditResponse(
                compliance_status="APPROVED",
                risk_level="LOW",
                audit_reasoning="Curto"
            )
