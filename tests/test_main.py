"""
Testes Unitários - Main e Gateway helpers (Aula 04)
"""

import pytest
from src.gateway import render_prompt_template, simulate_llm_response, simulate_input_output


class TestPromptTemplate:
    """Testes para processamento de templates Jinja2."""
    
    def test_render_prompt_template(self):
        user_request = "Teste de solicitação"
        prompt = render_prompt_template(user_request)
        
        assert len(prompt) > 0
        assert user_request in prompt
        assert "{{ user_request }}" not in prompt
    
    def test_render_prompt_template_with_special_chars(self):
        user_request = "Teste com 'aspas' e \"aspas duplas\""
        prompt = render_prompt_template(user_request)
        assert user_request in prompt
    
    def test_render_prompt_template_missing_file(self):
        with pytest.raises((FileNotFoundError, ValueError)):
            render_prompt_template("teste", "prompts/nonexistent.jinja2")


class TestSimulateLLMResponse:
    """Testes para simulação de resposta do LLM (mock mode)."""
    
    def test_simulate_llm_response_transfer(self):
        response = simulate_llm_response("gpt-4o", "Preciso fazer uma transferência")
        
        assert "compliance_status" in response
        assert "risk_level" in response
        assert "audit_reasoning" in response
        assert response["compliance_status"] == "REQUIRES_REVIEW"
    
    def test_simulate_llm_response_consultation(self):
        response = simulate_llm_response("gpt-4o", "Consultar saldo")
        assert response["compliance_status"] == "APPROVED"
        assert response["risk_level"] == "LOW"
    
    def test_simulate_llm_response_deletion(self):
        for request in ["Excluir dados", "exclusão de registros", "delete files", "remover dados"]:
            response = simulate_llm_response("gpt-4o", request)
            assert response["compliance_status"] == "REJECTED"
            assert response["risk_level"] == "HIGH"
    
    def test_simulate_llm_response_gpt4o_vs_mini(self):
        """Testa diferença entre gpt-4o e gpt-4o-mini."""
        response_pro = simulate_llm_response("gpt-4o", "Consulta genérica")
        response_mini = simulate_llm_response("gpt-4o-mini", "Consulta genérica")
        
        # gpt-4o deve ter reasoning mais longo (simulação)
        assert len(response_pro["audit_reasoning"]) > len(response_mini["audit_reasoning"])


class TestSimulateInputOutput:
    """Testes para simulação de input/output."""
    
    def test_simulate_input_output(self):
        user_request = "Teste de solicitação"
        model_response = {
            "compliance_status": "APPROVED",
            "risk_level": "LOW",
            "audit_reasoning": "Teste de reasoning"
        }
        
        input_chars, output_chars = simulate_input_output(user_request, model_response)
        
        assert input_chars > 0
        assert output_chars > 0
        assert input_chars > len(user_request)
    
    def test_simulate_input_output_proportional(self):
        short_request = "Curto"
        long_request = "Esta é uma solicitação muito mais longa com mais detalhes"
        
        response = {
            "compliance_status": "APPROVED",
            "risk_level": "LOW",
            "audit_reasoning": "Teste de validação"
        }
        
        input_short, _ = simulate_input_output(short_request, response)
        input_long, _ = simulate_input_output(long_request, response)
        
        assert input_long > input_short
