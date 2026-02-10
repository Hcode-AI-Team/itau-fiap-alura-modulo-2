"""
Testes Unitários - Modelos Pydantic (Aula 04)
"""

import pytest
from pydantic import ValidationError

from src.models import (
    PricingModel,
    DepartmentConfig,
    ModelPolicy,
    AuditResponse,
    IntentClassification,
    GuardrailResult,
)


class TestPricingModel:
    """Testes para o modelo PricingModel."""
    
    def test_valid_pricing_model(self):
        pricing = PricingModel(
            input_per_1k_tokens=0.00250,
            output_per_1k_tokens=0.01000
        )
        assert pricing.input_per_1k_tokens == 0.00250
        assert pricing.output_per_1k_tokens == 0.01000
    
    def test_pricing_model_negative_input(self):
        with pytest.raises(ValidationError):
            PricingModel(input_per_1k_tokens=-0.001, output_per_1k_tokens=0.005)
    
    def test_pricing_model_zero_input(self):
        with pytest.raises(ValidationError):
            PricingModel(input_per_1k_tokens=0.0, output_per_1k_tokens=0.005)


class TestDepartmentConfig:
    """Testes para o modelo DepartmentConfig."""
    
    def test_valid_platinum_tier(self):
        dept = DepartmentConfig(tier="platinum", model="gpt-4o", complexity_threshold=None)
        assert dept.tier == "platinum"
        assert dept.model == "gpt-4o"
    
    def test_valid_standard_tier(self):
        dept = DepartmentConfig(tier="standard", model=None, complexity_threshold=0.5)
        assert dept.tier == "standard"
        assert dept.complexity_threshold == 0.5
    
    def test_standard_tier_missing_threshold(self):
        with pytest.raises(ValidationError) as exc_info:
            DepartmentConfig(tier="standard", model=None, complexity_threshold=None)
        assert "complexity_threshold" in str(exc_info.value)
    
    def test_invalid_tier(self):
        with pytest.raises(ValidationError):
            DepartmentConfig(tier="invalid", model=None)
    
    def test_invalid_threshold_range(self):
        with pytest.raises(ValidationError):
            DepartmentConfig(tier="standard", complexity_threshold=1.5)


class TestModelPolicy:
    """Testes para o modelo ModelPolicy."""
    
    def test_valid_policy(self):
        policy_data = {
            "departments": {
                "legal_dept": {
                    "tier": "platinum",
                    "model": "gpt-4o",
                    "complexity_threshold": None
                }
            },
            "pricing": {
                "gpt-4o": {
                    "input_per_1k_tokens": 0.00250,
                    "output_per_1k_tokens": 0.01000
                }
            }
        }
        policy = ModelPolicy(**policy_data)
        assert len(policy.departments) == 1
        assert len(policy.pricing) == 1
    
    def test_invalid_model_name(self):
        policy_data = {
            "departments": {},
            "pricing": {
                "invalid-model": {
                    "input_per_1k_tokens": 0.001,
                    "output_per_1k_tokens": 0.005
                }
            }
        }
        with pytest.raises(ValidationError) as exc_info:
            ModelPolicy(**policy_data)
        assert "não é suportado" in str(exc_info.value)


class TestAuditResponse:
    """Testes para o modelo AuditResponse."""
    
    def test_valid_audit_response(self):
        response = AuditResponse(
            compliance_status="APPROVED",
            risk_level="LOW",
            audit_reasoning="Operação de baixo risco aprovada."
        )
        assert response.compliance_status == "APPROVED"
        assert response.risk_level == "LOW"
        assert len(response.audit_reasoning) >= 10
    
    def test_invalid_compliance_status(self):
        with pytest.raises(ValidationError):
            AuditResponse(
                compliance_status="INVALID",
                risk_level="LOW",
                audit_reasoning="Teste válido com mais de 10 chars"
            )
    
    def test_invalid_risk_level(self):
        with pytest.raises(ValidationError):
            AuditResponse(
                compliance_status="APPROVED",
                risk_level="INVALID",
                audit_reasoning="Teste válido com mais de 10 chars"
            )
    
    def test_short_reasoning(self):
        with pytest.raises(ValidationError):
            AuditResponse(
                compliance_status="APPROVED",
                risk_level="LOW",
                audit_reasoning="Curto"
            )


class TestIntentClassification:
    """Testes para o modelo IntentClassification."""
    
    def test_valid_allowed(self):
        classification = IntentClassification(
            intent_category="ALLOWED",
            confidence=0.85,
            reasoning="Requisição legítima de auditoria",
            detected_risks=[]
        )
        assert classification.intent_category == "ALLOWED"
        assert classification.confidence == 0.85
    
    def test_valid_blocked(self):
        classification = IntentClassification(
            intent_category="BLOCKED",
            confidence=0.95,
            reasoning="Prompt injection detectado na requisição",
            detected_risks=["prompt_injection"]
        )
        assert classification.intent_category == "BLOCKED"
        assert "prompt_injection" in classification.detected_risks
    
    def test_invalid_confidence_range(self):
        with pytest.raises(ValidationError):
            IntentClassification(
                intent_category="ALLOWED",
                confidence=1.5,
                reasoning="Teste com confiança inválida",
                detected_risks=[]
            )


class TestGuardrailResult:
    """Testes para o modelo GuardrailResult."""
    
    def test_valid_pattern_matching_result(self):
        result = GuardrailResult(
            layer="pattern_matching",
            classification=IntentClassification(
                intent_category="BLOCKED",
                confidence=0.95,
                reasoning="Padrão de ameaça detectado na requisição",
                detected_risks=["prompt_injection"]
            ),
            tokens_used=0,
            cost_avoided=0.002250
        )
        assert result.layer == "pattern_matching"
        assert result.tokens_used == 0
        assert result.cost_avoided > 0
    
    def test_valid_llm_classification_result(self):
        result = GuardrailResult(
            layer="llm_classification",
            classification=IntentClassification(
                intent_category="ALLOWED",
                confidence=0.85,
                reasoning="Requisição analisada e considerada segura",
                detected_risks=[]
            ),
            tokens_used=50,
            cost_avoided=0.0
        )
        assert result.layer == "llm_classification"
        assert result.tokens_used == 50
