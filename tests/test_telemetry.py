"""
Testes Unitários - CostEstimator (Aula 04 - OpenAI)
"""

import pytest
from src.telemetry import CostEstimator


class TestCostEstimator:
    """Testes para a classe CostEstimator."""
    
    def test_estimator_initialization(self):
        estimator = CostEstimator()
        assert estimator.policy is not None
        assert len(estimator.pricing) > 0
    
    def test_calculate_cost_gpt4o(self):
        """Testa cálculo de custo para gpt-4o."""
        estimator = CostEstimator()
        
        cost = estimator.calculate_cost("gpt-4o", input_chars=1000, output_chars=500)
        
        assert cost > 0
        assert isinstance(cost, float)
        assert len(str(cost).split('.')[1]) <= 6
    
    def test_calculate_cost_gpt4o_mini(self):
        """Testa que gpt-4o-mini é mais barato que gpt-4o."""
        estimator = CostEstimator()
        
        cost_mini = estimator.calculate_cost("gpt-4o-mini", input_chars=1000, output_chars=500)
        cost_pro = estimator.calculate_cost("gpt-4o", input_chars=1000, output_chars=500)
        
        assert cost_mini < cost_pro
    
    def test_calculate_cost_invalid_model(self):
        estimator = CostEstimator()
        with pytest.raises(KeyError) as exc_info:
            estimator.calculate_cost("invalid-model", 1000, 500)
        assert "não encontrado na política de preços" in str(exc_info.value)
    
    def test_calculate_cost_zero_input(self):
        estimator = CostEstimator()
        cost = estimator.calculate_cost("gpt-4o", input_chars=0, output_chars=100)
        assert cost >= 0
    
    def test_calculate_cost_zero_output(self):
        estimator = CostEstimator()
        cost = estimator.calculate_cost("gpt-4o", input_chars=100, output_chars=0)
        assert cost >= 0
    
    def test_chars_to_tokens_conversion(self):
        estimator = CostEstimator()
        
        text_100 = "Este é um texto de teste com várias palavras diferentes para simular conteúdo real bem variado"
        tokens = estimator._count_tokens(text_100)
        assert tokens > 0
        assert tokens < 100
        
        tokens_empty = estimator._count_tokens("")
        assert tokens_empty >= 0
        
        tokens_one = estimator._count_tokens("a")
        assert tokens_one >= 1
    
    def test_cost_precision(self):
        estimator = CostEstimator()
        cost = estimator.calculate_cost("gpt-4o", input_chars=1234, output_chars=567)
        cost_str = f"{cost:.6f}"
        assert len(cost_str.split('.')[1]) == 6
    
    def test_cost_proportionality(self):
        estimator = CostEstimator()
        
        cost_small = estimator.calculate_cost("gpt-4o", input_chars=100, output_chars=50)
        cost_large = estimator.calculate_cost("gpt-4o", input_chars=1000, output_chars=500)
        
        assert cost_large > cost_small
        assert cost_large >= cost_small * 3
    
    def test_calculate_cost_from_tokens_gpt4o(self):
        """Testa cálculo com tokens reais para gpt-4o."""
        estimator = CostEstimator()
        
        # gpt-4o: input $0.00250/1k, output $0.01000/1k
        cost = estimator.calculate_cost_from_tokens("gpt-4o", input_tokens=1000, output_tokens=500)
        
        # (1000/1000)*0.00250 + (500/1000)*0.01000 = 0.00250 + 0.005 = 0.00750
        expected = 0.00750
        assert abs(cost - expected) < 0.000001
    
    def test_calculate_cost_from_tokens_gpt4o_mini(self):
        """Testa cálculo com tokens reais para gpt-4o-mini."""
        estimator = CostEstimator()
        
        # gpt-4o-mini: input $0.000150/1k, output $0.000600/1k
        cost = estimator.calculate_cost_from_tokens("gpt-4o-mini", input_tokens=1000, output_tokens=500)
        
        # (1000/1000)*0.000150 + (500/1000)*0.000600 = 0.000150 + 0.000300 = 0.000450
        expected = 0.000450
        assert abs(cost - expected) < 0.000001
    
    def test_calculate_cost_from_tokens_invalid_model(self):
        estimator = CostEstimator()
        with pytest.raises(KeyError) as exc_info:
            estimator.calculate_cost_from_tokens("invalid-model", 1000, 500)
        assert "não encontrado na política de preços" in str(exc_info.value)
    
    def test_calculate_cost_from_tokens_zero_values(self):
        estimator = CostEstimator()
        cost = estimator.calculate_cost_from_tokens("gpt-4o", input_tokens=0, output_tokens=0)
        assert cost == 0.0
    
    def test_calculate_cost_from_tokens_precision(self):
        estimator = CostEstimator()
        cost = estimator.calculate_cost_from_tokens("gpt-4o", input_tokens=1234, output_tokens=567)
        cost_str = f"{cost:.6f}"
        assert len(cost_str.split('.')[1]) == 6
