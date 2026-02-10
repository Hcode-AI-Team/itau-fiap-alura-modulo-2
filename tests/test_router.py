"""
Testes Unitários - ModelRouter (Aula 04 - OpenAI)
"""

import pytest
from pathlib import Path
import tempfile

from src.router import ModelRouter


class TestModelRouter:
    """Testes para a classe ModelRouter."""
    
    def test_router_initialization(self):
        router = ModelRouter()
        assert router.policy is not None
        assert len(router.departments) > 0
    
    def test_route_platinum_tier(self):
        """Tier platinum deve sempre retornar gpt-4o."""
        router = ModelRouter()
        
        model = router.route_request("legal_dept", 0.1)
        assert model == "gpt-4o"
        
        model = router.route_request("legal_dept", 0.9)
        assert model == "gpt-4o"
    
    def test_route_budget_tier(self):
        """Tier budget deve sempre retornar gpt-4o-mini."""
        router = ModelRouter()
        
        model = router.route_request("it_ops", 0.1)
        assert model == "gpt-4o-mini"
        
        model = router.route_request("it_ops", 0.9)
        assert model == "gpt-4o-mini"
    
    def test_route_standard_tier_low_complexity(self):
        """Tier standard com complexidade baixa deve usar gpt-4o-mini."""
        router = ModelRouter()
        model = router.route_request("hr_dept", 0.3)
        assert model == "gpt-4o-mini"
    
    def test_route_standard_tier_high_complexity(self):
        """Tier standard com complexidade alta deve usar gpt-4o."""
        router = ModelRouter()
        model = router.route_request("hr_dept", 0.8)
        assert model == "gpt-4o"
    
    def test_route_invalid_department(self):
        router = ModelRouter()
        with pytest.raises(KeyError) as exc_info:
            router.route_request("invalid_dept", 0.5)
        assert "não encontrado na política" in str(exc_info.value)
    
    def test_route_invalid_complexity_low(self):
        router = ModelRouter()
        with pytest.raises(ValueError) as exc_info:
            router.route_request("hr_dept", -0.1)
        assert "complexity_score deve estar entre 0.0 e 1.0" in str(exc_info.value)
    
    def test_route_invalid_complexity_high(self):
        router = ModelRouter()
        with pytest.raises(ValueError) as exc_info:
            router.route_request("hr_dept", 1.5)
        assert "complexity_score deve estar entre 0.0 e 1.0" in str(exc_info.value)
    
    def test_route_boundary_values(self):
        router = ModelRouter()
        
        model_low = router.route_request("hr_dept", 0.0)
        model_high = router.route_request("hr_dept", 1.0)
        
        assert model_low == "gpt-4o-mini"   # 0.0 < 0.5
        assert model_high == "gpt-4o"       # 1.0 >= 0.5
    
    def test_route_threshold_edge_case(self):
        router = ModelRouter()
        
        model = router.route_request("hr_dept", 0.5)
        assert model == "gpt-4o"  # >= threshold
        
        model = router.route_request("hr_dept", 0.499)
        assert model == "gpt-4o-mini"  # < threshold


class TestModelRouterWithCustomPolicy:
    """Testes com política customizada."""
    
    def test_router_with_invalid_yaml(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError):
                ModelRouter(policy_path=temp_path)
        finally:
            Path(temp_path).unlink()
    
    def test_router_with_missing_file(self):
        with pytest.raises(FileNotFoundError):
            ModelRouter(policy_path="config/nonexistent.yaml")
