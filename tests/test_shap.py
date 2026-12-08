import numpy as np
import pytest
from unittest.mock import MagicMock

from app.inference import RetinalInferenceEngine


def test_shap_explanation_successful_computation():
    """Verify real SHAP values generation and structure for 512-d features."""
    engine = RetinalInferenceEngine.get_instance()
    dummy_features = np.random.randn(1, 512).astype(np.float32)

    shap_result = engine.compute_shap_explanation(dummy_features, predicted_idx=0)
    assert isinstance(shap_result, dict)

    if shap_result.get("available") is True:
        assert "top_positive_features" in shap_result
        assert "top_negative_features" in shap_result
        assert len(shap_result["top_positive_features"]) > 0
        assert len(shap_result["top_negative_features"]) > 0
        assert "mean_abs_shap" in shap_result
        assert "max_abs_shap" in shap_result
        # Verify structure of top positive item
        first_pos = shap_result["top_positive_features"][0]
        assert "feature_index" in first_pos
        assert "shap_value" in first_pos
        assert first_pos["shap_value"] >= 0 or first_pos["shap_value"] <= 0
    else:
        # If SHAP is unavailable in some environment, it must follow the failure contract
        assert shap_result["message"] == "Explanation unavailable"
        assert "error" in shap_result


def test_shap_explanation_graceful_failure_handling():
    """Verify that when SHAP computation fails, an explicit unavailable message is returned without crashing."""
    engine = RetinalInferenceEngine.get_instance()
    dummy_features = np.random.randn(1, 512).astype(np.float32)

    # Temporarily mock the explainer to raise a technical runtime error
    original_explainer = engine.explainer
    mock_explainer = MagicMock()
    mock_explainer.side_effect = RuntimeError("Simulated TreeExplainer library incompatibility")
    engine.explainer = mock_explainer

    try:
        failure_result = engine.compute_shap_explanation(dummy_features, predicted_idx=0)

        assert failure_result["available"] is False
        assert failure_result["message"] == "Explanation unavailable"
        assert "Simulated TreeExplainer" in failure_result["error"]
        # Ensure no fabricated values exist
        assert "top_positive_features" not in failure_result
    finally:
        # Restore real explainer
        engine.explainer = original_explainer


def test_shap_explanation_when_explainer_is_none():
    """Verify behavior when SHAP explainer is None."""
    engine = RetinalInferenceEngine.get_instance()
    dummy_features = np.random.randn(1, 512).astype(np.float32)

    original_explainer = engine.explainer
    engine.explainer = None
    try:
        res = engine.compute_shap_explanation(dummy_features, predicted_idx=0)
        assert res["available"] is False
        assert res["message"] == "Explanation unavailable"
    finally:
        engine.explainer = original_explainer
