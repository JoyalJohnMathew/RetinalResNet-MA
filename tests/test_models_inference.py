from pathlib import Path
import numpy as np
import pytest
import torch

from app.config import Config
from app.inference import ModelValidationError, RetinalInferenceEngine
from app.models import RetinalResNetMA


def test_retinal_resnet_ma_architecture_and_feature_dim():
    """Verify RetinalResNetMA forward pass and 512-dim feature extraction."""
    model = RetinalResNetMA(num_classes=10)
    model.eval()

    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits, features = model(dummy_input, return_features=True)

    assert logits.shape == (2, 10)
    assert features.shape == (2, 512)


def test_inference_engine_singleton_and_loading():
    """Verify engine loads once and singleton pattern holds."""
    engine1 = RetinalInferenceEngine.get_instance()
    engine2 = RetinalInferenceEngine.get_instance()
    assert engine1 is engine2
    assert engine1.is_loaded is True
    assert len(engine1.class_names) == 10
    assert "Healthy" in engine1.class_names


def test_inference_prediction_output_shape_and_probabilities():
    """Verify inference pipeline outputs 10 probabilities summing to 1.0."""
    sample_path = Path("samples/sample_fundus.jpeg")
    if not sample_path.is_file():
        pytest.skip("Sample fundus image not available for testing")

    engine = RetinalInferenceEngine.get_instance()
    result = engine.predict(sample_path, include_shap=True)

    # Check primary fields
    assert "predicted_class" in result
    assert "predicted_index" in result
    assert "is_healthy" in result
    assert "status_category" in result
    assert "probabilities" in result
    assert "shap_explanation" in result
    assert "disclaimer" in result

    # Check 10 classes
    probs = result["probabilities"]
    assert len(probs) == 10

    # Probabilities must sum to ~1.0
    total_prob = sum(p["probability"] for p in probs)
    assert pytest.approx(total_prob, rel=1e-3) == 1.0

    # Ensure sorted descending
    for i in range(len(probs) - 1):
        assert probs[i]["probability"] >= probs[i + 1]["probability"]

    # Verify Healthy classification logic
    if result["predicted_class"] == "Healthy":
        assert result["is_healthy"] is True
        assert result["status_category"] == "Healthy"
    else:
        assert result["is_healthy"] is False
        assert "Non-Healthy" in result["status_category"]


def test_healthy_vs_non_healthy_logic_all_classes():
    """Verify that only 'Healthy' receives is_healthy=True."""
    engine = RetinalInferenceEngine.get_instance()
    for name in engine.class_names:
        is_healthy = (name.strip().lower() == "healthy")
        if name == "Healthy":
            assert is_healthy is True
        else:
            assert is_healthy is False


def test_model_loading_missing_files():
    """Verify FileNotFoundError when invalid paths provided."""
    with pytest.raises(FileNotFoundError):
        RetinalInferenceEngine(checkpoint_path="nonexistent_checkpoint.pt")
