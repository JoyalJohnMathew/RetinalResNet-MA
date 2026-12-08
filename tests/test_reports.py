import json
import pytest

from app.reporting import generate_json_report, generate_pdf_report


@pytest.fixture
def sample_prediction_data():
    return {
        "predicted_class": "Macular Scar",
        "predicted_index": 5,
        "is_healthy": False,
        "status_category": "Non-Healthy (Pathology Detected)",
        "confidence": 0.9932,
        "confidence_percentage": 99.32,
        "probabilities": [
            {"class_name": "Macular Scar", "percentage": 99.32, "probability": 0.9932, "is_healthy": False},
            {"class_name": "Pterygium", "percentage": 0.23, "probability": 0.0023, "is_healthy": False},
            {"class_name": "Healthy", "percentage": 0.05, "probability": 0.0005, "is_healthy": True},
        ],
        "feature_dim": 512,
        "metadata": {
            "experiment": "E1",
            "latency_ms": 142.5,
        },
        "shap_explanation": {
            "available": True,
            "method": "SHAP TreeExplainer",
            "mean_abs_shap": 0.045,
            "max_abs_shap": 0.12,
            "top_positive_features": [
                {"feature_name": "Latent Feature #42", "shap_value": 0.12, "impact": "Increases log-odds"},
            ],
            "top_negative_features": [
                {"feature_name": "Latent Feature #105", "shap_value": -0.08, "impact": "Decreases log-odds"},
            ],
        },
        "disclaimer": "RESEARCH PROTOTYPE ONLY: Not for clinical diagnosis."
    }


def test_generate_pdf_report_valid_pdf_stream(sample_prediction_data):
    pdf_bytes = generate_pdf_report(sample_prediction_data, filename="sample.jpg", consent_given=True)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    # Every valid PDF file starts with header bytes %PDF-
    assert pdf_bytes.startswith(b"%PDF-")


def test_generate_pdf_report_with_unavailable_shap(sample_prediction_data):
    sample_prediction_data["shap_explanation"] = {
        "available": False,
        "message": "Explanation unavailable",
        "error": "Library incompatibility",
    }
    pdf_bytes = generate_pdf_report(sample_prediction_data, filename="sample.jpg", consent_given=False)
    assert pdf_bytes.startswith(b"%PDF-")


def test_generate_json_report_structure(sample_prediction_data):
    json_report = generate_json_report(sample_prediction_data, filename="patient_01.jpg", consent_given=True)
    assert isinstance(json_report, dict)
    assert json_report["image_filename"] == "patient_01.jpg"
    assert json_report["research_consent_granted"] is True
    assert json_report["prediction_summary"]["predicted_class"] == "Macular Scar"
    assert json_report["prediction_summary"]["is_healthy"] is False
    assert "disclaimer" in json_report
    assert "RESEARCH PROTOTYPE" in json_report["disclaimer"]

    # Verify JSON serializability
    serialized = json.dumps(json_report)
    assert len(serialized) > 0
