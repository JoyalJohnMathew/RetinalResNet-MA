from io import BytesIO
import json
from pathlib import Path
import pytest
from PIL import Image

from app import create_app
from app.config import Config


@pytest.fixture
def client(tmp_path):
    # Set research dir to temporary path for isolated testing
    Config.RESEARCH_DATA_DIR = tmp_path / "research_test_data"
    app = create_app(Config, load_models=True)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def sample_image_bytes():
    sample_file = Path("samples/sample_fundus.jpeg")
    if sample_file.is_file():
        with open(sample_file, "rb") as f:
            return f.read()
    # Fallback to generating a dummy 224x224 JPEG
    img = Image.new("RGB", (224, 224), color=(150, 80, 50))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_index_route(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"RetinalResNet-MA" in res.data
    assert b"RESEARCH PROTOTYPE ONLY" in res.data
    assert b"newScanTopBtn" in res.data
    assert b"newScanBottomBtn" in res.data
    assert b"Start New Retinal Scan" in res.data


def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True
    assert data["classes_count"] == 10
    assert "Healthy" in data["classes"]


def test_api_sample_route(client):
    res = client.get("/api/sample")
    assert res.status_code == 200
    assert res.mimetype == "image/jpeg"
    assert len(res.data) > 0


def test_predict_no_file(client):
    res = client.post("/api/predict", data={})
    assert res.status_code == 400
    assert "No image file provided" in res.get_json()["error"]


def test_predict_invalid_extension(client):
    data = {
        "image": (BytesIO(b"dummy text content"), "test_file.txt"),
    }
    res = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "Invalid file format" in res.get_json()["error"]


def test_predict_corrupted_image(client):
    data = {
        "image": (BytesIO(b"not a valid jpeg or png binary stream"), "corrupt.jpg"),
    }
    res = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "not a valid decodable image" in res.get_json()["error"]


def test_predict_success_without_consent_does_not_save_image(client, sample_image_bytes):
    data = {
        "image": (BytesIO(sample_image_bytes), "patient_scan.jpg"),
        "consent": "false",
    }
    res = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert res.status_code == 200
    payload = res.get_json()

    # Verify prediction attributes
    assert "predicted_class" in payload
    assert "is_healthy" in payload
    assert "confidence" in payload
    assert len(payload["probabilities"]) == 10
    assert payload["image_info"]["consent_granted"] is False

    # Verify NO image saved to research dir
    saved_files = list(Config.RESEARCH_DATA_DIR.glob("*"))
    assert len(saved_files) == 0


def test_predict_success_with_consent_archives_image(client, sample_image_bytes):
    data = {
        "image": (BytesIO(sample_image_bytes), "consented_scan.jpg"),
        "consent": "true",
    }
    res = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert res.status_code == 200
    payload = res.get_json()

    assert payload["image_info"]["consent_granted"] is True

    # Verify image was archived into research directory
    saved_images = list(Config.RESEARCH_DATA_DIR.glob("*consented_scan.jpg"))
    assert len(saved_images) == 1

    # Verify accompanying metadata JSON exists
    saved_meta = list(Config.RESEARCH_DATA_DIR.glob("*.json"))
    assert len(saved_meta) == 1


def test_export_pdf_route(client, sample_image_bytes):
    # First get a valid prediction
    res = client.post("/api/predict", data={
        "image": (BytesIO(sample_image_bytes), "scan.jpg"),
        "consent": "false"
    }, content_type="multipart/form-data")
    prediction = res.get_json()

    # Request PDF export
    pdf_res = client.post("/api/report/pdf", json=prediction)
    assert pdf_res.status_code == 200
    assert pdf_res.mimetype == "application/pdf"
    assert pdf_res.data.startswith(b"%PDF-")


def test_export_json_route(client, sample_image_bytes):
    res = client.post("/api/predict", data={
        "image": (BytesIO(sample_image_bytes), "scan.jpg"),
        "consent": "false"
    }, content_type="multipart/form-data")
    prediction = res.get_json()

    # Request JSON export
    json_res = client.post("/api/report/json", json=prediction)
    assert json_res.status_code == 200
    assert json_res.mimetype == "application/json"
    doc = json_res.get_json()
    assert doc["prediction_summary"]["predicted_class"] == prediction["predicted_class"]
