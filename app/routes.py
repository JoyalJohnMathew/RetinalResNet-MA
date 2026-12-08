import json
import logging
import os
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path

from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    render_template,
    request,
    send_file,
)
from PIL import Image
from werkzeug.utils import secure_filename

from app.config import Config
from app.inference import RetinalInferenceEngine
from app.reporting import generate_json_report, generate_pdf_report

logger = logging.getLogger(__name__)
bp = Blueprint("main", __name__)


def allowed_file(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in Config.ALLOWED_EXTENSIONS


@bp.route("/")
def index():
    return render_template("index.html", version=Config.VERSION)


@bp.route("/api/health", methods=["GET"])
def health_check():
    try:
        engine = RetinalInferenceEngine.get_instance()
        return jsonify({
            "status": "healthy",
            "models_loaded": engine.is_loaded,
            "classes_count": len(engine.class_names),
            "classes": engine.class_names,
            "device": str(engine.device),
            "feature_dim": Config.FEATURE_DIM,
            "metadata": engine.metadata,
        })
    except Exception as e:
        logger.error(f"Health check failed: {e}", exc_info=True)
        return jsonify({
            "status": "error",
            "message": str(e),
        }), 500


@bp.route("/api/sample", methods=["GET"])
def get_sample_image():
    """Provides sample fundus image for one-click UI demonstration."""
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "sample_fundus.jpeg"
    if not sample_path.is_file():
        return jsonify({"error": "Sample image not found on server"}), 404
    return send_file(sample_path, mimetype="image/jpeg", as_attachment=False)


@bp.route("/api/predict", methods=["POST"])
def predict():
    # 1. Validate file presence
    if "image" not in request.files:
        return jsonify({"error": "No image file provided in upload request."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Invalid file format. Supported formats: {', '.join(sorted(Config.ALLOWED_EXTENSIONS))}"
        }), 400

    raw_bytes = file.read()
    if len(raw_bytes) == 0:
        return jsonify({"error": "Uploaded file is empty."}), 400

    # 2. Verify valid image structure using PIL
    try:
        with Image.open(BytesIO(raw_bytes)) as test_img:
            test_img.verify()
        with Image.open(BytesIO(raw_bytes)) as pil_img:
            img_width, img_height = pil_img.size
            img_mode = pil_img.mode
    except Exception as e:
        return jsonify({"error": f"Uploaded file is not a valid decodable image: {e}"}), 400

    # 3. Check Research Contribution Consent
    consent_val = request.form.get("consent", "false").lower()
    consent_granted = consent_val in ("true", "1", "yes", "on")

    # 4. Handle storage: ONLY persist if explicit consent is granted
    saved_research_path = None
    if consent_granted:
        try:
            Config.RESEARCH_DATA_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = secure_filename(file.filename) or "image.jpg"
            unique_id = str(uuid.uuid4())[:12]
            dest_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{unique_id}_{safe_name}"
            dest_path = Config.RESEARCH_DATA_DIR / dest_name
            with open(dest_path, "wb") as f_out:
                f_out.write(raw_bytes)
            saved_research_path = str(dest_path)
            logger.info(f"Image securely archived for research under informed consent: {dest_path}")
        except Exception as e:
            logger.error(f"Failed to archive consented research image: {e}")
    else:
        logger.info("Research consent was not given: image will be processed ephemerally in memory.")

    # 5. Execute Prediction
    try:
        engine = RetinalInferenceEngine.get_instance()
        prediction = engine.predict(raw_bytes, include_shap=True)

        # Append image and consent metadata
        prediction["image_info"] = {
            "filename": secure_filename(file.filename),
            "width": img_width,
            "height": img_height,
            "mode": img_mode,
            "size_bytes": len(raw_bytes),
            "consent_granted": consent_granted,
        }

        # If consented, also write prediction log alongside the image
        if consent_granted and saved_research_path:
            meta_path = Path(saved_research_path).with_suffix(".json")
            try:
                with open(meta_path, "w", encoding="utf-8") as meta_f:
                    json.dump({
                        "filename": file.filename,
                        "timestamp": datetime.now().isoformat(),
                        "consent": True,
                        "predicted_class": prediction["predicted_class"],
                        "confidence": prediction["confidence"],
                    }, meta_f, indent=2)
            except Exception as e:
                logger.warning(f"Could not write research metadata: {e}")

        return jsonify(prediction)

    except Exception as e:
        logger.error(f"Prediction failed with technical error: {e}", exc_info=True)
        return jsonify({
            "error": "Prediction pipeline encountered an error.",
            "details": str(e)
        }), 500


@bp.route("/api/report/pdf", methods=["POST"])
def export_pdf():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No prediction payload provided"}), 400

        filename = data.get("image_info", {}).get("filename", "fundus_scan.jpg")
        consent = data.get("image_info", {}).get("consent_granted", False)

        pdf_bytes = generate_pdf_report(data, filename=filename, consent_given=consent)

        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=RetinalResNetMA_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            }
        )
    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}", exc_info=True)
        return jsonify({"error": f"Failed to generate PDF report: {e}"}), 500


@bp.route("/api/report/json", methods=["POST"])
def export_json():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No prediction payload provided"}), 400

        filename = data.get("image_info", {}).get("filename", "fundus_scan.jpg")
        consent = data.get("image_info", {}).get("consent_granted", False)

        json_report = generate_json_report(data, filename=filename, consent_given=consent)

        return Response(
            json.dumps(json_report, indent=2),
            mimetype="application/json",
            headers={
                "Content-Disposition": f"attachment; filename=RetinalResNetMA_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            }
        )
    except Exception as e:
        logger.error(f"Failed to generate JSON report: {e}", exc_info=True)
        return jsonify({"error": f"Failed to generate JSON report: {e}"}), 500
