import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def resolve_model_path(env_var_name: str, relative_default: str, fallback_path: str = None) -> Path:
    env_val = os.getenv(env_var_name)
    if env_val:
        p = Path(env_val)
        if p.is_file():
            return p.resolve()
        # Also check relative to BASE_DIR
        candidate = (BASE_DIR / env_val).resolve()
        if candidate.is_file():
            return candidate

    candidate_rel = (BASE_DIR / relative_default).resolve()
    if candidate_rel.is_file():
        return candidate_rel

    if fallback_path:
        candidate_fallback = Path(fallback_path).resolve()
        if candidate_fallback.is_file():
            return candidate_fallback

    return candidate_rel


class Config:
    PROJECT_NAME = "RetinalResNet-MA Fundus Classification"
    VERSION = "1.0.0"
    SECRET_KEY = os.getenv("SECRET_KEY", "retinal-resnet-ma-secret-key-2026")

    # Model paths
    E1_CHECKPOINT_PATH = resolve_model_path(
        "E1_CHECKPOINT_PATH",
        "checkpoints/E1/best_model.pt",
        r"P:\Mini project\retinal_e1_inference_bundle\checkpoints\E1\best_model.pt"
    )

    XGBOOST_MODEL_PATH = resolve_model_path(
        "XGBOOST_MODEL_PATH",
        "checkpoints/XGBoost_E1/xgboost_e1.json",
        r"P:\Mini project\retinal_e1_inference_bundle\checkpoints\XGBoost_E1\xgboost_e1.json"
    )

    # Research consent directory
    RESEARCH_DATA_DIR = Path(os.getenv("RESEARCH_DATA_DIR", BASE_DIR / "research_data")).resolve()

    # Uploads validation
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", 16 * 1024 * 1024))  # 16 MB
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}

    # Server settings
    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_PORT", 5000))
    DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "yes")

    # Feature dimensionality & image size
    FEATURE_DIM = 512
    IMAGE_SIZE = 224

    # Class mappings
    HEALTHY_CLASS_NAME = "Healthy"
