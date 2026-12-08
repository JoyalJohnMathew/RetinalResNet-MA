import logging
from flask import Flask
from flask_cors import CORS

from app.config import Config
from app.inference import RetinalInferenceEngine
from app.routes import bp as main_bp

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)


def create_app(config_class=Config, load_models=True):
    app = Flask(__name__)
    app.config.from_object(config_class)
    CORS(app)

    # Register blueprints
    app.register_blueprint(main_bp)

    # Load models once at application startup if requested
    if load_models:
        try:
            logger.info("Initializing RetinalResNet-MA singleton engine at startup...")
            RetinalInferenceEngine.get_instance(
                checkpoint_path=app.config["E1_CHECKPOINT_PATH"],
                xgboost_path=app.config["XGBOOST_MODEL_PATH"],
            )
            logger.info("Model loading completed successfully.")
        except Exception as e:
            logger.error(f"Error during startup model loading: {e}", exc_info=True)

    return app
