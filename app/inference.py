import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import xgboost as xgb
from PIL import Image

from app.config import Config
from app.models import RetinalResNetMA
from app.preprocessing import preprocess_fundus_image

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class ModelValidationError(Exception):
    """Raised when model weights or architectures fail integrity checks."""
    pass


class RetinalInferenceEngine:
    _instance: Optional["RetinalInferenceEngine"] = None

    def __init__(self, checkpoint_path: Union[str, Path] = None, xgboost_path: Union[str, Path] = None):
        self.checkpoint_path = Path(checkpoint_path or Config.E1_CHECKPOINT_PATH)
        self.xgboost_path = Path(xgboost_path or Config.XGBOOST_MODEL_PATH)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor: Optional[RetinalResNetMA] = None
        self.classifier: Optional[xgb.XGBClassifier] = None
        self.class_names: List[str] = []
        self.explainer: Optional[Any] = None
        self.metadata: Dict[str, Any] = {}
        self.is_loaded: bool = False

        self._load_models()

    @classmethod
    def get_instance(cls, checkpoint_path: Union[str, Path] = None, xgboost_path: Union[str, Path] = None) -> "RetinalInferenceEngine":
        """Get or initialize singleton instance."""
        if cls._instance is None:
            cls._instance = cls(checkpoint_path, xgboost_path)
        return cls._instance

    def _load_models(self) -> None:
        """Validate and load E1 feature extractor and XGBoost classifier once."""
        logger.info(f"Loading RetinalResNet-MA inference engine on device: {self.device}")

        # 1. Validate files exist
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"E1 PyTorch checkpoint not found at: {self.checkpoint_path}")
        if not self.xgboost_path.is_file():
            raise FileNotFoundError(f"XGBoost model file not found at: {self.xgboost_path}")

        # 2. Load and validate E1 Checkpoint
        logger.info(f"Loading E1 checkpoint from {self.checkpoint_path}")
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except Exception as e:
            raise ModelValidationError(f"Failed to load PyTorch checkpoint: {e}") from e

        if checkpoint.get("experiment") != "E1":
            raise ModelValidationError(f"The supplied checkpoint is not E1. Found: {checkpoint.get('experiment')}")
        if checkpoint.get("use_clahe") is not True:
            raise ModelValidationError("Expected an E1 checkpoint trained with CLAHE (use_clahe=True).")
        if checkpoint.get("image_size") != Config.IMAGE_SIZE:
            raise ModelValidationError(
                f"Unexpected image size in checkpoint: {checkpoint.get('image_size')}, expected {Config.IMAGE_SIZE}"
            )

        self.class_names = checkpoint.get("class_names", [])
        if len(self.class_names) != 10:
            raise ModelValidationError(f"Expected 10 class names in checkpoint, found {len(self.class_names)}.")

        self.metadata = {
            "experiment": checkpoint.get("experiment"),
            "image_size": checkpoint.get("image_size"),
            "use_clahe": checkpoint.get("use_clahe"),
            "epoch": checkpoint.get("epoch"),
            "val_loss": checkpoint.get("val_loss"),
            "val_accuracy": checkpoint.get("val_accuracy"),
            "class_names": self.class_names,
            "device": str(self.device),
        }

        # 3. Instantiate and load feature extractor weights
        feature_extractor = RetinalResNetMA(num_classes=len(self.class_names)).to(self.device)
        try:
            feature_extractor.load_state_dict(checkpoint["model_state_dict"])
        except Exception as e:
            raise ModelValidationError(f"Failed to load state dict into RetinalResNetMA: {e}") from e
        feature_extractor.eval()
        self.feature_extractor = feature_extractor

        # 4. Load and validate XGBoost model
        logger.info(f"Loading XGBoost model from {self.xgboost_path}")
        classifier = xgb.XGBClassifier()
        try:
            classifier.load_model(str(self.xgboost_path))
        except Exception as e:
            raise ModelValidationError(f"Failed to load XGBoost model: {e}") from e

        if getattr(classifier, "n_features_in_", None) != Config.FEATURE_DIM:
            raise ModelValidationError(
                f"XGBoost expects {getattr(classifier, 'n_features_in_', None)} features, but E1 produces {Config.FEATURE_DIM}."
            )

        model_classes = np.asarray(classifier.classes_)
        expected_classes = np.arange(len(self.class_names))
        if not np.array_equal(model_classes, expected_classes):
            raise ModelValidationError(
                f"XGBoost classes {model_classes.tolist()} do not match expected indices {expected_classes.tolist()}."
            )
        self.classifier = classifier

        # 5. Initialize SHAP Explainer
        self._init_shap_explainer()

        self.is_loaded = True
        logger.info("Inference engine initialized successfully with trained models.")

    def _init_shap_explainer(self) -> None:
        """Initialize SHAP TreeExplainer safely."""
        try:
            import shap
            self.explainer = shap.TreeExplainer(self.classifier)
            logger.info("SHAP TreeExplainer initialized successfully.")
        except Exception as e:
            logger.warning(f"Could not initialize SHAP TreeExplainer: {e}")
            self.explainer = None

    def compute_shap_explanation(self, features_np: np.ndarray, predicted_idx: int) -> Dict[str, Any]:
        """
        Compute real SHAP values for the 512-d feature vector.
        Never fabricate values. If SHAP fails or is unavailable, return clear explanation unavailable message.
        """
        if self.explainer is None:
            return {
                "available": False,
                "message": "Explanation unavailable",
                "error": "SHAP explainer was not initialized or library is incompatible.",
            }

        try:
            # TreeExplainer on XGBClassifier
            shap_output = self.explainer(features_np)
            values = shap_output.values

            # Determine shape: for multiclass, values shape is typically (1, 512, 10) or list of (1, 512)
            if isinstance(values, list):
                class_shap = np.asarray(values[predicted_idx][0], dtype=float)
            elif values.ndim == 3:
                # Shape: (1, n_features, n_classes)
                class_shap = values[0, :, predicted_idx].astype(float)
            elif values.ndim == 2:
                class_shap = values[0, :].astype(float)
            else:
                raise ValueError(f"Unexpected SHAP values shape: {values.shape}")

            # Top positive and negative contributing feature indices
            sorted_indices = np.argsort(class_shap)
            top_negative_indices = sorted_indices[:5].tolist()
            top_positive_indices = sorted_indices[::-1][:5].tolist()

            top_positive = [
                {
                    "feature_index": int(i),
                    "feature_name": f"Latent Feature #{i}",
                    "shap_value": round(float(class_shap[i]), 5),
                    "impact": "Increases log-odds of predicted condition",
                }
                for i in top_positive_indices
            ]

            top_negative = [
                {
                    "feature_index": int(i),
                    "feature_name": f"Latent Feature #{i}",
                    "shap_value": round(float(class_shap[i]), 5),
                    "impact": "Decreases log-odds of predicted condition",
                }
                for i in top_negative_indices
            ]

            # Summary statistics
            return {
                "available": True,
                "method": "SHAP TreeExplainer (Latent Feature Contributions)",
                "predicted_class": self.class_names[predicted_idx],
                "base_value": (
                    float(shap_output.base_values[0, predicted_idx])
                    if hasattr(shap_output, "base_values") and shap_output.base_values.ndim > 1
                    else None
                ),
                "top_positive_features": top_positive,
                "top_negative_features": top_negative,
                "mean_abs_shap": round(float(np.mean(np.abs(class_shap))), 6),
                "max_abs_shap": round(float(np.max(np.abs(class_shap))), 6),
            }

        except Exception as e:
            logger.error(f"Technical error computing SHAP explanation: {e}", exc_info=True)
            return {
                "available": False,
                "message": "Explanation unavailable",
                "error": str(e),
            }

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, bytes],
        include_shap: bool = True
    ) -> Dict[str, Any]:
        """
        Run end-to-end prediction:
        1. Exact E1 Preprocessing (RGB -> CLAHE -> Resize 224x224 -> ImageNet Normalization)
        2. E1 RetinalResNet-MA 512-dim feature vector extraction
        3. XGBoost multiclass probability prediction across 10 classes
        4. Healthy vs Non-Healthy classification
        5. Real SHAP explanation (with graceful failure handling)
        """
        if not self.is_loaded:
            raise RuntimeError("Inference engine models are not loaded.")

        start_time = time.perf_counter()

        # Step 1: Preprocessing
        image_tensor, clahe_image = preprocess_fundus_image(image_input, return_clahe_image=True)
        image_tensor = image_tensor.to(self.device)

        # Step 2: Extract 512-dim features with E1
        with torch.inference_mode():
            _, features = self.feature_extractor(image_tensor, return_features=True)

        features_np = features.detach().cpu().numpy().astype(np.float32)

        if features_np.shape != (1, Config.FEATURE_DIM):
            raise ValueError(f"Expected feature shape (1, {Config.FEATURE_DIM}), got {features_np.shape}")

        # Step 3: XGBoost classification
        probabilities = self.classifier.predict_proba(features_np)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_class = self.class_names[predicted_idx]
        confidence = float(probabilities[predicted_idx])

        # Step 4: Healthy vs Non-Healthy determination
        is_healthy = (predicted_class.strip().lower() == Config.HEALTHY_CLASS_NAME.lower())
        status_category = "Healthy" if is_healthy else "Non-Healthy (Pathology Detected)"

        # Class probabilities mapping
        all_probabilities = []
        for idx, name in enumerate(self.class_names):
            prob = float(probabilities[idx])
            all_probabilities.append({
                "class_index": idx,
                "class_name": name,
                "probability": round(prob, 6),
                "percentage": round(prob * 100, 2),
                "is_healthy": (name.strip().lower() == Config.HEALTHY_CLASS_NAME.lower()),
            })

        # Sort descending by probability
        sorted_probabilities = sorted(all_probabilities, key=lambda x: x["probability"], reverse=True)

        # Step 5: SHAP explanation
        shap_result = (
            self.compute_shap_explanation(features_np, predicted_idx)
            if include_shap
            else {"available": False, "message": "SHAP calculation skipped"}
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "predicted_class": predicted_class,
            "predicted_index": predicted_idx,
            "is_healthy": is_healthy,
            "status_category": status_category,
            "confidence": round(confidence, 6),
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": sorted_probabilities,
            "raw_probabilities_canonical": [round(float(p), 6) for p in probabilities],
            "feature_dim": Config.FEATURE_DIM,
            "features_summary": {
                "l2_norm": round(float(np.linalg.norm(features_np)), 4),
                "min": round(float(np.min(features_np)), 4),
                "max": round(float(np.max(features_np)), 4),
                "mean": round(float(np.mean(features_np)), 4),
            },
            "shap_explanation": shap_result,
            "metadata": {
                **self.metadata,
                "latency_ms": elapsed_ms,
            },
            "disclaimer": (
                "RESEARCH PROTOTYPE ONLY: This application uses an experimental deep learning and XGBoost model "
                "for retinal fundus feature analysis. It is NOT a clinically validated medical device and MUST NOT "
                "be used as a substitute for professional clinical diagnosis or ophthalmic consultation."
            )
        }
