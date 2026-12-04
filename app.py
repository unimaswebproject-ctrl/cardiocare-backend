
import os
import time
import logging
from io import BytesIO

import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify
from flask_cors import CORS


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("CardioCare")

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Normal Heart",
    "Cardiomegaly",
    "Congenital Disease",
    "Ventricular Hypertrophy"
]


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_PATHS = {
    "best_model": "best_heart_model.keras",
    "final_model": "final_heart_model.keras"
}

models = {}


# ==========================================
# 3. LOAD AI MODELS
# ==========================================

def load_models():

    logger.info("======================================")
    logger.info("Loading CardioCare AI models...")
    logger.info("======================================")

    for model_name, model_path in MODEL_PATHS.items():

        start_time = time.perf_counter()

        try:

            logger.info("Loading model: %s", model_name)

            model = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            models[model_name] = model

            elapsed = time.perf_counter() - start_time

            logger.info(
                "%s loaded successfully in %.2f seconds",
                model_name,
                elapsed
            )

        except Exception:

            logger.exception(
                "Failed to load model: %s",
                model_name
            )

    logger.info("Models loaded: %s", list(models.keys()))
    logger.info("======================================")


load_models()


# ==========================================
# 4. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_file):

    start_time = time.perf_counter()

    image = Image.open(BytesIO(image_file)).convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(image, dtype=np.float32)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    elapsed = time.perf_counter() - start_time

    logger.info(
        "[CardioCare] Image preprocessing: %.3f seconds",
        elapsed
    )

    return image_array, elapsed


# ==========================================
# 5. MODEL PREDICTION
# ==========================================

def predict_with_model(model, image_array):

    start_time = time.perf_counter()

    predictions = model.predict(
        image_array,
        verbose=0
    )

    elapsed = time.perf_counter() - start_time

    predictions = np.asarray(predictions)

    predictions = predictions.reshape(-1)

    if len(predictions) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} outputs, "
            f"but received {len(predictions)}."
        )

    # Convert logits to probabilities when necessary.
    if not (
        np.all(predictions >= 0)
        and np.all(predictions <= 1)
        and np.isclose(np.sum(predictions), 1.0, atol=0.01)
    ):

        exp_values = np.exp(
            predictions - np.max(predictions)
        )

        predictions = exp_values / np.sum(exp_values)

    predicted_index = int(np.argmax(predictions))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(predictions[predicted_index])

    class_scores = {
        CLASS_NAMES[i]: round(float(predictions[i]), 4)
        for i in range(len(CLASS_NAMES))
    }

    logger.info(
        "[CardioCare] Model inference: %.3f seconds",
        elapsed
    )

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "class_scores": class_scores,
        "prediction_time_seconds": round(elapsed, 3)
    }


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "application": "CardioCare AI",
        "status": "running",
        "models_loaded": list(models.keys())
    })


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy" if models else "unhealthy",
        "loaded_models": list(models.keys())
    })


# ==========================================
# 8. X-RAY PREDICTION ENDPOINT
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    request_start = time.perf_counter()

    logger.info("[CardioCare] Prediction request received")

    # Check whether models are available.
    if not models:

        logger.error("[CardioCare] No AI models are loaded")

        return jsonify({
            "success": False,
            "error": "AI models are not available."
        }), 503

    # Check uploaded image.
    if "image" not in request.files:

        logger.warning("[CardioCare] No image uploaded")

        return jsonify({
            "success": False,
            "error": "Please upload an image using the 'image' field."
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":

        logger.warning("[CardioCare] Empty filename")

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    try:

        # ----------------------------------
        # Read uploaded image
        # ----------------------------------

        upload_start = time.perf_counter()

        image_bytes = uploaded_file.read()

        upload_elapsed = time.perf_counter() - upload_start

        logger.info("[CardioCare] Image received after upload")
        logger.info(
            "[CardioCare] Image size: %.2f KB",
            len(image_bytes) / 1024
        )
        logger.info(
            "[CardioCare] Upload reading time: %.3f seconds",
            upload_elapsed
        )

        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "Uploaded image is empty."
            }), 400

        # ----------------------------------
        # Preprocess image
        # ----------------------------------

        image_array, preprocessing_time = preprocess_image(
            image_bytes
        )

        # ----------------------------------
        # Run both AI models
        # ----------------------------------

        results = {}
        errors = {}

        for model_name, model in models.items():

            logger.info(
                "[CardioCare] Starting prediction: %s",
                model_name
            )

            model_start = time.perf_counter()

            try:

                model_result = predict_with_model(
                    model,
                    image_array
                )

                total_model_time = (
                    time.perf_counter() - model_start
                )

                model_result["total_execution_time_seconds"] = round(
                    total_model_time, 3
                )

                results[model_name] = model_result

                logger.info(
                    "[CardioCare] %s completed in %.3f seconds",
                    model_name,
                    total_model_time
                )

            except Exception as error:

                logger.exception(
                    "[CardioCare] Prediction failed for %s",
                    model_name
                )

                errors[model_name] = str(error)

        # ----------------------------------
        # Compare model predictions
        # ----------------------------------

        models_agree = None

        if len(results) == 2:

            predictions_list = [
                result["predicted_class"]
                for result in results.values()
            ]

            models_agree = (
                predictions_list[0] == predictions_list[1]
            )

        # ----------------------------------
        # Total execution time
        # ----------------------------------

        total_time = time.perf_counter() - request_start

        logger.info("======================================")
        logger.info("[CardioCare] PREDICTION SUMMARY")
        logger.info(
            "[CardioCare] Preprocessing: %.3f seconds",
            preprocessing_time
        )
        logger.info(
            "[CardioCare] Total request time: %.3f seconds",
            total_time
        )
        logger.info("[CardioCare] Models completed: %s", list(results.keys()))
        logger.info("======================================")

        if not results:

            return jsonify({
                "success": False,
                "errors": errors,
                "message": "All model predictions failed."
            }), 500

        return jsonify({

            "success": True,

            "results": results,

            "models_agree": models_agree,

            "errors": errors,

            "timing": {
                "upload_reading_seconds": round(upload_elapsed, 3),
                "preprocessing_seconds": round(preprocessing_time, 3),
                "total_request_seconds": round(total_time, 3)
            },

            "disclaimer": (
                "CardioCare is an experimental research tool. "
                "Its predictions are not a medical diagnosis "
                "and must not replace professional medical assessment."
            )

        })

    except UnidentifiedImageError:

        logger.exception("[CardioCare] Invalid image format")

        return jsonify({
            "success": False,
            "error": "Invalid image. Please upload a valid image."
        }), 400

    except Exception as error:

        logger.exception("[CardioCare] Unexpected prediction error")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ==========================================
# 9. FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    logger.warning("[CardioCare] Uploaded file exceeds 10 MB")

    return jsonify({
        "success": False,
        "error": "Image is too large. Maximum size is 10 MB."
    }), 413


# ==========================================
# 10. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )
