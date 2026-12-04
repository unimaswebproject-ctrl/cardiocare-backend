
import os
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from io import BytesIO

# ==========================================
# CARDIOCARE CONFIGURATION
# ==========================================

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Normal Heart",
    "Cardiomegaly",
    "Congenital Disease",
    "Ventricular Hypertrophy"
]

MODEL_PATHS = {
    "best_model": "best_heart_model.keras",
    "final_model": "final_heart_model.keras"
}

# ==========================================
# LOAD BOTH TENSORFLOW MODELS
# ==========================================

models = {}

def load_models():

    for model_name, model_path in MODEL_PATHS.items():

        if not os.path.exists(model_path):
            print(f"WARNING: {model_path} not found.")
            continue

        try:
            print(f"Loading {model_name}...")

            models[model_name] = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            print(f"{model_name} loaded successfully.")

        except Exception as error:
            print(f"Error loading {model_name}: {error}")


load_models()

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Assumption: training used normalization /255
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict(model, image_array):

    output = model.predict(
        image_array,
        verbose=0
    )

    scores = np.asarray(output).reshape(-1)

    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            "Model must output exactly four class scores."
        )

    # Detect probabilities or convert logits to softmax
    if (
        np.all(scores >= 0)
        and np.all(scores <= 1)
        and np.isclose(np.sum(scores), 1.0, atol=0.02)
    ):
        probabilities = scores
    else:
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / np.sum(exp_scores)

    predicted_index = int(np.argmax(probabilities))

    return {
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(
            float(probabilities[predicted_index]) * 100,
            2
        ),
        "class_scores": {
            name: round(float(score) * 100, 2)
            for name, score in zip(
                CLASS_NAMES,
                probabilities
            )
        }
    }

# ==========================================
# HOME ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "application": "CardioCare AI",
        "status": "running",
        "models_loaded": list(models.keys())
    })

# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy",
        "loaded_models": list(models.keys())
    })

# ==========================================
# X-RAY PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict_xray():

    if "image" not in request.files:
        return jsonify({
            "error": "No X-ray image uploaded."
        }), 400

    uploaded_file = request.files["image"]

    if uploaded_file.filename == "":
        return jsonify({
            "error": "No image selected."
        }), 400

    try:

        image = Image.open(
            BytesIO(uploaded_file.read())
        )

        image_array = preprocess_image(image)

        results = {}
        errors = {}

        for model_name, model in models.items():

            try:
                results[model_name] = predict(
                    model,
                    image_array
                )

            except Exception as error:
                errors[model_name] = str(error)

        if not results:
            return jsonify({
                "error": "No models available for prediction.",
                "details": errors
            }), 503

        agreement = None

        if len(results) == 2:
            agreement = (
                results["best_model"]["predicted_class"]
                ==
                results["final_model"]["predicted_class"]
            )

        return jsonify({
            "success": True,
            "results": results,
            "models_agree": agreement,
            "errors": errors,
            "disclaimer": (
                "Experimental AI screening only. "
                "Not a medical diagnosis."
            )
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500

# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
