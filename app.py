
import os
import numpy as np
import tensorflow as tf

from flask import Flask, request, render_template_string
from PIL import Image, UnidentifiedImageError
from io import BytesIO

# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_SIZE = (224, 224)

MODEL_PATH = os.path.join(
    BASE_DIR, "final_heart_model.keras"
)

CLASS_NAMES = [
    "Normal Heart",
    "Cardiomegaly",
    "Congenital Disease",
    "Ventricular Hypertrophy"
]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# =====================================================
# 2. LOAD MODEL
# =====================================================

print("Loading CardioCare AI model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Final model not found!")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("[SUCCESS] Final heart model loaded.")
print("Model output shape:", model.output_shape)

# =====================================================
# 3. HTML WEBSITE
# =====================================================

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>CardioCare AI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            font-family: Arial, sans-serif;
            background: #eef5f8;
            margin: 0;
            padding: 30px 15px;
            color: #243746;
        }

        .container {
            max-width: 750px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        }

        h1 {
            text-align: center;
            color: #087e8b;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            color: #64748b;
            margin-bottom: 30px;
        }

        .upload-box {
            border: 2px dashed #0b9ca7;
            padding: 30px;
            text-align: center;
            border-radius: 12px;
            background: #f5fcfd;
        }

        input[type=file] {
            margin: 20px 0;
            max-width: 100%;
        }

        button {
            background: #087e8b;
            color: white;
            border: none;
            padding: 13px 25px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
        }

        button:hover {
            background: #05636e;
        }

        .result {
            margin-top: 30px;
            padding: 20px;
            background: #f1f9fa;
            border-radius: 12px;
        }

        .prediction {
            font-size: 23px;
            font-weight: bold;
            color: #087e8b;
        }

        .preview {
            width: 100%;
            max-width: 350px;
            display: block;
            margin: 20px auto;
            border-radius: 10px;
        }

        .bar-container {
            margin: 17px 0;
        }

        .bar-label {
            display: flex;
            justify-content: space-between;
            font-size: 14px;
            margin-bottom: 6px;
        }

        .bar {
            height: 13px;
            background: #dce8ed;
            border-radius: 10px;
            overflow: hidden;
        }

        .fill {
            height: 100%;
            background: #0799a5;
            border-radius: 10px;
        }

        .error {
            background: #fff0f0;
            color: #b42318;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
        }

        .disclaimer {
            font-size: 12px;
            color: #64748b;
            text-align: center;
            margin-top: 25px;
            line-height: 1.5;
        }
    </style>
</head>

<body>

<div class="container">

    <h1>CardioCare AI</h1>

    <p class="subtitle">
        Smarter Heart Screening Through Artificial Intelligence
    </p>

    <div class="upload-box">

        <h3>Upload Heart X-ray Image</h3>

        <form method="POST" enctype="multipart/form-data">

            <input
                type="file"
                name="xray"
                accept=".jpg,.jpeg,.png"
                required
            >

            <br>

            <button type="submit">
                Analyze X-ray
            </button>

        </form>

    </div>

    {% if error %}
        <div class="error">
            {{ error }}
        </div>
    {% endif %}

    {% if result %}

        <div class="result">

            <h2>Prediction Results</h2>

            <img
                class="preview"
                src="data:image/jpeg;base64,{{ image_data }}"
                alt="Uploaded X-ray"
            >

            <p>Predicted Classification:</p>

            <div class="prediction">
                {{ result.label }}
            </div>

            <p>
                Confidence:
                <strong>{{ "%.2f"|format(result.confidence * 100) }}%</strong>
            </p>

            <hr>

            <h3>All Class Probabilities</h3>

            {% for item in result.probabilities %}

                <div class="bar-container">

                    <div class="bar-label">
                        <span>{{ item.label }}</span>
                        <strong>{{ "%.2f"|format(item.value * 100) }}%</strong>
                    </div>

                    <div class="bar">
                        <div class="fill"
                             style="width: {{ item.value * 100 }}%">
                        </div>
                    </div>

                </div>

            {% endfor %}

        </div>

    {% endif %}

    <div class="disclaimer">
        Research and educational demonstration only.
        This AI prediction is not a medical diagnosis.
        Consult a qualified healthcare professional for medical advice.
    </div>

</div>

</body>
</html>
"""

# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image_file):

    image = Image.open(image_file).convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array, image

# =====================================================
# 5. PREDICTION
# =====================================================

def predict_image(image_array):

    prediction = model.predict(
        image_array,
        verbose=0
    )

    prediction = np.asarray(prediction)

    if prediction.shape != (1, 4):
        raise ValueError(
            f"Expected output shape (1, 4), "
            f"received {prediction.shape}"
        )

    scores = prediction[0].astype(np.float64)

    # Check whether output is already probabilities

    if (
        np.all(scores >= 0)
        and np.all(scores <= 1)
        and np.isclose(np.sum(scores), 1.0, atol=0.01)
    ):
        probabilities = scores

    else:
        exp_scores = np.exp(
            scores - np.max(scores)
        )

        probabilities = (
            exp_scores / np.sum(exp_scores)
        )

    predicted_class = int(
        np.argmax(probabilities)
    )

    return {
        "class_index": predicted_class,
        "label": CLASS_NAMES[predicted_class],
        "confidence": float(
            probabilities[predicted_class]
        ),
        "probabilities": [
            {
                "label": CLASS_NAMES[i],
                "value": float(probabilities[i])
            }
            for i in range(4)
        ]
    }

# =====================================================
# 6. WEBSITE ROUTES
# =====================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    image_data = None
    error = None

    if request.method == "POST":

        if "xray" not in request.files:
            error = "Please upload an X-ray image."

        else:

            uploaded_file = request.files["xray"]

            if uploaded_file.filename == "":
                error = "No image selected."

            else:

                try:

                    # Validate and preprocess image
                    image_array, original_image = preprocess_image(
                        uploaded_file.stream
                    )

                    # Perform prediction
                    result = predict_image(image_array)

                    # Convert preview to JPEG for website
                    image_buffer = BytesIO()

                    original_image.save(
                        image_buffer,
                        format="JPEG"
                    )

                    import base64

                    image_data = base64.b64encode(
                        image_buffer.getvalue()
                    ).decode("utf-8")

                    print("[SUCCESS] Prediction completed.")
                    print("Result:", result["label"])

                except (UnidentifiedImageError, OSError):
                    error = "Invalid image. Please upload a valid JPG or PNG."

                except Exception as e:
                    print("[ERROR]", str(e))
                    error = "Prediction failed. Please try again."

    return render_template_string(
        HTML_PAGE,
        result=result,
        image_data=image_data,
        error=error
    )

# =====================================================
# 7. HEALTH CHECK
# =====================================================

@app.route("/health")
def health():

    return {
        "status": "healthy",
        "application": "CardioCare AI",
        "model": "final_heart_model.keras",
        "classes": CLASS_NAMES
    }

# =====================================================
# 8. RUN SERVER
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000))
    )
