import os
from threading import Lock

# Keep TensorFlow's CPU thread usage conservative on small Render instances.
# These must be set before importing model_loader (which may import TensorFlow).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Do not import/load TensorFlow or the CNN model when Gunicorn starts.
# Load them only when the first prediction request arrives.
model = None
class_names = []
preprocess_image = None
predict_plant = None
model_error = None
model_lock = Lock()


def ensure_model_loaded():
    """Load the ML model once, on demand, rather than during app startup."""
    global model, class_names, preprocess_image, predict_plant, model_error

    if model is not None:
        return True

    with model_lock:
        if model is not None:
            return True

        if model_error is not None:
            return False

        try:
            # Import lazily so /health can run without importing TensorFlow.
            from model_loader import (
                load_model,
                preprocess_image as _preprocess_image,
                predict_plant as _predict_plant,
            )

            loaded_model, loaded_class_names = load_model()
            if loaded_model is None:
                raise RuntimeError("load_model() returned no model")

            model = loaded_model
            class_names = loaded_class_names
            preprocess_image = _preprocess_image
            predict_plant = _predict_plant

            print(f"Model loaded successfully with {len(class_names)} classes", flush=True)
            return True
        except Exception as exc:
            model_error = str(exc)
            print(f"Error loading ML model: {exc}", flush=True)
            return False


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    if not ensure_model_loaded():
        return jsonify({"error": "ML model could not be loaded. Check the ML service logs."}), 503

    try:
        image_file = request.files["image"]
        image_bytes = image_file.read()
        if not image_bytes:
            return jsonify({"error": "The uploaded image is empty"}), 400

        processed_image = preprocess_image(image_bytes)
        plant_name, confidence = predict_plant(model, processed_image, class_names)

        return jsonify({
            "plantName": plant_name,
            "confidence": float(confidence),
        })
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    # Local development only. Render uses the Gunicorn start command.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
