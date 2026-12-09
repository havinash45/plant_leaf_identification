import os
import io

# Set limits before importing TensorFlow to reduce CPU thread-pool overhead.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras

# Apply the same limits through the TensorFlow API when possible.
try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    # TensorFlow may already have initialized its runtime.
    pass

DEFAULT_CLASS_NAMES = ["Unknown_Plant"]
IMAGE_SIZE = (224, 224)


def load_model():
    """Load the trained plant identification model for inference."""
    base = os.path.dirname(__file__)
    model_path = os.path.join(base, "models", "plant_classifier.h5")
    if not os.path.exists(model_path):
        model_path = os.path.join(base, "models", "nematode_classifier.h5")

    if os.path.exists(model_path):
        # compile=False skips restoring training-only optimizer/loss state.
        model = keras.models.load_model(model_path, compile=False)
        class_names_file = os.path.join(base, "models", "class_names.txt")
        if os.path.exists(class_names_file):
            with open(class_names_file, "r", encoding="utf-8") as file:
                class_names = [line.strip() for line in file if line.strip()]
        else:
            class_names = DEFAULT_CLASS_NAMES
    else:
        # Retained to match the existing development fallback behavior.
        print("Warning: No trained model found. Using placeholder model.")
        model = create_placeholder_model()
        class_names = DEFAULT_CLASS_NAMES

    return model, class_names


def create_placeholder_model():
    """Create the same small placeholder CNN used by the original module."""
    model = keras.Sequential([
        keras.layers.Input(shape=(224, 224, 3)),
        keras.layers.Conv2D(32, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(64, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Conv2D(128, (3, 3), activation="relu"),
        keras.layers.MaxPooling2D(2, 2),
        keras.layers.Flatten(),
        keras.layers.Dense(512, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(len(DEFAULT_CLASS_NAMES), activation="softmax"),
    ])
    # Compilation is not required for inference.
    return model


def preprocess_image(image_bytes):
    """Preprocess images using the same OpenCV resizing flow as the original."""
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")

    image_array = np.array(image)
    image_resized = cv2.resize(image_array, IMAGE_SIZE)
    image_normalized = image_resized.astype("float32") / 255.0
    return np.expand_dims(image_normalized, axis=0)


def predict_plant(model, processed_image, class_names):
    """Run a single-image inference pass and return plant name and confidence."""
    # Calling the model directly avoids the extra predict() data-adapter pipeline.
    output = model(processed_image, training=False)
    if hasattr(output, "numpy"):
        output = output.numpy()
    predictions = np.asarray(output)

    top_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][top_index])
    name = class_names[top_index] if top_index < len(class_names) else "Unknown"
    return name, confidence
