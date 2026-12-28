import json
import os

import numpy as np
import tensorflow as tf


# --------------------------------------------------
# 1. PROJECT PATHS AND MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "best_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR, "model", "class_names.json"
)

IMG_SIZE = (300, 300)


# --------------------------------------------------
# 2. LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

DISPLAY_NAMES = [
    name.replace("___", " — ").replace("_", " ")
    for name in class_names
]


# --------------------------------------------------
# 3. HELPER: GET CROP NAME FROM A CLASS LABEL
# --------------------------------------------------

def get_crop_name(class_name):
    """
    Extract the crop name from a PlantVillage class label.

    Example:
        Tomato___Late_blight -> Tomato
        Potato___Early_blight -> Potato
    """

    if "___" not in class_name:
        return None

    return (
        class_name.split("___", 1)[0]
        .replace("_", " ")
        .strip()
        .casefold()
    )


# --------------------------------------------------
# 4. PREDICT DISEASE FOR THE SELECTED CROP
# --------------------------------------------------

def predict_image(image_file, selected_crop):
    """
    Predict a disease only among classes belonging to selected_crop.

    Args:
        image_file: Uploaded image or image file path.
        selected_crop: Crop name selected by the user.

    Returns:
        Dictionary containing the predicted class, display name,
        confidence, and probabilities for all model classes.
    """

    if not selected_crop or selected_crop.strip().casefold() == "other":
        raise ValueError(
            "Please select a supported crop."
        )

    selected_crop_normalized = (
        selected_crop.replace("_", " ")
        .strip()
        .casefold()
    )

    # Find only the disease classes belonging to the selected crop.
    crop_indices = [
        index
        for index, class_name in enumerate(class_names)
        if get_crop_name(class_name) == selected_crop_normalized
    ]

    if not crop_indices:
        available_crops = sorted({
            class_name.split("___", 1)[0].replace("_", " ")
            for class_name in class_names
            if "___" in class_name
        })

        raise ValueError(
            f"No disease classes found for '{selected_crop}'. "
            f"Supported crops: {', '.join(available_crops)}"
        )

    # --------------------------------------------------
    # A. READ ORIGINAL IMAGE
    # --------------------------------------------------

    if isinstance(image_file, (str, bytes, os.PathLike)):
        raw = tf.io.read_file(str(image_file))
    else:
        image_file.seek(0)
        raw = tf.convert_to_tensor(
            image_file.read(),
            dtype=tf.string
        )

    # --------------------------------------------------
    # B. PREPROCESS IMAGE
    # --------------------------------------------------

    img = tf.io.decode_image(
        raw,
        channels=3,
        expand_animations=False
    )

    img.set_shape([None, None, 3])

    img = tf.cast(img, tf.float32)

    img = tf.image.resize(
        img,
        IMG_SIZE,
        method="bilinear"
    )

    # --------------------------------------------------
    # C. RUN MODEL
    # --------------------------------------------------

    all_probabilities = model.predict(
        tf.expand_dims(img, 0),
        verbose=0
    )[0]

    if len(all_probabilities) != len(class_names):
        raise ValueError(
            "The model output count does not match class_names.json. "
            "Check your model and class mapping."
        )

    # --------------------------------------------------
    # D. FILTER TO SELECTED CROP
    # --------------------------------------------------

    crop_probabilities = all_probabilities[crop_indices]

    # Select the highest-scoring disease within this crop only.
    local_index = int(np.argmax(crop_probabilities))
    predicted_index = crop_indices[local_index]

    predicted_class = class_names[predicted_index]
    predicted_display_name = DISPLAY_NAMES[predicted_index]

    # This is the original model score for the selected class.
    original_confidence = float(
        all_probabilities[predicted_index]
    )

    # Normalize scores among the selected crop's classes.
    # This indicates relative preference within the selected crop,
    # not a calibrated probability that the prediction is correct.
    crop_total = float(np.sum(crop_probabilities))

    if crop_total > 0:
        crop_relative_probabilities = (
            crop_probabilities / crop_total
        )
    else:
        crop_relative_probabilities = np.zeros_like(
            crop_probabilities
        )

    relative_confidence = float(
        crop_relative_probabilities[local_index]
    )

    return {
        "class_name": predicted_class,
        "display_name": predicted_display_name,
        "confidence": original_confidence,
        "relative_confidence": relative_confidence,
        "probabilities": all_probabilities,
        "selected_crop": selected_crop,
        "crop_classes": [
            class_names[index]
            for index in crop_indices
        ],
    }