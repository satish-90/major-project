
import os
import json

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor


# --------------------------------------------------
# 1. PROJECT PATHS AND SUPPORTED CROPS
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CLASS_NAMES_PATH = os.path.join(
    PROJECT_DIR, "model", "class_names.json"
)

if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}"
    )

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

SUPPORTED_CROPS = sorted({
    name.split("___")[0].replace("_", " ").strip()
    for name in class_names
    if isinstance(name, str) and "___" in name
})

if not SUPPORTED_CROPS:
    raise ValueError(
        "No supported crops found in model/class_names.json."
    )


# --------------------------------------------------
# 2. LOAD CLIP
# --------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(MODEL_NAME)

clip_model = CLIPModel.from_pretrained(MODEL_NAME)
clip_model = clip_model.to(DEVICE)
clip_model.eval()


# --------------------------------------------------
# 3. VALIDATION SETTINGS
# --------------------------------------------------

# These are cosine similarity scores, not probabilities.
# Treat them as initial values and tune them using test images.
MIN_CROP_SIMILARITY = 0.22
MIN_LEAF_MARGIN = 0.04


# --------------------------------------------------
# 4. TEXT PROMPTS
# --------------------------------------------------

def build_prompts():
    """Create descriptions for supported crops and invalid subjects."""

    crop_prompts = {}

    for crop in SUPPORTED_CROPS:
        crop_prompts[crop] = [
            f"a close-up photo of a healthy {crop} leaf",
            f"a close-up photo of a diseased {crop} leaf",
            f"a photograph of a {crop} plant leaf showing disease symptoms",
            f"a photograph of the foliage of a {crop} plant",
            f"a single {crop} leaf photographed outdoors",
            f"a real agricultural photograph of {crop} leaves",
            f"a close-up of a {crop} leaf with spots or discoloration",
        ]

    negative_prompts = [
        # Trees and scenery
        "a photograph of a large oak tree",
        "a photograph of oak tree branches and leaves",
        "a photograph of a forest with many trees",
        "a photograph of a dense green forest canopy",
        "a photograph of trees in a woodland",
        "a photograph of a landscape with trees in the distance",
        "a photograph of a tree trunk and its branches",
        "a photograph of ornamental trees in a park",
        "a photograph of a landscape with no close-up plant leaf",
        "a photograph of a wide view of a green forest",
        "a photograph of a tree canopy filling the image",

        # Other plants and garden scenes
        "a photograph of grass covering a field",
        "a photograph of a garden with many different plants",
        "a photograph of a flower garden",
        "a photograph of a flower with no visible crop leaf",
        "a photograph of a plant pot with no clear leaf visible",
        "a photograph of a plant with leaves but no identifiable crop",
        "a photograph of a houseplant",
        "a photograph of a hedge or shrub",

        # Unrelated subjects
        "a photograph of a person",
        "a photograph of a dog or cat",
        "a photograph of a bird or other animal",
        "a photograph of a car or vehicle",
        "a photograph of a building",
        "a photograph of food on a plate",
        "a photograph of fruit without a visible crop leaf",
        "a photograph of a document or computer screen",
        "a photograph of a household object",
    ]

    return crop_prompts, negative_prompts


CROP_PROMPTS, NEGATIVE_PROMPTS = build_prompts()


# --------------------------------------------------
# 5. EXTRACT CLIP FEATURES
# --------------------------------------------------

def extract_clip_features(inputs):
    """
    Extract normalized image and text embeddings.
    """

    with torch.inference_mode():

        # Extract image features.
        vision_outputs = clip_model.vision_model(
            pixel_values=inputs["pixel_values"],
            return_dict=True,
        )

        image_features = clip_model.visual_projection(
            vision_outputs.pooler_output
        )

        # Extract text features.
        text_kwargs = {
            "input_ids": inputs["input_ids"],
            "return_dict": True,
        }

        if inputs.get("attention_mask") is not None:
            text_kwargs["attention_mask"] = inputs["attention_mask"]

        text_outputs = clip_model.text_model(**text_kwargs)

        text_features = clip_model.text_projection(
            text_outputs.pooler_output
        )

        # Normalize the feature tensors.
        image_features = F.normalize(
            image_features.float(),
            p=2,
            dim=-1,
        )

        text_features = F.normalize(
            text_features.float(),
            p=2,
            dim=-1,
        )

    return image_features, text_features


# --------------------------------------------------
# 6. VALIDATE IMAGE
# --------------------------------------------------

def validate_image(image_file):
    """
    Validate an uploaded image before disease prediction.

    Returns:
        accepted: bool
        message: str
        crop: best matching supported crop or None
        score: cosine similarity score, not a probability
    """

    # A. Open and validate the image.
    try:
        if hasattr(image_file, "seek"):
            image_file.seek(0)

        with Image.open(image_file) as opened_image:
            image = opened_image.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        TypeError,
    ):
        return {
            "accepted": False,
            "message": (
                "Invalid image. Please upload a valid JPG, PNG, or WEBP image."
            ),
            "crop": None,
            "score": 0.0,
        }

    # B. Reject images that are too small.
    if image.width < 100 or image.height < 100:
        return {
            "accepted": False,
            "message": (
                "Image is too small. Please upload a clearer leaf photo."
            ),
            "crop": None,
            "score": 0.0,
        }

    try:
        # C. Prepare supported-crop and negative prompts.
        all_prompts = []
        prompt_crops = []

        for crop, prompts in CROP_PROMPTS.items():
            for prompt in prompts:
                all_prompts.append(prompt)
                prompt_crops.append(crop)

        negative_start = len(all_prompts)
        all_prompts.extend(NEGATIVE_PROMPTS)

        # D. Process image and text inputs.
        inputs = processor(
            text=all_prompts,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        # E. Extract embeddings.
        image_features, text_features = extract_clip_features(
            inputs
        )

        # F. Calculate cosine similarities.
        with torch.inference_mode():
            similarities = (
                image_features @ text_features.T
            )[0].detach().cpu().tolist()

        # G. Find the strongest match for each supported crop.
        crop_scores = {}

        for index, crop in enumerate(prompt_crops):
            score = similarities[index]

            if (
                crop not in crop_scores
                or score > crop_scores[crop]
            ):
                crop_scores[crop] = score

        if not crop_scores:
            return {
                "accepted": False,
                "message": (
                    "No supported crop descriptions are available."
                ),
                "crop": None,
                "score": 0.0,
            }

        best_crop = max(
            crop_scores,
            key=crop_scores.get,
        )

        best_crop_score = crop_scores[best_crop]

        # H. Compare against negative descriptions.
        negative_scores = similarities[negative_start:]

        best_negative_score = (
            max(negative_scores)
            if negative_scores
            else -1.0
        )

        # I. Reject images when a negative subject matches
        # at least as strongly as a supported crop.
        if best_negative_score >= best_crop_score:
            return {
                "accepted": False,
                "message": (
                    "Invalid image: this image appears more consistent "
                    "with trees, scenery, or another unsupported subject "
                    "than with a supported crop leaf. Please upload a "
                    "clear, close-up image of a supported crop leaf."
                ),
                "crop": None,
                "score": round(best_crop_score, 4),
            }

        # J. Reject a weak crop match.
        if best_crop_score < MIN_CROP_SIMILARITY:
            return {
                "accepted": False,
                "message": (
                    "The image does not sufficiently match a supported "
                    "crop leaf. Please upload a clear leaf photo from "
                    "a crop supported by this model."
                ),
                "crop": None,
                "score": round(best_crop_score, 4),
            }

        # K. Reject ambiguous or likely non-leaf images.
        if (
            best_crop_score - best_negative_score
            < MIN_LEAF_MARGIN
        ):
            return {
                "accepted": False,
                "message": (
                    "The image is ambiguous or may not show a supported "
                    "crop leaf. Please upload a clearer, closer leaf photo."
                ),
                "crop": None,
                "score": round(best_crop_score, 4),
            }

        # L. Accept the image for disease prediction.
        return {
            "accepted": True,
            "message": "Image passed preliminary validation.",
            "crop": best_crop,
            "score": round(best_crop_score, 4),
        }

    except Exception as error:
        import traceback

        print(f"Image validation error: {error}")
        traceback.print_exc()

        return {
            "accepted": False,
            "message": (
                "Image validation encountered an error. "
                "Check the terminal for details and try again."
            ),
            "crop": None,
            "score": 0.0,
        }
