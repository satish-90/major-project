import os
import json
import io
import hashlib

import streamlit as st
from PIL import Image

from image_validation.image_validator import validate_image


# --------------------------------------------------
# 1. PAGE CONFIGURATION & CUSTOM STYLING
# --------------------------------------------------

st.set_page_config(
    page_title="Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Center and constrain main workspace for balanced readability */
    .block-container {
        max-width: 1080px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Botanical Hero Header */
    .hero-banner {
        background: linear-gradient(135deg, #064e3b 0%, #047857 55%, #10b981 100%);
        color: #ffffff;
        padding: 2rem 2.25rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(6, 78, 59, 0.22);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.3);
        color: #ecfdf5;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.75rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
        line-height: 1.2;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1rem;
        line-height: 1.55;
        margin: 0;
        color: #d1fae5;
        max-width: 780px;
    }

    /* Pipeline Step Pills */
    .step-strip {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.5rem;
    }
    .step-pill {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: #334155;
    }
    .step-pill strong {
        color: #065f46;
        display: block;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.15rem;
    }

    /* Section Card Headers */
    .card-header {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }

    /* Empty Preview Placeholder */
    .preview-placeholder {
        border: 2px dashed #cbd5e1;
        border-radius: 14px;
        background: #f8fafc;
        padding: 2.25rem 1.5rem;
        text-align: center;
        color: #64748b;
        margin-top: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .preview-placeholder .icon {
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
    }

    /* Treatment & Guidance Card */
    .guidance-card {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 5px solid #16a34a;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }

    /* Primary Button Polish */
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 10px;
        font-weight: 600;
        padding-top: 0.65rem;
        padding-bottom: 0.65rem;
    }

    @media (max-width: 768px) {
        .step-strip {
            grid-template-columns: 1fr;
        }
        .hero-title {
            font-size: 1.6rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 2. LOAD SUPPORTED CROPS
# --------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CLASS_NAMES_PATH = os.path.join(
    PROJECT_DIR, "model", "class_names.json"
)

try:
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    supported_crops = sorted({
        name.split("___")[0].replace("_", " ").strip()
        for name in class_names
        if isinstance(name, str) and "___" in name
    })

    if not supported_crops:
        st.error("No supported crops found in class_names.json.")
        st.stop()

except (FileNotFoundError, json.JSONDecodeError) as error:
    st.error(f"Could not load crop names: {error}")
    st.stop()


# --------------------------------------------------
# 3. INITIALIZE SESSION STATE
# --------------------------------------------------

if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None

if "recommendation" not in st.session_state:
    st.session_state.recommendation = None

if "last_input_signature" not in st.session_state:
    st.session_state.last_input_signature = None

if "questionnaire_loading" not in st.session_state:
    st.session_state.questionnaire_loading = False


# --------------------------------------------------
# 4. HERO HEADER & WORKFLOW OVERVIEW
# --------------------------------------------------

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">AI Plant Pathology &bull; {len(supported_crops)} Crops &bull; {len(class_names)} Classes</div>
        <h1 class="hero-title">🌿 Crop Disease Detection</h1>
        <p class="hero-subtitle">
            Upload a crop leaf image and select its crop type. The system will validate the leaf,
            predict the disease, and provide suitable management guidance when needed.
        </p>
    </div>
    <div class="step-strip">
        <div class="step-pill">
            <strong>1. Leaf Screening</strong>
            CLIP verifies the photo shows a clear crop leaf.
        </div>
        <div class="step-pill">
            <strong>2. Disease Diagnosis</strong>
            EfficientNetB3 classifies within your chosen crop.
        </div>
        <div class="step-pill">
            <strong>3. Care Guidance</strong>
            Tailored management steps from your field context.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 5 & 6. CROP SELECTION & IMAGE UPLOAD WORKSPACE
# --------------------------------------------------

left_col, right_col = st.columns([1.05, 0.95], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<div class="card-header">🌱 Input Details</div>', unsafe_allow_html=True)

        crop_options = ["Select a crop"] + supported_crops + ["Other"]

        selected_crop = st.selectbox(
            "Select the type of crop leaf",
            options=crop_options,
            index=0
        )

        uploaded = st.file_uploader(
            "Upload leaf image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        detect_clicked = st.button(
            "Validate and Detect Disease",
            type="primary",
            width="stretch"
        )

image_bytes = None
input_signature = None

with right_col:
    with st.container(border=True):
        st.markdown('<div class="card-header">🖼️ Leaf Preview</div>', unsafe_allow_html=True)

        if uploaded is not None:
            image_bytes = uploaded.getvalue()

            input_signature = hashlib.sha256(
                image_bytes + selected_crop.encode("utf-8")
            ).hexdigest()

            try:
                original_image = Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

                st.image(
                    original_image,
                    caption="Original uploaded image",
                    width="stretch"
                )

            except Exception:
                st.error("Invalid image file. Please upload a valid image.")
                st.stop()
        else:
            st.markdown(
                """
                <div class="preview-placeholder">
                    <div class="icon">🍃</div>
                    <div><strong>No leaf image uploaded yet</strong></div>
                    <div style="font-size:0.85rem; margin-top:0.35rem;">
                        Upload a well-lit, close-up JPG, PNG, or WEBP photo of a single leaf.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------
# 7. CLEAR OLD RESULTS WHEN INPUT CHANGES
# --------------------------------------------------

if (
    st.session_state.last_input_signature is not None
    and input_signature != st.session_state.last_input_signature
):
    st.session_state.prediction_data = None
    st.session_state.recommendation = None
    st.session_state.last_input_signature = None
    st.session_state.questionnaire_loading = False


# --------------------------------------------------
# 8. VALIDATE AND PREDICT
# --------------------------------------------------

if detect_clicked:

    if selected_crop == "Select a crop":
        st.error("Please select the crop type.")
        st.stop()

    if selected_crop == "Other":
        st.error(
            "This crop is not supported by the model. "
            "Please select a supported crop."
        )
        st.stop()

    if image_bytes is None:
        st.error("Please upload a crop leaf image.")
        st.stop()

    # Validate the uploaded image.
    with st.spinner("Validating image..."):
        try:
            validation_result = validate_image(
                io.BytesIO(image_bytes)
            )
        except Exception as error:
            st.error("Image validation failed.")
            st.exception(error)
            st.stop()

    st.subheader("Image Validation Result")

    if not validation_result.get("accepted", False):
        st.error(
            validation_result.get(
                "message",
                "Image rejected. Please upload a suitable leaf image."
            )
        )
        st.info("Disease prediction was not performed.")
        st.stop()

    st.success(
        validation_result.get(
            "message",
            "Image accepted by the validator."
        )
    )

    # Predict disease.
    try:
        from predict import predict_image

        with st.spinner(f"Predicting disease for {selected_crop}..."):
            result = predict_image(
                io.BytesIO(image_bytes),
                selected_crop
            )

        st.session_state.prediction_data = {
            "crop": selected_crop,
            "result": result,
            "signature": input_signature,
        }

        st.session_state.recommendation = None
        st.session_state.last_input_signature = input_signature
        st.session_state.questionnaire_loading = False

    except Exception as error:
        st.error("Disease prediction failed.")
        st.exception(error)
        st.stop()


# --------------------------------------------------
# 9. DISPLAY DISEASE PREDICTION
# --------------------------------------------------

prediction_data = st.session_state.prediction_data

if (
    prediction_data is not None
    and prediction_data["signature"] == input_signature
):

    result = prediction_data["result"]
    predicted_crop = prediction_data["crop"]
    confidence = float(result["confidence"])

    display_name = result["display_name"]

    # Detect whether the predicted class is Healthy.
    is_healthy = "healthy" in display_name.casefold()

    # Healthy is accepted only when confidence is at least 80%.
    healthy_with_high_confidence = (
        is_healthy and confidence >= 0.80
    )

    st.divider()

    with st.container(border=True):
        st.subheader("Disease Prediction")

        if healthy_with_high_confidence:
            st.success("🌿 The leaf appears healthy!")

            st.progress(min(max(confidence, 0.0), 1.0))

            st.write(
                f"The model identified this {predicted_crop} leaf as "
                f"healthy with {confidence * 100:.2f}% confidence."
            )

            st.info(
                "No disease-specific treatment is needed based on this "
                "prediction. Continue normal crop care and monitor the "
                "plant for any new symptoms."
            )

            # Clear any old treatment recommendation.
            st.session_state.recommendation = None

        else:
            pred_col, metric_col = st.columns([2, 1])

            with pred_col:
                st.success(display_name)
                st.progress(min(max(confidence, 0.0), 1.0))

            with metric_col:
                st.metric(
                    "Confidence",
                    f"{confidence * 100:.2f}%"
                )

            # --------------------------------------------------
            # LOW CONFIDENCE CHECK: BELOW 50%
            # Skip questionnaire and API call.
            # --------------------------------------------------

            if confidence < 0.50:

                st.warning(
                    "⚠️ The prediction confidence is too low to identify "
                    "the disease reliably. The displayed disease name may "
                    "be incorrect."
                )

                reason_col, action_col = st.columns(2, gap="medium")

                with reason_col:
                    st.subheader("Possible Reasons")
                    st.markdown(
                        """
                        - **Unclear image:** The image may be blurry, dark, or out of focus.
                        - **Incorrect crop selection:** The selected crop may not match the uploaded leaf.
                        - **Unknown disease:** The disease may not be included in the model's training dataset.
                        - **Unclear symptoms:** The visible leaf damage may not match the patterns learned by the model.
                        - **Image quality issues:** Shadows or excessive brightness may hide important symptoms.
                        """
                    )

                with action_col:
                    st.subheader("What Should You Do?")
                    st.markdown(
                        """
                        1. Upload a clear, well-lit image of a single leaf.
                        2. Check that the selected crop type is correct.
                        3. Try another image showing the affected area clearly.
                        4. If the result remains uncertain, consult a local agricultural expert.
                        """
                    )

                st.info(
                    "Treatment recommendations have been skipped because "
                    "the prediction is unreliable."
                )

            else:

                # --------------------------------------------------
                # EXISTING CONFIDENCE WARNINGS
                # --------------------------------------------------

                if is_healthy:
                    st.warning(
                        "The model predicted a healthy leaf, but confidence "
                        "is below 80%. The result is uncertain. Check that "
                        "the selected crop type is correct. Please upload a "
                        "clearer image or consult an agricultural expert."
                    )

                elif confidence < 0.60:
                    st.warning(
                        "Low confidence. The model may have misidentified "
                        "the disease, or the actual disease may not be in "
                        "the dataset. Consult an agricultural expert."
                    )

                elif confidence < 0.80:
                    st.info(
                        "Moderate confidence. Verify the prediction before "
                        "deciding on treatment."
                    )

                # --------------------------------------------------
                # 10. FARMER QUESTIONNAIRE
                # --------------------------------------------------

                st.divider()
                st.subheader("🌱 Tell Us More About Your Crop")

                st.write(
                    "Answer these questions to help tailor the "
                    "crop-management guidance."
                )

                # A placeholder lets us remove the form from the screen
                # immediately after submission.
                questionnaire_placeholder = st.empty()

                submitted = False
                questionnaire = None

                if not st.session_state.questionnaire_loading:

                    with questionnaire_placeholder.container():

                        with st.form("farmer_questionnaire"):

                            q_col1, q_col2 = st.columns(2, gap="large")

                            with q_col1:
                                crop_stage = st.selectbox(
                                    "1. What stage is the crop in?",
                                    [
                                        "Seedling",
                                        "Vegetative growth",
                                        "Flowering",
                                        "Fruiting or harvest stage",
                                        "Not sure",
                                    ],
                                    index=1
                                )

                                severity = st.radio(
                                    "2. How severe are the symptoms?",
                                    [
                                        "Mild — a few spots",
                                        "Moderate — some leaves affected",
                                        "Severe — widespread damage or wilting",
                                        "Not sure",
                                    ],
                                    index=1
                                )

                                spread = st.radio(
                                    "3. How much of the crop is affected?",
                                    [
                                        "One or two leaves",
                                        "A few plants",
                                        "Many plants or most of the field",
                                        "Not sure",
                                    ],
                                    index=1
                                )

                            with q_col2:
                                duration = st.radio(
                                    "4. When did you first notice the symptoms?",
                                    [
                                        "Within the last 2 days",
                                        "3–7 days ago",
                                        "More than a week ago",
                                        "Not sure",
                                    ],
                                    index=1
                                )

                                weather = st.radio(
                                    "5. What has the weather been like recently?",
                                    [
                                        "Humid or rainy",
                                        "Hot and dry",
                                        "Cool or wet",
                                        "Mixed or not sure",
                                    ],
                                    index=0
                                )

                                region = st.text_input(
                                    "6. Where is the crop being grown? (Optional)",
                                    placeholder="e.g. Karnataka, India"
                                )

                            submitted = st.form_submit_button(
                                "Get Treatment Recommendations",
                                type="primary",
                                width="stretch"
                            )

                            if submitted:
                                questionnaire = {
                                    "crop_stage": crop_stage,
                                    "severity": severity,
                                    "spread": spread,
                                    "duration": duration,
                                    "weather": weather,
                                    "region": region.strip() or "Not provided",
                                }

                # --------------------------------------------------
                # 11. GENERATE RECOMMENDATION
                # --------------------------------------------------

                if submitted and questionnaire is not None:

                    # Remove the form so it cannot appear as a second
                    # box behind the loading message.
                    questionnaire_placeholder.empty()

                    st.session_state.questionnaire_loading = True

                    try:
                        from treatment import recommend_treatment

                        with st.spinner(
                            "Generating crop-management recommendations..."
                        ):
                            recommendation = recommend_treatment(
                                crop=predicted_crop,
                                disease=display_name,
                                confidence=confidence,
                                questionnaire=questionnaire,
                            )

                        st.session_state.recommendation = {
                            "signature": input_signature,
                            "text": recommendation,
                        }

                    except Exception as error:
                        st.error(
                            "Could not generate recommendations. Check your "
                            "Gemini API key, internet connection, model "
                            "availability, and quota."
                        )
                        st.warning(str(error))

                    finally:
                        st.session_state.questionnaire_loading = False

                # --------------------------------------------------
                # 12. DISPLAY RECOMMENDATION
                # --------------------------------------------------

                saved_recommendation = st.session_state.recommendation

                if (
                    saved_recommendation is not None
                    and saved_recommendation["signature"] == input_signature
                ):
                    st.divider()
                    with st.container(border=True):
                        st.subheader("🌿 Treatment and Management Guidance")
                        st.markdown(saved_recommendation["text"])


# --------------------------------------------------
# 13. DISCLAIMER
# --------------------------------------------------

st.markdown("---")
st.warning(
    "This application provides AI-generated guidance, not a confirmed "
    "diagnosis. "
    "Consult a qualified agricultural expert when results are uncertain. "
    "Follow local product labels and regulations before using pesticides."
)
