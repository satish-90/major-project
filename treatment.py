
import os

from google import genai
from google.genai import errors


DEFAULT_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

CONFIDENCE_THRESHOLD = 0.60


def get_api_key():
    """Read API key from Streamlit secrets or environment variables."""

    try:
        import streamlit as st

        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "")


def recommend_treatment(crop, disease, confidence, questionnaire):
    """
    Low confidence: return a warning without calling Gemini.
    Higher confidence: request concise disease management guidance.
    """

    confidence = float(confidence)

    # LOW CONFIDENCE: Do not recommend disease-specific treatment.
    # This check runs locally and does not require an API call.
    if confidence < CONFIDENCE_THRESHOLD:
        return f"""
### Prediction Uncertain

- **Crop:** {crop}
- **Model prediction:** {disease}
- **Confidence:** {confidence * 100:.2f}%

The model could not reliably identify the disease. It may have
predicted incorrectly, or the actual disease may not be represented
in the training dataset.

**Recommended action:** Do not apply disease-specific pesticides
based on this prediction. Contact a local agricultural adviser or
plant disease expert for diagnosis and appropriate treatment.
""".strip()

    # HIGHER CONFIDENCE: Generate concise management advice.
    api_key = get_api_key()

    if not api_key:
        raise ValueError(
            "Gemini API key not found. Check "
            ".streamlit/secrets.toml for GEMINI_API_KEY."
        )

    answers = {
        "Crop": crop,
        "Predicted disease": disease,
        "CNN confidence": f"{confidence * 100:.2f}%",
        "Growth stage": questionnaire.get("crop_stage", "Not provided"),
        "Symptom severity": questionnaire.get("severity", "Not provided"),
        "Spread": questionnaire.get("spread", "Not provided"),
        "Duration": questionnaire.get("duration", "Not provided"),
        "Recent weather": questionnaire.get("weather", "Not provided"),
        "Region": questionnaire.get("region", "Not provided"),
    }

    prompt = f"""
You are an agricultural crop disease management assistant.

Farmer information:
{answers}

Provide a concise answer of at most 150 words.

FORMAT YOUR RESPONSE EXACTLY AS FOLLOWS:

1. **Cause:** Explain the likely cause of the predicted disease.
2. **Recommended treatment:** Provide appropriate treatment recommendations.
3. **Prevention:** Explain how to prevent the disease from spreading or recurring.
4. **Caution:** Include relevant safety advice and recommend consulting
   a local agricultural expert when appropriate.

STRICT FORMATTING RULES:
- Use exactly these four headings, in this exact order.
- Write a colon (:) immediately after every heading.
- Replace "Prediction and likely cause" with "Cause".
- Do not add, remove, rename, or reorder headings.
- Put each heading on a separate line.
- Keep each heading bold using Markdown.
- Write the explanation after each heading on the same line.
- Number the headings from 1 to 4.
- Do not include extra introductory or concluding text.
- Do not omit the colon after any heading.

EXAMPLE OUTPUT FORMAT:

1. **Cause:** [Explanation of the likely disease cause.]

2. **Recommended treatment:** [Appropriate treatment recommendations.]

3. **Prevention:** [Practical prevention measures.]

4. **Caution:** [Relevant safety advice.]

CONTENT REQUIREMENTS:
- Explain briefly why the predicted disease may occur, distinguishing
  common causes from causes actually established by the information.
- Consider the crop, growth stage, symptoms, spread, weather and region.
- Recommend practical, low-risk management steps.
- If suitable and supported by reliable knowledge, name a relevant
  fungicide, insecticide, fertilizer or other treatment product.
- Only name a chemical when it is appropriate for the specific crop
  and disease and can be recommended for the stated region.
- Never invent product names, registrations, references, doses,
  mixing instructions or pre-harvest intervals.
- Do not assume an insecticide is appropriate for a fungal disease.
- If a suitable product cannot be verified, say that a local agricultural
  adviser should confirm the approved product and its label.
- Do not prescribe chemicals solely because model confidence is high.
- Keep the answer direct. Avoid long explanations.
"""

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=DEFAULT_MODEL,
            contents=prompt,
            config={
                "temperature": 0.2,
                "max_output_tokens": 220,
            },
        )

        answer = getattr(response, "text", None)

        if not answer or not answer.strip():
            raise RuntimeError(
                "Gemini returned an empty response. Please try again."
            )

        return answer.strip()

    except errors.APIError as exc:
        status_code = getattr(exc, "code", None)

        if status_code in (500, 502, 503, 504):
            raise RuntimeError(
                "Gemini is temporarily unavailable. Your crop prediction "
                "is still available. Please try again later."
            ) from exc

        raise RuntimeError(
            "Gemini API request failed. Check the API key, model "
            "availability and quota. Details: " + str(exc)
        ) from exc
