import streamlit as st

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

@st.cache_resource
def load_pipeline():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=MODEL_NAME)

def analyze_text(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Please enter some text.")
    classifier = load_pipeline()
    # This pretrained model is binary (POSITIVE/NEGATIVE); map low-confidence cases to neutral.
    prediction = classifier(text[:4000], truncation=True)[0]
    raw_label = prediction["label"].upper()
    score = float(prediction["score"])
    if score < 0.60:
        label = "neutral"
    else:
        label = "positive" if raw_label == "POSITIVE" else "negative"
    return {"label": label, "score": score, "model": MODEL_NAME}
