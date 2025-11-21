import re
from transformers import pipeline
import streamlit as st

@st.cache_resource
def load_models():
    toxicity_model = pipeline(
        "text-classification",
        model="unitary/unbiased-toxic-roberta",
        return_all_scores=True
    )
    zero_shot_model = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )
    return toxicity_model, zero_shot_model

toxicity_model, zero_shot_model = load_models()

def detect_hate_speech(text):
    results = toxicity_model(text)[0]
    return results

def classify_hate_target(text):
    labels = ["Racism", "Sexism", "Religious Hate", "Political Hate", "General Insult"]
    return zero_shot_model(text, candidate_labels=labels)

def highlight_offensive_words(text):
    offensive_words = {
        "fuck", "fucking", "motherfucker", "shit", "shits", "bitch",
        "bastard", "asshole", "dick", "slut", "cunt"
    }

    words = re.findall(r'\w+|[^\w\s]', text, re.UNICODE)
    highlighted = [
        f"**{word}**" if word.lower() in offensive_words else word
        for word in words
    ]
    return " ".join(highlighted)

def categorize_severity(toxicity_score):
    if toxicity_score < 0.4:
        return "✅ Mild"
    elif toxicity_score < 0.7:
        return "⚠️ Offensive"
    else:
        return "🚨 Hate Speech"
