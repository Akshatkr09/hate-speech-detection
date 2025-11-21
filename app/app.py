import streamlit as st
import tempfile
import os
from audio_utils import load_audio, transcribe_audio, analyze_audio_features
from detection_utils import detect_hate_speech, classify_hate_target, highlight_offensive_words, categorize_severity
from visualization_utils import plot_waveform

st.set_page_config(page_title="Hate Speech Audio Detector", layout="centered")

st.title("🎧 Hate Speech Detector from Audio")
st.markdown("Upload a `.wav` file to detect **toxicity** and **offensive language**.")

uploaded_file = st.file_uploader("Upload Audio File (.wav)", type=["wav"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # Load and visualize audio
    y, sr = load_audio(tmp_path)
    plot_waveform(y, sr)

    # Audio feature analysis
    duration, rms = analyze_audio_features(y, sr)
    col1, col2 = st.columns(2)
    col1.metric("Duration (s)", f"{duration:.2f}")
    col2.metric("RMS", f"{rms:.5f}")

    # Transcription
    st.subheader("📝 Transcription")
    text = transcribe_audio(tmp_path)

    if not text:
        st.warning("No clear speech detected or recognition failed.")
    elif text == "Error in Speech Recognition API":
        st.error("Speech Recognition API unavailable. Check your internet connection.")
    else:
        st.success("Transcription completed.")
        st.text(text)

        # Hate Speech Detection
        st.subheader("🔍 Hate Speech Detection")
        results = detect_hate_speech(text)
        for res in results:
            st.write(f"- {res['label']}: `{res['score']:.2f}`")

        toxicity_score = next((r['score'] for r in results if 'toxic' in r['label'].lower()), results[0]['score'])
        severity = categorize_severity(toxicity_score)
        st.markdown(f"### Severity Level: {severity}")

        # Offensive word highlighting
        st.subheader("🚨 Offensive Word Highlighting")
        st.markdown(highlight_offensive_words(text))

        # Hate target classification
        st.subheader("🎯 Target Classification")
        target = classify_hate_target(text)
        for label, score in zip(target["labels"], target["scores"]):
            st.write(f"- {label}: `{score:.2f}`")

    # Cleanup temp file
    os.remove(tmp_path)
