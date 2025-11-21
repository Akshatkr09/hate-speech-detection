import soundfile as sf
import numpy as np
from pydub import AudioSegment
import speech_recognition as sr
import tempfile
import math

def load_audio(audio_path):
    y, sr = sf.read(audio_path)
    return y, sr

def transcribe_audio(audio_path):
    recognizer = sr.Recognizer()

    # Load with pydub (handles long audio better)
    audio = AudioSegment.from_wav(audio_path)
    duration_ms = len(audio)
    chunk_length_ms = 60000  # 60 seconds
    chunks = math.ceil(duration_ms / chunk_length_ms)

    full_text = ""

    for i in range(chunks):
        start = i * chunk_length_ms
        end = min((i + 1) * chunk_length_ms, duration_ms)
        chunk = audio[start:end]

        # Save temporary chunk
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_chunk:
            chunk.export(tmp_chunk.name, format="wav")
            tmp_chunk_path = tmp_chunk.name

        with sr.AudioFile(tmp_chunk_path) as source:
            audio_listened = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio_listened)
                full_text += " " + text
            except sr.UnknownValueError:
                pass  # skip unrecognized chunk
            except sr.RequestError:
                return "Error in Speech Recognition API"

    return full_text.strip()


def analyze_audio_features(y, sr):
    duration = len(y) / sr
    rms = np.sqrt(np.mean(y**2))
    return duration, rms
