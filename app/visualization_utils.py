import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

def plot_waveform(y, sr):
    time = np.linspace(0, len(y) / sr, num=len(y))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(time, y, color='blue')
    ax.set_title("Waveform")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    st.pyplot(fig)
