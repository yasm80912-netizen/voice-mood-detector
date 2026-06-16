import streamlit as st
import numpy as np
import sounddevice as sd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.graph_objs as go
import time

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Deep Voice Emotion Analyzer",
    page_icon="🎤",
    layout="centered"
)

# ---------------- PURPLE THEME ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #6a11cb, #8e2de2);
    color: white;
}
.main {
    text-align: center;
}
.card {
    background: rgba(255,255,255,0.12);
    padding: 30px;
    border-radius: 20px;
    box-shadow: 0px 10px 30px rgba(0,0,0,0.3);
    text-align: center;
}
.big-emoji {
    font-size: 90px;
}
.mood-text {
    font-size: 36px;
    font-weight: bold;
}
.confidence {
    font-size: 18px;
    opacity: 0.9;
}
.mic {
    font-size: 60px;
    animation: glow 1.5s infinite alternate;
}
@keyframes glow {
    from { text-shadow: 0 0 10px #fff; }
    to { text-shadow: 0 0 30px #ffccff; }
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("""
<h1 style='text-align:center;'>🎧 Deep Voice Emotion Analyzer</h1>
<p style='text-align:center; font-size:18px;'>
Multi-Feature Voice & Audio State Analysis
</p>
""", unsafe_allow_html=True)

# ---------------- AUDIO SETTINGS ----------------
fs = 44100
duration = 4

# ---------------- CORE LOGIC ----------------
def analyze_audio(audio):
    energy = np.mean(np.abs(audio))
    rms = np.mean(librosa.feature.rms(y=audio))
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

    pitches, _ = librosa.piptrack(y=audio, sr=fs)
    pitch_values = pitches[pitches > 0]
    pitch = np.mean(pitch_values) if len(pitch_values) > 0 else 0

    mfcc = librosa.feature.mfcc(y=audio, sr=fs, n_mfcc=13)
    mfcc_mean = np.mean(mfcc)

    # ---------------- NO SPEECH ----------------
    if energy < 0.002:
        return "NO SPEECH", "🔇", 1.0

    # ---------------- SINGING ----------------
    if pitch > 180 and zcr < 0.08:
        return "SINGING", "🎵", 0.85

    # ---------------- CRYING ----------------
    if rms > 0.04 and pitch < 160 and zcr > 0.15:
        return "CRYING", "😭", 0.80

    # ---------------- EMOTION ----------------
    if energy > 0.02 and pitch > 180:
        return "HAPPY", "😄", 0.78
    elif energy > 0.025 and pitch < 160:
        return "ANGRY", "😡", 0.75
    elif energy < 0.01 and pitch < 150:
        return "SAD", "😢", 0.80
    else:
        return "NEUTRAL", "🙂", 0.70

# ---------------- RECORD BUTTON ----------------
if st.button("🎙️ Start Voice Analysis"):
    st.markdown("<div class='mic'>🎤</div>", unsafe_allow_html=True)
    st.info("Recording... Please speak clearly")

    recording = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype="float32"
    )
    sd.wait()

    audio = recording.flatten()

    mood, emoji, confidence = analyze_audio(audio)

    # ---------------- RESULT CARD ----------------
    st.markdown(f"""
    <div class='card'>
        <div class='big-emoji'>{emoji}</div>
        <div class='mood-text'>{mood}</div>
        <div class='confidence'>Confidence: {int(confidence*100)}%</div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- MESSAGE ----------------
    messages = {
        "HAPPY": "You sound positive and energetic 🌟",
        "SAD": "It sounds like you're feeling low. Take care 💙",
        "ANGRY": "Strong emotions detected. Try to relax 🌿",
        "NEUTRAL": "Your voice sounds calm and balanced 🙂",
        "CRYING": "Emotional distress detected. You are not alone 🤍",
        "SINGING": "Musical voice detected 🎶",
        "NO SPEECH": "No voice detected 🔇"
    }
    st.success(messages[mood])

    # ---------------- WAVEFORM ----------------
    st.subheader("🔊 Voice Waveform")
    fig, ax = plt.subplots()
    librosa.display.waveshow(audio, sr=fs, ax=ax)
    ax.set_title("Waveform")
    st.pyplot(fig)

    # ---------------- FREQUENCY SPECTRUM ----------------
    st.subheader("📊 Frequency Spectrum")
    spectrum = np.abs(np.fft.fft(audio))
    freqs = np.fft.fftfreq(len(spectrum), 1/fs)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=freqs[:len(freqs)//2],
        y=spectrum[:len(spectrum)//2],
        mode='lines'
    ))
    fig2.update_layout(
        xaxis_title="Frequency (Hz)",
        yaxis_title="Amplitude",
        template="plotly_dark"
    )
    st.plotly_chart(fig2, use_container_width=True)


