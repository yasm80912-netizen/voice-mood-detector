import sounddevice as sd
import numpy as np
import librosa

fs = 44100
seconds = 4

print("🎤 Speak now...")
audio = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
sd.wait()

audio = audio.flatten()

# MFCC feature extraction
mfcc = librosa.feature.mfcc(y=audio, sr=fs, n_mfcc=13)
mfcc_mean = np.mean(mfcc)

# Simple rule-based mood detection
if mfcc_mean > -150:
    mood = "HAPPY 😊"
elif mfcc_mean > -250:
    mood = "NEUTRAL 😐"
else:
    mood = "SAD 😔"

print("🎯 Detected Mood:", mood)
