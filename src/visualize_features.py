from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Get project root directory
project_root = Path(__file__).parent.parent

# Select one car recording and one tram recording
car_file = next((project_root / "data" / "raw" / "car").glob("*.wav"))
tram_file = next((project_root / "data" / "raw" / "tram").glob("*.wav"))

# Load audio files
y_car, sr_car = librosa.load(car_file, sr=None)
y_tram, sr_tram = librosa.load(tram_file, sr=None)

# Analysis parameters
wLen = int(0.032 * sr_car)  # 32 ms window
hop = int(0.008 * sr_car)   # 8 ms hop size

# Hamming window
window = np.hamming(wLen)

# ======================
# SPECTROGRAMS
# ======================

# Compute STFT for both recordings
D_car = librosa.stft(
    y_car,
    n_fft=wLen,
    win_length=wLen,
    hop_length=hop,
    window=window
)

D_tram = librosa.stft(
    y_tram,
    n_fft=wLen,
    win_length=wLen,
    hop_length=hop,
    window=window
)

# Convert amplitudes to dB scale
D_car_db = librosa.amplitude_to_db(np.abs(D_car), ref=np.max)
D_tram_db = librosa.amplitude_to_db(np.abs(D_tram), ref=np.max)

# ======================
# MFCCS
# ======================

# Extract 13 MFCC coefficients
mfcc_car = librosa.feature.mfcc(
    y=y_car,
    sr=sr_car,
    n_mfcc=13
)

mfcc_tram = librosa.feature.mfcc(
    y=y_tram,
    sr=sr_tram,
    n_mfcc=13
)

# ======================
# PLOT EVERYTHING IN ONE FIGURE
# ======================

fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# Car spectrogram
img1 = librosa.display.specshow(
    D_car_db,
    sr=sr_car,
    hop_length=hop,
    x_axis="time",
    y_axis="hz",
    ax=ax[0, 0]
)
ax[0, 0].set_title(f"Car Spectrogram\n{car_file.name}")
fig.colorbar(img1, ax=ax[0, 0], format="%+2.0f dB")

# Tram spectrogram
img2 = librosa.display.specshow(
    D_tram_db,
    sr=sr_tram,
    hop_length=hop,
    x_axis="time",
    y_axis="hz",
    ax=ax[0, 1]
)
ax[0, 1].set_title(f"Tram Spectrogram\n{tram_file.name}")
fig.colorbar(img2, ax=ax[0, 1], format="%+2.0f dB")

# Car MFCC
img3 = librosa.display.specshow(
    mfcc_car,
    x_axis="time",
    ax=ax[1, 0]
)
ax[1, 0].set_title(f"Car MFCC\n{car_file.name}")
ax[1, 0].set_ylabel("MFCC Coefficient Index")
fig.colorbar(img3, ax=ax[1, 0], label="Coefficient Value")

# Tram MFCC
img4 = librosa.display.specshow(
    mfcc_tram,
    x_axis="time",
    ax=ax[1, 1]
)
ax[1, 1].set_title(f"Tram MFCC\n{tram_file.name}")
ax[1, 1].set_ylabel("MFCC Coefficient Index")
fig.colorbar(img4, ax=ax[1, 1], label="Coefficient Value")
ax[1, 0].set_yticks(range(13))
ax[1, 0].set_yticklabels(range(1, 14))
ax[1, 1].set_yticks(range(13))
ax[1, 1].set_yticklabels(range(1, 14))

plt.suptitle("Comparison of Car and Tram Audio Features", fontsize=16)

plt.tight_layout()
plt.show()