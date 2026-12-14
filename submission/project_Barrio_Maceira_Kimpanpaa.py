"""
Car vs. Tram Audio Classification

COMP.SGN.120 - Introduction to Audio Processing

Authors:
Elena Barrio Maceira
Miika Kimpanpää

This script loads the trained SVM classifier,
extracts acoustic features from WAV recordings
and predicts the vehicle class.
"""

from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(audio_file):

    # Load audio using its original sampling rate
    y, sr = librosa.load(audio_file, sr=None)

    # Normalize audio
    y = librosa.util.normalize(y)

    # Root Mean Square
    rms = float(
        np.mean(librosa.feature.rms(y=y))
    )

    # Zero Crossing Rate
    zcr = float(
        np.mean(librosa.feature.zero_crossing_rate(y))
    )

    # Spectral Centroid
    spectral_centroid = float(
        np.mean(
            librosa.feature.spectral_centroid(
                y=y,
                sr=sr
            )
        )
    )

    # Calculate 13 MFCCs
    mfccs = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    # Calculate mean value of each MFCC coefficient
    mfcc_means = np.mean(mfccs, axis=1)

    # Create feature vector
    features = {
        "rms": rms,
        "zcr": zcr,
        "spectral_centroid": spectral_centroid
    }

    for i in range(13):
        features[f"mfcc_{i+1}"] = float(mfcc_means[i])

    return pd.DataFrame([features])


# --------------------------------------------------
# 2. AUDIO CLASSIFICATION
# --------------------------------------------------

def classify_audio(model, audio_file):

    # Extract the 16 acoustic features
    features = extract_features(audio_file)

    # Match the feature order used during training
    features = features.loc[:, model.feature_names_in_]

    # Predict the vehicle class
    prediction = model.predict(features)[0]

    return prediction


# --------------------------------------------------
# 3. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("===================================")
    print("CAR VS. TRAM AUDIO CLASSIFICATION")
    print("===================================")

    # Locate files relative to this script
    base_path = Path(__file__).resolve().parent

    # Load the trained classification pipeline
    model_path = base_path / "svm_model.joblib"
    model = joblib.load(model_path)

    print("\nTrained SVM model loaded successfully.")

    # Test recordings and their expected classes
    test_files = {
        "test_car.wav": "car",
        "test_tram.wav": "tram"
    }

    correct_predictions = 0

    # Classify each test recording
    for filename, expected_label in test_files.items():

        audio_path = base_path / filename

        prediction = classify_audio(model, audio_path)

        print("\n-----------------------------------")
        print(f"Audio file: {filename}")
        print(f"Expected class: {expected_label}")
        print(f"Predicted class: {prediction}")

        if prediction == expected_label:
            print("Result: Correct classification")
            correct_predictions += 1
        else:
            print("Result: Incorrect classification")

    # Display demonstration results
    print("\n===================================")
    print("DEMONSTRATION RESULTS")
    print("===================================")

    print(
        f"Correct predictions: "
        f"{correct_predictions}/{len(test_files)}"
    )

    print("\nClassification completed!")


if __name__ == "__main__":
    main()