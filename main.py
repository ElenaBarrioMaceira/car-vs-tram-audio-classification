"""
Main script for car vs. tram audio classification.

This script:
1. Loads the extracted audio features.
2. Splits the dataset using stratification.
3. Compares different SVM configurations.
4. Trains the final SVM model.
5. Evaluates the model on the test dataset.
6. Saves the trained model.
7. Selects two test recordings for submission.
8. Saves the confusion matrix.
"""

from pathlib import Path

import joblib
import pandas as pd
import shutil

from src.train import (
    load_features,
    split_data,
    select_best_svm,
    train_final_model
)

from src.evaluate import (
    evaluate_model,
    plot_confusion_matrix
)


def main():

    print("===================================")
    print("CAR VS. TRAM AUDIO CLASSIFICATION")
    print("===================================")

    # --------------------------------------------------
    # 1. LOAD FEATURES
    # --------------------------------------------------

    csv_path = Path("data/processed/features.csv")

    print("\n1. Loading audio features...")

    X, y, groups = load_features(csv_path)

    # --------------------------------------------------
    # 2. SPLIT DATASET
    # --------------------------------------------------

    print("\n2. Splitting dataset with stratification...")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X,
        y,
        groups
    )

    # --------------------------------------------------
    # 3. SELECT BEST SVM
    # --------------------------------------------------

    print("\n3. Comparing SVM configurations...")

    best_model = select_best_svm(
        X_train,
        y_train,
        X_val,
        y_val
    )

    # --------------------------------------------------
    # 4. TRAIN FINAL MODEL
    # --------------------------------------------------

    print("\n4. Training final SVM model...")

    final_model = train_final_model(
        best_model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    # --------------------------------------------------
    # 5. EVALUATE FINAL MODEL
    # --------------------------------------------------

    print("\n5. Evaluating final model on test data...")

    results = evaluate_model(
        final_model,
        X_test,
        y_test
    )

    # --------------------------------------------------
    # 6. SAVE TRAINED MODEL
    # --------------------------------------------------

    print("\n6. Saving trained classification pipeline...")

    submission_dir = Path("submission")
    submission_dir.mkdir(parents=True, exist_ok=True)

    model_path = submission_dir / "svm_model.joblib"

    joblib.dump(final_model, model_path)

    print(f"Trained model saved to: {model_path}")

    # --------------------------------------------------
    # 7. SELECT TEST RECORDINGS FOR SUBMISSION
    # --------------------------------------------------

    print("\n7. Selecting test recordings for submission...")

    metadata = pd.read_csv(csv_path)

    for label in ["car", "tram"]:

        # Select one recording from the original test set
        test_index = y_test[y_test == label].index[0]

        filename = metadata.loc[test_index, "filename"]

        # Locate the original audio recording
        source_path = Path("data/raw") / label / filename

        # Destination in the submission folder
        destination_path = submission_dir / f"test_{label}.wav"

        # Copy the recording without modifying it
        shutil.copy2(source_path, destination_path)

        print(f"Selected {label} recording: {filename}")
        print(f"Saved to: {destination_path}")

    # --------------------------------------------------
    # 8. SAVE CONFUSION MATRIX
    # --------------------------------------------------

    print("\n8. Generating confusion matrix...")

    plot_confusion_matrix(
        final_model,
        X_test,
        y_test,
        save_path="results/figures/confusion_matrix.png"
    )

    # --------------------------------------------------
    # 9. FINAL SUMMARY
    # --------------------------------------------------

    print("\n===================================")
    print("FINAL RESULTS")
    print("===================================")

    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")

    print("\nConfusion matrix saved to:")
    print("results/figures/confusion_matrix.png")

    print("\nSubmission files saved to:")
    print(submission_dir)

    print("\nClassification completed!")


if __name__ == "__main__":
    main()