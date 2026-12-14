import numpy as np
import pandas as pd
from pathlib import Path

# Make the generated data reproducible
rng = np.random.default_rng(42)

data = []

# Create 10 recording users for each class
for label in ["car", "tram"]:

    for user_id in range(10):

        recording_user = f"{label}_user_{user_id}"

        # Create 3 recordings per user
        for recording_id in range(3):

            row = {
                "filename": f"{label}_{user_id}_{recording_id}.wav",
                "recording_user": recording_user,
                "label": label,
                "rms": rng.uniform(0.05, 0.3),
                "zcr": rng.uniform(0.01, 0.15),
                "spectral_centroid": rng.uniform(500, 3500)
            }

            # Add 13 simulated MFCC coefficients
            for i in range(1, 14):
                row[f"mfcc_{i}"] = rng.normal(0, 50)

            data.append(row)

# Convert to DataFrame
df = pd.DataFrame(data)

# Create output folder
output_path = Path("data/processed/test_features.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save CSV
df.to_csv(output_path, index=False)

print(f"Test dataset saved to: {output_path}")
print(f"Total recordings: {len(df)}")
print(f"Total users: {df['recording_user'].nunique()}")
print("\nClass distribution:")
print(df["label"].value_counts())