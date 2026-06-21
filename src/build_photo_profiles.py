import pandas as pd
import pickle

print("Loading photo dataset...")

df = pd.read_csv(
    "photo_pose_dataset.csv"
)

# Ambil hanya landmark
feature_cols = []

for i in range(33):

    feature_cols.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

profiles = {}

for _, row in df.iterrows():

    photo_name = row["label"]

    features = row[
        feature_cols
    ].values.astype(float)

    profiles[
        photo_name
    ] = features

with open(
    "models/photo_pose_profiles.pkl",
    "wb"
) as f:

    pickle.dump(
        profiles,
        f
    )

print(
    f"Saved {len(profiles)} photo profiles"
)