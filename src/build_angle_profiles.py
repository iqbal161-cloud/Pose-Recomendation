import pandas as pd
import numpy as np
import joblib


def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        np.arctan2(c[1]-b[1], c[0]-b[0])
        -
        np.arctan2(a[1]-b[1], a[0]-b[0])
    )

    angle = np.abs(
        radians * 180.0 / np.pi
    )

    if angle > 180:
        angle = 360 - angle

    return angle


df = pd.read_csv(
    "dataset/landmarks.csv"
)

angle_profiles = {}

for pose_name in df["label"].unique():

    pose_df = df[
        df["label"] == pose_name
    ]

    pose_angles = []

    for _, row in pose_df.iterrows():

        lm = {}

        for i in range(33):

            lm[i] = (
                row[f"x{i}"],
                row[f"y{i}"]
            )

        left_elbow = calculate_angle(
            lm[11], lm[13], lm[15]
        )

        right_elbow = calculate_angle(
            lm[12], lm[14], lm[16]
        )

        left_knee = calculate_angle(
            lm[23], lm[25], lm[27]
        )

        right_knee = calculate_angle(
            lm[24], lm[26], lm[28]
        )

        pose_angles.append([
            left_elbow,
            right_elbow,
            left_knee,
            right_knee
        ])

    pose_angles = np.array(
        pose_angles
    )

    angle_profiles[pose_name] = {
        "left_elbow":
            pose_angles[:,0].mean(),

        "right_elbow":
            pose_angles[:,1].mean(),

        "left_knee":
            pose_angles[:,2].mean(),

        "right_knee":
            pose_angles[:,3].mean()
    }

joblib.dump(
    angle_profiles,
    "models/pose_angle_profiles.pkl"
)

print(
    "Saved:",
    len(angle_profiles),
    "poses"
)