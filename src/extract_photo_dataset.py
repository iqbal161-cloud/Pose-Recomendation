import cv2
import mediapipe as mp
import pandas as pd
import os

mp_pose = mp.solutions.pose

data = []

dataset_folder = "photo_dataset"

with mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    min_detection_confidence=0.5
) as pose:

    for category in ["standing", "sitting"]:

        folder = os.path.join(
            dataset_folder,
            category
        )

        for image_name in os.listdir(folder):

            image_path = os.path.join(
                folder,
                image_name
            )

            image = cv2.imread(image_path)

            if image is None:
                continue

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            results = pose.process(rgb)

            if not results.pose_landmarks:
                print(
                    f"Pose not found: {image_name}"
                )
                continue

            row = []

            for lm in results.pose_landmarks.landmark:

                row.extend([
                    lm.x,
                    lm.y,
                    lm.z
                ])

            row.append(
                os.path.splitext(image_name)[0]
            )

            row.append(category)

            row.append(image_path)

            data.append(row)

            print(
                f"Processed: {image_name}"
            )

columns = []

for i in range(33):

    columns.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

columns.extend([
    "label",
    "category",
    "image_path"
])

df = pd.DataFrame(
    data,
    columns=columns
)

df.to_csv(
    "photo_pose_dataset.csv",
    index=False
)

print(
    f"Saved {len(df)} photos"
)