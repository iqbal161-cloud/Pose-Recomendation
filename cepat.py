import pickle

with open(
    "models/photo_pose_profiles.pkl",
    "rb"
) as f:

    profiles = pickle.load(f)

print(
    len(profiles)
)

print(
    list(profiles.keys())[:5]
)