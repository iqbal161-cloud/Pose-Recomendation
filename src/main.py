import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import pickle
import os
import time
from datetime import datetime

mp_pose = mp.solutions.pose

class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(99, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 82)
        )

    def forward(self, x):
        return self.network(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MLP().to(device)
model.load_state_dict(
    torch.load("models/pose_classifier_v1.pth", map_location=device)
)
model.eval()

scaler = joblib.load("models/scaler.pkl")
print("Scaler OK")

label_encoder = joblib.load("models/label_encoder.pkl")
print("Label Encoder OK")

pose_profiles = joblib.load("models/pose_profiles.pkl")
print("Pose Profiles OK")

photo_df = pd.read_csv(
    "photo_pose_dataset.csv"
)

with open(
    "models/photo_pose_profiles.pkl",
    "rb"
) as f:

    photo_profiles = pickle.load(f)

print("Photo Profiles OK")

pose_angle_profiles = joblib.load(
    "models/pose_angle_profiles.pkl"
)

print("Pose Angle Profiles OK")


# ── Map each photo's landmarks to its real pose name ─────────────────────
# photo_df["label"] holds photo FILE names (e.g. "foto20"), not real pose
# names — but pose_angle_profiles (used to look up target angles) and
# pose_profiles are keyed by the real pose name (e.g.
# "Bound_Angle_Pose_or_Baddha_Konasana_"). There's no shared column
# between the two, so we bridge them once at startup: for every photo,
# find which pose in pose_profiles its landmarks are most similar to
# (cosine similarity over the full 99-value x/y/z vector), and cache
# that as the photo's real pose name. This runs once, not per-frame.
_landmark_cols = [
    c for c in photo_df.columns
    if len(c) > 1 and c[0] in ("x", "y", "z") and c[1:].isdigit()
]

photo_label_to_pose_name = {}

if _landmark_cols and not pose_profiles.empty:
    _pose_matrix = pose_profiles.values
    _pose_index = list(pose_profiles.index)

    for _, _row in photo_df.iterrows():
        _vec = _row[_landmark_cols].values.astype(float).reshape(1, -1)
        _sims = cosine_similarity(_vec, _pose_matrix)[0]
        _best_idx = int(np.argmax(_sims))
        _matched_pose = _pose_index[_best_idx]

        # Only keep the mapping if that pose actually has angle data,
        # otherwise calculate_progress() would KeyError on it later.
        if _matched_pose in pose_angle_profiles:
            photo_label_to_pose_name[_row["label"]] = _matched_pose

print(f"Photo-to-pose mapping OK ({len(photo_label_to_pose_name)}/{len(photo_df)} photos mapped)")


def clean_pose_name(name):
    name = name.replace("_", " ")
    name = name.replace(" pose", "")
    return name.strip()[:40]


def get_best_photo_pose(
    current_features,
    category
):

    best_label = None
    best_score = -1

    filtered_df = photo_df[
        photo_df["category"] == category
    ]

    for _, row in filtered_df.iterrows():

        label = row["label"]

        profile = photo_profiles[
            label
        ]

        score = cosine_similarity(
            current_features.reshape(1,-1),
            profile.reshape(1,-1)
        )[0][0]

        if score > best_score:

            best_score = score
            best_label = label

    return best_label, best_score


# ── New target-selection model ──────────────────────────────────────────
# Old behavior: every 10 frames, re-guess the target pose based on
# whichever pose the user's CURRENT position looks most similar to.
# This caused the target to jump around as the user moved, so progress
# could drop even when the user wasn't doing anything wrong — the
# finish line itself had moved.
#
# New behavior: pick ONE target pose up front for the detected category,
# lock it in, and only change it when the target is achieved (advance to
# a new pose) or when the category itself changes (sitting <-> standing).
#
# IMPORTANT: the "target" we lock is always a REAL pose name (a key in
# pose_angle_profiles, e.g. "Bound_Angle_Pose_or_Baddha_Konasana_") — not
# a photo filename like "foto20". photo_df["label"] holds photo
# filenames, so we go through photo_label_to_pose_name (built at
# startup) to translate between the two wherever needed.
import random

def list_poses_for_category(category):
    """
    All real pose names available for a given category (sitting/standing),
    derived from the photos in that category via photo_label_to_pose_name.
    Returns real pose names (valid keys into pose_angle_profiles), not
    photo filenames.
    """
    rows = photo_df[photo_df["category"] == category]
    real_names = [
        photo_label_to_pose_name[label]
        for label in rows["label"]
        if label in photo_label_to_pose_name
    ]
    # de-duplicate while preserving order
    seen = set()
    unique_names = []
    for name in real_names:
        if name not in seen:
            seen.add(name)
            unique_names.append(name)
    return unique_names


def pick_new_target_pose(category, exclude=None):
    """
    Randomly pick a target pose (real pose name) for the given category,
    optionally avoiding `exclude` (the pose just achieved) so two
    captures in a row aren't the exact same pose. Falls back to allowing
    repeats if that's the only option available.
    """
    candidates = list_poses_for_category(category)

    if not candidates:
        return None

    if exclude is not None and len(candidates) > 1:
        filtered = [p for p in candidates if p != exclude]
        if filtered:
            candidates = filtered

    return random.choice(candidates)


def get_target_photo_info(target_pose):
    """
    Look up a reference photo for a locked target_pose (a real pose
    name). Since photo_df is indexed by photo filename rather than real
    pose name, we search via photo_label_to_pose_name for any photo that
    maps to this pose.
    Returns (photo_label, image_path) or (None, None) if not found.
    """
    matching_labels = [
        label for label, pose_name in photo_label_to_pose_name.items()
        if pose_name == target_pose
    ]

    if not matching_labels:
        return None, None

    photo_label = matching_labels[0]
    rows = photo_df[photo_df["label"] == photo_label]

    if rows.empty:
        return None, None

    return photo_label, rows.iloc[0]["image_path"]


def get_pose_recommendations(current_features, current_pose_raw_name, top_k=3, category=None):
    """
    Returns the top-k most similar poses to the current one.
    When `category` is given (e.g. "sitting" or "standing"), only poses
    in that same category are considered — so a sitting user always gets
    sitting-category targets, and vice versa.

    NOTE: kept for backward compatibility / potential future use, but the
    main loop no longer calls this to pick the active target — see
    pick_new_target_pose() instead, which locks the target rather than
    re-guessing it every few frames.
    """
    similarities = []

    for pose_name in pose_profiles.index:

        if pose_name == current_pose_raw_name:
            continue

        # Filter by category when requested
        if category is not None:
            # photo_df has a 'label' and 'category' column; use it as the
            # category lookup for pose_profiles entries.
            rows = photo_df[photo_df["label"] == pose_name]
            if not rows.empty:
                pose_cat = rows.iloc[0]["category"]
                if pose_cat != category:
                    continue

        profile_vector = pose_profiles.loc[pose_name].values

        sim = cosine_similarity(
            current_features.reshape(1, -1),
            np.array(profile_vector).reshape(1, -1)
        )[0][0]

        similarities.append((pose_name, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)

    # Fallback: if category filtering returns nothing, try without filter
    if not similarities:
        return get_pose_recommendations(
            current_features, current_pose_raw_name, top_k=top_k, category=None
        )

    return similarities[:top_k]

def calculate_progress(
    current_angles,
    target_angles,
    output_floor=0.0
):
    """
    Progress is based on per-joint accuracy, not a raw average.
    Each joint contributes equally.

    Tolerance is intentionally generous now, with a high score floor:
    - Differences up to 60° only bring the RAW score down to 65, sliding
      gently rather than punishing every small movement.
    - Only once the difference goes past 60° (genuinely a different
      pose, not just a slightly different arm/leg position) does the
      RAW score start dropping toward 0.

    output_floor: rescales the final 0-100 result into the
    [output_floor, 100] range. Used so that once the visibility gate has
    passed, progress never reads as "red" again — it starts at a yellow
    baseline (output_floor) and climbs toward 100 as the user gets
    closer to the target pose, instead of starting at 0.
    """
    RAW_FLOOR = 65.0       # raw score at a 60° difference — still "yellow"
    SOFT_LIMIT = 60.0      # degrees within which we stay gentle
    DECAY = 40.0           # decay constant beyond SOFT_LIMIT

    total_score = 0.0
    num_joints  = len(current_angles)

    for joint in current_angles:
        diff = abs(current_angles[joint] - target_angles[joint])

        if diff <= SOFT_LIMIT:
            # Linear glide from 100 down to RAW_FLOOR across 0-60°
            joint_score = 100 - ((100 - RAW_FLOOR) * (diff / SOFT_LIMIT))
        else:
            # Past 60° difference, decay toward 0 — this is where a
            # genuinely different pose starts reading as red (pre-rescale).
            excess = diff - SOFT_LIMIT
            joint_score = RAW_FLOOR * np.exp(-excess / DECAY)

        total_score += joint_score

    raw_progress = total_score / num_joints
    raw_progress = max(0.0, min(100.0, raw_progress))

    # Rescale 0-100 -> [output_floor, 100]
    rescaled = output_floor + (raw_progress / 100.0) * (100.0 - output_floor)
    return max(0.0, min(100.0, rescaled))


# ── Visibility gate (one-time, before the first target appears) ──────────
# The user wants a clear two-stage flow:
#   1) Wait until the body AND both hands/fingers are clearly detected
#      in frame at all — this is a one-time GATE, not an ongoing score.
#      Until this gate passes, no target pose is shown yet.
#   2) Once the gate passes (just once), the first target pose locks in
#      immediately, and FROM THAT POINT ON progress reflects ONLY how
#      closely the user matches the target pose (the original
#      calculate_progress logic) — visibility is no longer part of the
#      score, even if a hand later drifts out of frame.
VISIBILITY_GATE_THRESHOLD = 80.0   # out of 100 — see calculate_visibility_score

TORSO_LANDMARKS = [
    "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_HIP", "RIGHT_HIP",
    "LEFT_ELBOW", "RIGHT_ELBOW",
    "LEFT_WRIST", "RIGHT_WRIST",
]


def calculate_visibility_score(pose_landmarks, left_hand_landmarks, right_hand_landmarks):
    """
    Returns a 0-100 score reflecting how clearly the body and hands are
    visible in the current frame. Used ONLY as a one-time gate before the
    first target pose is shown — see VISIBILITY_GATE_THRESHOLD and
    is_fully_visible().

    Made of two parts:
    - Torso/arm visibility (60 of the 100 points): average MediaPipe
      Pose `visibility` score across shoulders, hips, elbows, wrists.
    - Hand presence (40 of the 100 points): whether MediaPipe Hands
      actually detected each hand at all (the holistic model only
      returns hand landmarks when its own internal confidence threshold
      is met, so "landmarks is not None" already means "detected with
      high enough confidence"). Each visible hand contributes half.
    """
    torso_scores = []
    for name in TORSO_LANDMARKS:
        landmark = pose_landmarks.landmark[getattr(mp_pose.PoseLandmark, name)]
        torso_scores.append(landmark.visibility)

    torso_visibility = (sum(torso_scores) / len(torso_scores)) if torso_scores else 0.0
    torso_component = torso_visibility * 60.0   # up to 60 points

    hand_component = 0.0
    if left_hand_landmarks is not None:
        hand_component += 20.0
    if right_hand_landmarks is not None:
        hand_component += 20.0

    return max(0.0, min(100.0, torso_component + hand_component))


def is_fully_visible(pose_landmarks, left_hand_landmarks, right_hand_landmarks):
    """True once body + both hands are clearly detected — the one-time gate."""
    score = calculate_visibility_score(
        pose_landmarks, left_hand_landmarks, right_hand_landmarks
    )
    return score >= VISIBILITY_GATE_THRESHOLD

def generate_feedback(
    current_angles,
    target_angles
):

    feedback = []

    for joint in current_angles:

        diff = (
            target_angles[joint]
            -
            current_angles[joint]
        )

        if abs(diff) < 40:

            feedback.append(
                f"{joint} OK"
            )

        elif diff > 0:

            feedback.append(
                f"Increase {joint}"
            )

        else:

            feedback.append(
                f"Decrease {joint}"
            )

    return feedback
mp_holistic = mp.solutions.holistic

# ── Auto-capture configuration ──────────────────────────────────────────
CAPTURES_DIR = "captures"
os.makedirs(CAPTURES_DIR, exist_ok=True)

HOLD_SECONDS = 2.5      # how long pose_achieved must stay true before saving
# NOTE: no cooldown constant needed anymore — once a pose is captured we
# immediately lock a NEW target pose (see pick_new_target_pose), so the
# old "wait 5s before allowing another capture of the same pose" guard
# is no longer relevant.


def safe_filename(name):
    """Make a pose name filesystem-safe for use in a filename."""
    keep = (" ", "-", "_")
    cleaned = "".join(c if c.isalnum() or c in keep else "_" for c in name)
    return cleaned.strip().replace(" ", "_")


def save_capture(frame, pose_name):
    """
    Save a clean (no-overlay) copy of the current frame to captures/,
    named after the achieved pose and a timestamp.
    Returns the path that was written.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_filename(pose_name)}_{timestamp}.jpg"
    path = os.path.join(CAPTURES_DIR, filename)
    cv2.imwrite(path, frame)
    return path


print("Opening camera...")
cap = cv2.VideoCapture(0)
print("Camera OK")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

window_name = "Pose Recommendation"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

window_width = 1100
window_height = 750
cv2.resizeWindow(window_name, window_width, window_height)

# Always open in the top-left corner of the screen, so the window shows
# up in the same place every time without needing to be dragged manually.
x_pos = 0
y_pos = 0
cv2.moveWindow(window_name, x_pos, y_pos)


def get_point(landmarks, idx, w, h):
    lm = landmarks.landmark[idx]
    return int(lm.x * w), int(lm.y * h)

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(
        c[1] - b[1],
        c[0] - b[0]
    ) - np.arctan2(
        a[1] - b[1],
        a[0] - b[0]
    )

    angle = np.abs(
        radians * 180.0 / np.pi
    )

    if angle > 180:
        angle = 360 - angle

    return angle

def extract_angles(pose):

    lm = pose.landmark

    angles = {}

    angles["left_elbow"] = calculate_angle(
        [lm[11].x, lm[11].y],
        [lm[13].x, lm[13].y],
        [lm[15].x, lm[15].y]
    )

    angles["right_elbow"] = calculate_angle(
        [lm[12].x, lm[12].y],
        [lm[14].x, lm[14].y],
        [lm[16].x, lm[16].y]
    )

    angles["left_knee"] = calculate_angle(
        [lm[23].x, lm[23].y],
        [lm[25].x, lm[25].y],
        [lm[27].x, lm[27].y]
    )

    angles["right_knee"] = calculate_angle(
        [lm[24].x, lm[24].y],
        [lm[26].x, lm[26].y],
        [lm[28].x, lm[28].y]
    )

    return angles

def detect_category(
    current_angles,
    pose
):
    lm = pose.landmark

    left_hip       = lm[mp_pose.PoseLandmark.LEFT_HIP]
    right_hip      = lm[mp_pose.PoseLandmark.RIGHT_HIP]
    left_knee      = lm[mp_pose.PoseLandmark.LEFT_KNEE]
    right_knee     = lm[mp_pose.PoseLandmark.RIGHT_KNEE]
    left_ankle     = lm[mp_pose.PoseLandmark.LEFT_ANKLE]
    right_ankle    = lm[mp_pose.PoseLandmark.RIGHT_ANKLE]
    left_shoulder  = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]

    hip_y      = (left_hip.y      + right_hip.y)      / 2
    knee_y     = (left_knee.y     + right_knee.y)     / 2
    ankle_y    = (left_ankle.y    + right_ankle.y)    / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2

    knee_visibility  = (left_knee.visibility  + right_knee.visibility)  / 2
    ankle_visibility = (left_ankle.visibility + right_ankle.visibility) / 2

    knee_avg = (
        current_angles["left_knee"] +
        current_angles["right_knee"]
    ) / 2

    # ── Upper-body-only fallback ──────────────────────────────────────────
    # If knees AND ankles are both not visible (camera only shows torso),
    # use the hip Y position relative to the frame bottom as a proxy.
    # When sitting, the hips appear HIGH in the frame (large y value in
    # normalized coords); when standing they appear lower because the full
    # body is in frame.
    if knee_visibility < 0.4 and ankle_visibility < 0.4:
        # hip_y > 0.65 means hips are in the lower 35% of the frame,
        # which usually means the person is cropped at the waist while
        # sitting close to the camera.
        if hip_y > 0.55:
            return "sitting"
        # Also check shoulder position: if shoulder_y > 0.35 the person
        # is filling the upper frame — consistent with sitting up close.
        if shoulder_y > 0.30 and hip_y > 0.45:
            return "sitting"
        return "standing"

    # ── Full-body heuristic (knees visible) ───────────────────────────────
    body_height    = max(ankle_y - shoulder_y, 1e-6)
    hip_knee_ratio = (knee_y - hip_y) / body_height

    hip_angle = calculate_angle(
        [left_shoulder.x,  left_shoulder.y],
        [left_hip.x,       left_hip.y],
        [left_knee.x,      left_knee.y]
    )
    hip_angle_r = calculate_angle(
        [right_shoulder.x, right_shoulder.y],
        [right_hip.x,      right_hip.y],
        [right_knee.x,     right_knee.y]
    )
    avg_hip_angle = (hip_angle + hip_angle_r) / 2

    sitting_score = 0

    if knee_avg < 130:
        sitting_score += 2          # knees clearly bent

    if hip_knee_ratio < 0.30:
        sitting_score += 2          # knees close to hips vertically

    if avg_hip_angle < 120:
        sitting_score += 2          # torso roughly perpendicular to thigh

    if knee_visibility < 0.5:
        sitting_score += 1          # knees barely visible

    if sitting_score >= 3:
        return "sitting"

    return "standing"

body_connections = [
    # shoulder
    (11, 12),
    # left arm
    (11, 13),
    (13, 15),
    # right arm
    (12, 14),
    (14, 16),
    # torso
    (11, 23),
    (12, 24),
    (23, 24),
    # left leg
    (23, 25),
    (25, 27),
    # right leg
    (24, 26),
    (26, 28)
]

body_points = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

color = (255, 255, 255)


def get_target_landmarks_xy(target_pose_name):
    """
    Pull the 99-value feature vector (x,y,z x 33 landmarks) for a given
    pose name out of pose_profiles, and return only the x,y pairs for the
    landmarks we actually draw (body_points), as a dict {landmark_idx: (x,y)}.
    """
    vector = pose_profiles.loc[target_pose_name].values
    landmarks_xy = {}

    for idx in body_points:
        x = vector[idx * 3]
        y = vector[idx * 3 + 1]
        landmarks_xy[idx] = (x, y)

    return landmarks_xy


def draw_ghost_skeleton(frame, target_pose_name, box_x, box_y, box_w, box_h):
    """
    Draws a small reference skeleton for the target pose inside a boxed
    area of the frame, normalized to fit that box regardless of the
    original landmark scale/position.
    """
    landmarks_xy = get_target_landmarks_xy(target_pose_name)

    xs = [pt[0] for pt in landmarks_xy.values()]
    ys = [pt[1] for pt in landmarks_xy.values()]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    padding = 20
    label_space = 22
    draw_w = box_w - padding * 2
    draw_h = box_h - padding * 2 - label_space

    # Keep aspect ratio uniform so the pose doesn't look stretched
    scale = min(draw_w / span_x, draw_h / span_y)

    def to_screen(idx):
        x, y = landmarks_xy[idx]
        sx = box_x + padding + (x - min_x) * scale
        sy = box_y + padding + label_space + (y - min_y) * scale
        return int(sx), int(sy)

    # Background panel for the reference box
    cv2.rectangle(
        frame,
        (box_x, box_y),
        (box_x + box_w, box_y + box_h),
        (40, 40, 40),
        -1
    )
    cv2.rectangle(
        frame,
        (box_x, box_y),
        (box_x + box_w, box_y + box_h),
        (0, 200, 0),
        2
    )

    ghost_color = (0, 220, 0)

    for start, end in body_connections:
        p1 = to_screen(start)
        p2 = to_screen(end)
        cv2.line(frame, p1, p2, ghost_color, 2)

    for idx in body_points:
        p = to_screen(idx)
        cv2.circle(frame, p, 4, ghost_color, -1)

    cv2.putText(
        frame,
        "Target Pose",
        (box_x + 8, box_y + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 220, 0),
        1
    )


with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=0,
    smooth_landmarks=True
) as holistic:
    
    frame_count = 0
    target_img = None

    # ── Visibility gate (one-time) ───────────────────────────────────────
    # Stays False until the body + both hands are clearly detected at
    # least once. While False, no target pose is picked/shown yet. Once
    # True, it stays True for the rest of the session — we don't re-check
    # visibility again even if a hand later leaves frame.
    gate_passed = False

    # ── Locked-target state ──────────────────────────────────────────
    # locked_target_pose: the currently active target. Once set, it does
    # NOT change on its own each frame — only when achieved (-> advance
    # to a new pose) or when the detected category changes.
    locked_target_pose = None
    locked_target_category = None  # category the locked target belongs to

    # ── Category debounce ──────────────────────────────────────────────
    # detect_category() can flicker frame-to-frame from pose-classifier
    # noise (e.g. a brief shift while sitting gets misread as "standing"
    # for one frame). Without debouncing, that single noisy frame would
    # immediately swap the locked target to the wrong category. Instead,
    # we require the SAME new category to show up for several frames in
    # a row before we treat it as a real change.
    CATEGORY_DEBOUNCE_FRAMES = 8
    pending_category = None
    pending_category_count = 0

    # Auto-capture state
    hold_start_time = None      # when pose_achieved first became True (this streak)
    last_capture_time = 0.0     # time.time() of the most recent successful capture
    last_captured_pose = None   # which target_pose we last captured, to allow a
                                 # new capture if the user later achieves a DIFFERENT pose

    while cap.isOpened():

        target_pose = None
        progress = 0
        feedback = []
        pose_achieved = False

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Clean copy with no overlays — used by auto-capture so the saved
        # photo isn't cluttered with text/skeleton/progress bar.
        clean_frame = frame.copy()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        rgb.flags.writeable = True

        pose_name = None
        confidence = 0.0
        top3_prob = None
        top3_idx = None

        if results.pose_landmarks:

            pose = results.pose_landmarks

            print(
                "LEFT_KNEE_VIS:",
                pose.landmark[
                    mp_pose.PoseLandmark.LEFT_KNEE
                ].visibility
            )

            print(
                "RIGHT_KNEE_VIS:",
                pose.landmark[
                    mp_pose.PoseLandmark.RIGHT_KNEE
                ].visibility
            )

            current_angles = extract_angles(
                pose
            )
            
            current_category = detect_category(
                current_angles,
                pose
            )

            print(
                "LK:",
                current_angles["left_knee"],
                "RK:",
                current_angles["right_knee"],
                "CAT:",
                current_category
            )

            # Draw skeleton
            for start, end in body_connections:
                p1 = get_point(pose, start, w, h)
                p2 = get_point(pose, end, w, h)
                cv2.line(frame, p1, p2, color, 4)

            for idx in body_points:
                p = get_point(pose, idx, w, h)
                cv2.circle(frame, p, 7, color, -1)

            # Extract features
            features = []
            for lm in pose.landmark:
                features.extend([lm.x, lm.y, lm.z])

            features = np.array(features).reshape(1, -1)
            features = scaler.transform(features)

            with torch.no_grad():
                x_t = torch.tensor(features, dtype=torch.float32).to(device)
                output = model(x_t)
                probs = torch.softmax(output, dim=1)

                top3_prob, top3_idx = torch.topk(probs, k=3)
                top3_prob = top3_prob.cpu().numpy()[0]
                top3_idx = top3_idx.cpu().numpy()[0]

                confidence = torch.max(probs).item()
                pred_idx = torch.argmax(probs, dim=1).item()

            raw_pose_name = label_encoder.inverse_transform([pred_idx])[0]
            pose_name = clean_pose_name(raw_pose_name)

            # Skip this frame if the model isn't confident enough.
            # Avoids wrong predictions when the user is mid-movement or
            # the pose is ambiguous.
            MIN_CONFIDENCE = 0.40
            if confidence < MIN_CONFIDENCE:
                cv2.putText(
                    frame,
                    "Detecting pose...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (180, 180, 180),
                    1
                )
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            frame_count += 1

            # ── Visibility gate (one-time) ────────────────────────────────
            # Until the body + both hands have been clearly detected at
            # least once, don't pick/show any target pose yet. No status
            # text is shown while waiting — the camera feed just plays
            # normally until the gate passes.
            if not gate_passed:
                gate_passed = is_fully_visible(
                    pose,
                    results.left_hand_landmarks,
                    results.right_hand_landmarks
                )

                if not gate_passed:
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
                # else: gate just passed this frame — fall through and
                # immediately pick the first target pose below.

            # ── Debounce the detected category ───────────────────────────
            # Only treat current_category as "confirmed" once it has shown
            # up for CATEGORY_DEBOUNCE_FRAMES frames in a row. This stops
            # a single noisy frame (e.g. sitting briefly misread as
            # standing) from swapping the locked target's category.
            if current_category == pending_category:
                pending_category_count += 1
            else:
                pending_category = current_category
                pending_category_count = 1

            category_confirmed = pending_category_count >= CATEGORY_DEBOUNCE_FRAMES

            # ── Lock / advance / switch the target pose ─────────────────
            # 1) No target locked yet -> pick one for the current category
            #    as soon as we know it (this is the "show recommendation
            #    immediately on detection" behavior).
            # 2) Category changed (e.g. sitting -> standing) AND that
            #    change has been confirmed (not just one noisy frame)
            #    before the target was achieved -> drop it and pick a
            #    fresh one for the new category.
            # 3) Otherwise -> keep the SAME target locked. It only changes
            #    when achieved (handled further down, after capture).
            target_changed = False

            if locked_target_pose is None:
                locked_target_pose = pick_new_target_pose(current_category)
                locked_target_category = current_category
                target_changed = True

            elif category_confirmed and current_category != locked_target_category:
                locked_target_pose = pick_new_target_pose(current_category)
                locked_target_category = current_category
                # A fresh target means any in-progress hold/cooldown from
                # the old target no longer applies.
                hold_start_time = None
                target_changed = True

            # Only hit the filesystem when the target actually changes —
            # no need to re-read/resize the same reference photo every
            # single frame.
            if target_changed and locked_target_pose is not None:
                _, target_image_path = get_target_photo_info(locked_target_pose)

                if target_image_path:
                    loaded_img = cv2.imread(target_image_path)
                    if loaded_img is not None:
                        target_img = cv2.resize(loaded_img, (140, 180))
                    else:
                        target_img = None
                else:
                    target_img = None

            progress = 0
            feedback = []
            target_pose = locked_target_pose
            pose_achieved = False

            if target_pose is not None:

                target_angles = pose_angle_profiles[
                    target_pose
                ]

                # Progress now reflects ONLY how closely the user matches
                # the target pose. The visibility check already happened
                # once (the gate, above) before any target was even shown
                # — it's not part of this ongoing score.
                #
                # output_floor=50 means progress never reads as "red"
                # from this point on: it starts at a yellow baseline (50)
                # the moment a target is shown, and climbs toward 100 as
                # the user's pose gets closer to the target.
                progress = calculate_progress(
                    current_angles,
                    target_angles,
                    output_floor=50.0
                )

                pose_achieved = (
                    progress >= 63
                )

                feedback = generate_feedback(
                    current_angles,
                    target_angles
                )

        # Draw hand landmarks
        if results.left_hand_landmarks:
            hand = results.left_hand_landmarks
            for start, end in mp_holistic.HAND_CONNECTIONS:
                p1 = get_point(hand, start, w, h)
                p2 = get_point(hand, end, w, h)
                cv2.line(frame, p1, p2, color, 2)

            for lm in hand.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, color, -1)

        if results.right_hand_landmarks:
            hand = results.right_hand_landmarks
            for start, end in mp_holistic.HAND_CONNECTIONS:
                p1 = get_point(hand, start, w, h)
                p2 = get_point(hand, end, w, h)
                cv2.line(frame, p1, p2, color, 2)

            for lm in hand.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, color, -1)

        # Draw text overlays only if we have a prediction
        if target_pose is not None:

            y_cursor = 40
            line_gap = 28

            cv2.putText(
                frame,
                f"Current: {pose_name[:28]}",
                (20, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,255,255),
                1
            )
            y_cursor += line_gap

            cv2.putText(
                frame,
                f"Category: {current_category}",
                (20, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,200,0),
                1
            )
            y_cursor += line_gap

            cv2.putText(
                frame,
                f"Target: {clean_pose_name(target_pose)[:28]}",
                (20, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0,255,255),
                1
            )
            y_cursor += line_gap

            cv2.putText(
                frame,
                f"Progress: {progress:.1f}%",
                (20, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255,255,0),
                1
            )
            y_cursor += line_gap

            # Only show the ghost skeleton once the user is reasonably
            # close to the target pose (progress bar is yellow or green),
            # so it acts as a hint rather than spoiling the answer upfront.
            if progress >= 40:
                ghost_box_w = 140
                ghost_box_h = 180
                ghost_box_x = w - ghost_box_w - 20
                ghost_box_y = 30

                draw_ghost_skeleton(
                    frame,
                    target_pose,
                    ghost_box_x,
                    ghost_box_y,
                    ghost_box_w,
                    ghost_box_h
                )

            if pose_achieved:

                achieved_text = "TARGET ACHIEVED"
                text_size, _ = cv2.getTextSize(
                    achieved_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
                )
                achieved_x = (w - text_size[0]) // 2

                cv2.putText(
                    frame,
                    achieved_text,
                    (achieved_x, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

                next_text = "Ready for next pose"
                text_size2, _ = cv2.getTextSize(
                    next_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                next_x = (w - text_size2[0]) // 2

                cv2.putText(
                    frame,
                    next_text,
                    (next_x, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    1
                )

                # ── Auto-capture: hold-to-confirm ──────────────────────
                # We only start/keep counting while pose_achieved stays
                # True. If the user drops out of the pose before
                # HOLD_SECONDS elapses, the timer resets below (in the
                # `else` branch) so a quick pass-through never triggers
                # a capture.
                now = time.time()

                if hold_start_time is None:
                    hold_start_time = now

                held_for = now - hold_start_time
                remaining = max(0.0, HOLD_SECONDS - held_for)

                if remaining > 0:
                    countdown_text = f"Hold still... {remaining:.1f}s"
                    cv2.putText(
                        frame,
                        countdown_text,
                        (achieved_x - 20, h - 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2
                    )
                else:
                    # Hold duration satisfied — capture now using the
                    # clean (no-overlay) frame.
                    saved_path = save_capture(clean_frame, target_pose)
                    print(f"[auto-capture] Saved: {saved_path}")

                    last_capture_time = now
                    last_captured_pose = target_pose
                    hold_start_time = None

                    captured_text = "CAPTURED!"
                    cap_size, _ = cv2.getTextSize(
                        captured_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                    )
                    cap_x = (w - cap_size[0]) // 2
                    cv2.putText(
                        frame,
                        captured_text,
                        (cap_x, h - 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    # ── Advance to the next target pose ─────────────────
                    # The just-achieved pose is now done — automatically
                    # lock a new target (same category) so the user can
                    # immediately move on to the next one.
                    locked_target_pose = pick_new_target_pose(
                        locked_target_category,
                        exclude=target_pose
                    )

                    # Load its reference photo right away (don't wait for
                    # next frame's target_changed check) so there's no
                    # one-frame flash of a missing/stale image.
                    target_img = None
                    if locked_target_pose is not None:
                        _, new_image_path = get_target_photo_info(locked_target_pose)
                        if new_image_path:
                            loaded_img = cv2.imread(new_image_path)
                            if loaded_img is not None:
                                target_img = cv2.resize(loaded_img, (140, 180))

            else:
                # Pose not currently achieved — reset the hold timer so
                # a future achievement starts counting from zero again.
                hold_start_time = None

            # Progress bar gets its own reserved space, separate from text
            bar_x = 20
            bar_y = y_cursor
            bar_w = 300
            bar_h = 18

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + bar_w, bar_y + bar_h),
                (255,255,255),
                2
            )

            fill_w = int(
                (progress / 100) * bar_w
            )

            if progress < 40:
                color_bar = (0,0,255)

            elif progress < 80:
                color_bar = (0,255,255)

            else:
                color_bar = (0,255,0)

            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + fill_w, bar_y + bar_h),
                color_bar,
                -1
            )

            y_cursor += bar_h + line_gap

            for text in feedback[:4]:

                cv2.putText(
                    frame,
                    text,
                    (20, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255,255,255),
                    1
                )

                y_cursor += 25

            y_cursor += 10

            cv2.putText(
                frame,
                f"L-Elbow: {current_angles['left_elbow']:.0f}",
                (20, y_cursor),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255,255,255),
                1
            )

        else:
            # No prediction this frame (no person/landmarks, or model not
            # confident yet) — make sure a stale hold-timer doesn't keep
            # counting in the background while nothing is being tracked.
            hold_start_time = None

        if target_img is not None and progress >= 40:

            h2, w2, _ = target_img.shape

            x_offset = frame.shape[1] - w2 - 20
            y_offset = 20

            frame[
                y_offset:y_offset+h2,
                x_offset:x_offset+w2
            ] = target_img

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()