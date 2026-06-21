import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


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


def get_pose_recommendations(current_features, current_pose, top_k=3):

    similarities = []
    current_features = np.array(current_features)

    for pose_name in pose_profiles.index:

        if pose_name == current_pose:
            continue

        pose_vector = pose_profiles.loc[pose_name].values

        sim = cosine_similarity(
            current_features.reshape(1, -1),
            pose_vector.reshape(1, -1)
        )[0][0]

        similarities.append((pose_name, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_k]


def clean_pose_name(name):
    name = name.replace("_", " ")
    name = name.replace(" pose", "")
    return name.strip()[:40]


# ---------------------------------------------------------------
# SKELETON ALIGNMENT (Procrustes-lite: hip-center + torso-scale)
# ---------------------------------------------------------------
# Kenapa hip-center + torso-scale, bukan bounding box:
#   - Bounding box ikut berubah bentuk kalau pose-nya melebar/menyempit
#     (mis. tangan direntangkan), jadi skala torso/tubuh inti bisa salah.
#   - Hip-center (titik tengah landmark 23 & 24) adalah titik paling
#     stabil di tubuh manusia untuk segala pose yoga, dan jadi anchor
#     standar di riset pose-estimation (mirip "root joint" di skeleton).
#   - Scale dihitung dari jarak hip-center ke shoulder-center (proxy
#     "panjang torso"), supaya target skeleton otomatis menyesuaikan
#     besar/kecil & dekat/jauhnya user dari kamera.

LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


def get_anchor_and_scale(landmarks_xy):
    """landmarks_xy: array (33, 2) dalam pixel coordinate (sudah w,h)."""
    hip_center = (landmarks_xy[LEFT_HIP] + landmarks_xy[RIGHT_HIP]) / 2.0
    shoulder_center = (
        landmarks_xy[LEFT_SHOULDER] + landmarks_xy[RIGHT_SHOULDER]
    ) / 2.0

    torso_length = np.linalg.norm(shoulder_center - hip_center)
    torso_length = max(torso_length, 1e-6)  # hindari div by zero

    return hip_center, torso_length


def align_target_to_user(target_vector_flat, user_landmarks_xy, w, h):
    """
    target_vector_flat: (99,) dari pose_profiles -> normalized x,y,z per landmark.
    user_landmarks_xy:  (33, 2) posisi user di pixel (untuk anchor & scale).

    Return: (33, 2) posisi target skeleton dalam pixel, sudah dipindah &
    diskalakan supaya hip-center & ukuran torso-nya menyamai user.
    """
    target_pts = np.array(target_vector_flat).reshape(33, 3)[:, :2]  # buang z

    # Normalisasi internal target: pusatkan ke hip-center-nya sendiri,
    # skalakan ke torso-length-nya sendiri -> jadi bentuk "murni" (unit-less)
    t_hip_center = (target_pts[LEFT_HIP] + target_pts[RIGHT_HIP]) / 2.0
    t_shoulder_center = (
        target_pts[LEFT_SHOULDER] + target_pts[RIGHT_SHOULDER]
    ) / 2.0
    t_torso_length = np.linalg.norm(t_shoulder_center - t_hip_center)
    t_torso_length = max(t_torso_length, 1e-6)

    target_normalized = (target_pts - t_hip_center) / t_torso_length

    # Anchor & scale dari user (dalam pixel)
    user_hip_center, user_torso_length = get_anchor_and_scale(user_landmarks_xy)

    # Pasang bentuk target ke posisi & skala user
    aligned = target_normalized * user_torso_length + user_hip_center

    return aligned


def draw_dashed_line(frame, p1, p2, color, thickness=2, dash_len=10, gap_len=8):
    p1 = np.array(p1, dtype=float)
    p2 = np.array(p2, dtype=float)

    total_len = np.linalg.norm(p2 - p1)
    if total_len < 1e-3:
        return

    direction = (p2 - p1) / total_len

    n_segments = int(total_len // (dash_len + gap_len)) + 1
    pos = 0.0

    for _ in range(n_segments):
        seg_start = p1 + direction * pos
        seg_end_len = min(pos + dash_len, total_len)
        seg_end = p1 + direction * seg_end_len

        cv2.line(
            frame,
            tuple(seg_start.astype(int)),
            tuple(seg_end.astype(int)),
            color,
            thickness
        )

        pos += dash_len + gap_len


def draw_dashed_circle(frame, center, radius, color, thickness=-1):
    cv2.circle(frame, tuple(np.array(center).astype(int)), radius, color, thickness)


# ---------------------------------------------------------------

mp_holistic = mp.solutions.holistic

print("Opening camera...")
cap = cv2.VideoCapture(0)
print("Camera OK")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window_name = "Pose Recommendation"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

window_width = 1100
window_height = 750
cv2.resizeWindow(window_name, window_width, window_height)

screen_width = 1366
screen_height = 768
x_pos = (screen_width - window_width) // 2
y_pos = (screen_height - window_height) // 2
cv2.moveWindow(window_name, x_pos, y_pos)


def get_point(landmarks, idx, w, h):
    lm = landmarks.landmark[idx]
    return int(lm.x * w), int(lm.y * h)


body_connections = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28)
]

body_points = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

USER_COLOR = (255, 255, 255)      # putih - skeleton (baik mode deteksi maupun mode target)
ACHIEVED_THRESHOLD = 0.90

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=1,
    smooth_landmarks=True
) as holistic:

    while cap.isOpened():

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        rgb.flags.writeable = True

        pose_name = None
        confidence = 0.0
        top3_prob = None
        top3_idx = None
        recommendations = []
        target_pose = None
        progress = 0.0

        if results.pose_landmarks:

            pose = results.pose_landmarks

            # Fitur normalized (untuk classifier & similarity)
            features = []
            for lm in pose.landmark:
                features.extend([lm.x, lm.y, lm.z])
            features = np.array(features).reshape(1, -1)

            features_scaled = scaler.transform(features)

            with torch.no_grad():
                x_t = torch.tensor(features_scaled, dtype=torch.float32).to(device)
                output = model(x_t)
                probs = torch.softmax(output, dim=1)

                top3_prob, top3_idx = torch.topk(probs, k=3)
                top3_prob = top3_prob.cpu().numpy()[0]
                top3_idx = top3_idx.cpu().numpy()[0]

                confidence = torch.max(probs).item()
                pred_idx = torch.argmax(probs, dim=1).item()

            raw_pose_name = label_encoder.inverse_transform([pred_idx])[0]
            pose_name = clean_pose_name(raw_pose_name)

            recommendations = get_pose_recommendations(
                features.flatten(),
                raw_pose_name,
                top_k=3
            )

            # ---- Tentukan skeleton mana yang digambar: target (jika sudah ada
            # rekomendasi) atau skeleton user biasa (saat belum ada target) ----
            if recommendations:
                target_pose = recommendations[0][0]

                target_vector = pose_profiles.loc[target_pose].values

                progress = cosine_similarity(
                    features.flatten().reshape(1, -1),
                    target_vector.reshape(1, -1)
                )[0][0]

                # Posisi user dalam pixel (33, 2), dipakai sebagai anchor/scale
                user_landmarks_xy = np.array([
                    [lm.x * w, lm.y * h] for lm in pose.landmark
                ])

                target_pts_px = align_target_to_user(
                    target_vector, user_landmarks_xy, w, h
                )

                # ---- Skeleton TARGET (solid putih) - GANTIKAN skeleton user ----
                for start, end in body_connections:
                    p1 = target_pts_px[start]
                    p2 = target_pts_px[end]
                    cv2.line(
                        frame,
                        tuple(p1.astype(int)),
                        tuple(p2.astype(int)),
                        USER_COLOR, 4
                    )

                for idx in body_points:
                    p = target_pts_px[idx]
                    cv2.circle(frame, tuple(p.astype(int)), 7, USER_COLOR, -1)

            else:
                # Belum ada rekomendasi (mis. frame pertama) -> tampilkan skeleton user biasa
                for start, end in body_connections:
                    p1 = get_point(pose, start, w, h)
                    p2 = get_point(pose, end, w, h)
                    cv2.line(frame, p1, p2, USER_COLOR, 4)

                for idx in body_points:
                    p = get_point(pose, idx, w, h)
                    cv2.circle(frame, p, 7, USER_COLOR, -1)

        # Draw hand landmarks (tetap, tidak diubah)
        if results.left_hand_landmarks:
            hand = results.left_hand_landmarks
            for start, end in mp_holistic.HAND_CONNECTIONS:
                p1 = get_point(hand, start, w, h)
                p2 = get_point(hand, end, w, h)
                cv2.line(frame, p1, p2, USER_COLOR, 2)

            for lm in hand.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, USER_COLOR, -1)

        if results.right_hand_landmarks:
            hand = results.right_hand_landmarks
            for start, end in mp_holistic.HAND_CONNECTIONS:
                p1 = get_point(hand, start, w, h)
                p2 = get_point(hand, end, w, h)
                cv2.line(frame, p1, p2, USER_COLOR, 2)

            for lm in hand.landmark:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, USER_COLOR, -1)

        # ---- Text overlay: current pose, confidence, top-3 ----
        if pose_name is not None:

            cv2.putText(
                frame, pose_name, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

            cv2.putText(
                frame, f"Confidence: {confidence * 100:.2f}%", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

            y_text = 130
            for i in range(3):
                pose_i = label_encoder.inverse_transform([top3_idx[i]])[0]
                pose_i = clean_pose_name(pose_i)
                score_i = top3_prob[i] * 100

                cv2.putText(
                    frame,
                    f"{i + 1}. {pose_i[:25]} ({score_i:.1f}%)",
                    (20, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
                )
                y_text += 30

        # ---- Text overlay: target name + alignment % (kanan atas) ----
        if target_pose is not None:

            panel_x = 700

            cv2.putText(
                frame,
                f"Target: {clean_pose_name(target_pose)}",
                (panel_x, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, USER_COLOR, 2
            )

            cv2.putText(
                frame,
                f"Alignment: {progress * 100:.1f}%",
                (panel_x, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, USER_COLOR, 2
            )

            if progress >= ACHIEVED_THRESHOLD:
                cv2.putText(
                    frame, "POSE ACHIEVED!",
                    (panel_x, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 3
                )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
