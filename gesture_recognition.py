from collections import deque
import math
import os
import time
import urllib.request
import cv2
import mediapipe as mp

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def get_palm_scale(lm):
    # Max of palm height & knuckle width so forward punches don't shrink scale to zero
    return max(dist(lm[0], lm[9]), dist(lm[5], lm[17]), 1e-6)


def is_finger_extended(lm, tip, pip, mcp):
    # Distance from wrist works even when hand is upside down or sideways
    d_tip = dist(lm[tip], lm[0])
    d_pip = dist(lm[pip], lm[0])
    d_mcp = dist(lm[mcp], lm[0])
    return d_tip > d_pip * 1.08 and d_tip > d_mcp * 1.2


def get_finger_states(lm):
    return (
        is_finger_extended(lm, 8, 6, 5),     # index
        is_finger_extended(lm, 12, 10, 9),   # middle
        is_finger_extended(lm, 16, 14, 13),  # ring
        is_finger_extended(lm, 20, 18, 17),  # pinky
    )


def is_waving(history):
    if len(history) < 10:
        return False
    moves = [history[i] - history[i - 1] for i in range(1, len(history)) if abs(history[i] - history[i - 1]) > 0.008]
    if len(moves) < 4:
        return False
    reversals = sum(1 for i in range(1, len(moves)) if moves[i] * moves[i - 1] < 0)
    return reversals >= 1 and (max(history) - min(history)) > 0.06


def classify_two_hands(h1, h2):
    avg_palm = max((get_palm_scale(h1) + get_palm_scale(h2)) / 2.0, 1e-6)

    # Love (heart hands): thumbs & index tips meet with hollow gap between knuckles
    thumb_touch = dist(h1[4], h2[4]) < avg_palm * 0.75
    index_touch = dist(h1[8], h2[8]) < avg_palm * 0.75
    knuckle_gap = dist(h1[5], h2[5]) > avg_palm * 0.65
    arch_up = ((h1[8].y + h2[8].y) / 2.0) < ((h1[4].y + h2[4].y) / 2.0)
    if thumb_touch and index_touch and knuckle_gap and arch_up:
        return "Love"

    # Pray / Raised Hands: both hands open with all 4 fingers pointing up
    f1 = get_finger_states(h1)
    f2 = get_finger_states(h2)
    if all(f1) and all(f2) and h1[12].y < h1[0].y and h2[12].y < h2[0].y:
        return "Pray"

    return None


def classify_single_hand(lm, wrist_hist):
    index_ext, middle_ext, ring_ext, pinky_ext = get_finger_states(lm)
    palm_scale = get_palm_scale(lm)
    palm_width = max(dist(lm[5], lm[17]), 1e-6)

    # 1. Super (OK): thumb tip & index tip touch; other 3 fingers up
    if (dist(lm[4], lm[8]) / palm_scale) < 0.42 and middle_ext and ring_ext and pinky_ext:
        return "Super (OK)"

    # 2. All 4 fingers curled: Thumbs Up / Thumbs Down / Punch / Fist
    if not (index_ext or middle_ext or ring_ext or pinky_ext):
        thumb_dy = lm[4].y - lm[2].y
        thumb_dx = abs(lm[4].x - lm[2].x)
        thumb_span = dist(lm[4], lm[2])
        thumb_far = (
            dist(lm[4], lm[5]) > palm_scale * 0.45
            or dist(lm[4], lm[9]) > palm_scale * 0.58
            or dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.12
        )

        if thumb_far and thumb_span > palm_scale * 0.35 and abs(thumb_dy) > thumb_dx * 0.7:
            if thumb_dy < -palm_scale * 0.25 and lm[4].y < lm[3].y:
                return "Thumbs Up"
            if thumb_dy > palm_scale * 0.25 and lm[4].y > lm[3].y:
                return "Thumbs Down"

        # Punch (knuckles forward toward camera) vs upright Fist
        vertical_palm = lm[0].y - lm[9].y
        z_forward = lm[0].z - lm[9].z
        if vertical_palm < palm_width * 0.72 or z_forward > 0.06:
            return "Punch"
        return "Fist"

    # 3. Only index finger extended: Pointing Up / Pointing Down
    if index_ext and not (middle_ext or ring_ext or pinky_ext):
        dy_idx = lm[8].y - lm[5].y
        dx_idx = abs(lm[8].x - lm[5].x)
        if abs(dy_idx) > dx_idx * 0.7:
            if dy_idx < -palm_scale * 0.25:
                return "Pointing Up"
            if dy_idx > palm_scale * 0.25:
                return "Pointing Down"

    # 4. Index + middle extended: Peace (crossed/close) vs Victory (V-shape)
    if index_ext and middle_ext and not (ring_ext or pinky_ext):
        mcp_gap = max(dist(lm[5], lm[9]), 1e-6)
        tip_gap = dist(lm[8], lm[12])
        crossed = (lm[8].x - lm[12].x) * (lm[5].x - lm[9].x) <= 0
        if crossed or tip_gap < mcp_gap * 1.15:
            return "Peace"
        return "Victory"

    # 5. All 4 fingers extended: Bye (spread wide or waving) vs Palm (fingers together)
    if index_ext and middle_ext and ring_ext and pinky_ext:
        avg_gap = (
            dist(lm[8], lm[12]) + dist(lm[12], lm[16]) + dist(lm[16], lm[20])
        ) / (3.0 * palm_width)
        if avg_gap > 0.45 or is_waving(wrist_hist):
            return "Bye"
        return "Palm"

    return "Unknown"


def draw_hand(frame, lm):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 220, 120), 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (0, 165, 255), -1, cv2.LINE_AA)


def draw_label(frame, text, x, y, color=(0, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    x = max(10, min(x, frame.shape[1] - tw - 12))
    y = max(th + 14, min(y, frame.shape[0] - 12))
    cv2.rectangle(frame, (x - 6, y - th - 8), (x + tw + 6, y + 6), (15, 23, 42), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)


def smooth_label(buf, label):
    buf.append(label)
    return max(set(buf), key=buf.count)


def main():
    download_model()
    os.makedirs("outputs", exist_ok=True)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check camera permissions or close other apps using it.")
        return

    wrist_hist = {"Left": deque(maxlen=14), "Right": deque(maxlen=14)}
    label_buf = {"Left": deque(maxlen=5), "Right": deque(maxlen=5)}
    two_hand_buf = deque(maxlen=5)

    start_time = time.time()
    last_ts = -1
    prev_tick = cv2.getTickCount()

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts = int((time.time() - start_time) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            result = landmarker.detect_for_video(mp_image, ts)
            h, w = frame.shape[:2]

            if result.hand_landmarks:
                for lm in result.hand_landmarks:
                    draw_hand(frame, lm)

                two_label = None
                if len(result.hand_landmarks) == 2:
                    two_label = classify_two_hands(result.hand_landmarks[0], result.hand_landmarks[1])

                if two_label:
                    stable = smooth_label(two_hand_buf, two_label)
                    all_pts = [p for lm in result.hand_landmarks for p in lm]
                    cx = int(((min(p.x for p in all_pts) + max(p.x for p in all_pts)) / 2.0) * w) - 55
                    cy = int(min(p.y for p in all_pts) * h) - 14
                    draw_label(frame, f"{stable} (2 Hands)", cx, cy, (255, 220, 80))
                else:
                    two_hand_buf.clear()
                    for idx, lm in enumerate(result.hand_landmarks):
                        side = (
                            result.handedness[idx][0].category_name
                            if idx < len(result.handedness)
                            else "Right"
                        )
                        conf = (
                            result.handedness[idx][0].score * 100
                            if idx < len(result.handedness)
                            else 0.0
                        )
                        wrist_hist.setdefault(side, deque(maxlen=14)).append(lm[0].x)
                        raw_gesture = classify_single_hand(lm, wrist_hist[side])
                        stable_gesture = smooth_label(label_buf.setdefault(side, deque(maxlen=5)), raw_gesture)

                        tx = int(min(p.x for p in lm) * w)
                        ty = int(min(p.y for p in lm) * h) - 12
                        draw_label(frame, f"{stable_gesture} ({conf:.1f}%)", tx, ty)
            else:
                two_hand_buf.clear()
                for k in wrist_hist:
                    wrist_hist[k].clear()
                    label_buf[k].clear()

            curr_tick = cv2.getTickCount()
            fps = cv2.getTickFrequency() / max(curr_tick - prev_tick, 1)
            prev_tick = curr_tick

            cv2.putText(
                frame, f"FPS: {fps:.1f} | 13 Gestures | s: save | q: quit",
                (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 0), 2, cv2.LINE_AA
            )
            cv2.putText(
                frame, "Thumbs Up/Down | Super | Fist/Punch | Bye/Palm | Pray/Love | Peace/Victory | Point Up/Down",
                (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA
            )

            cv2.imshow("Real-Time Gesture Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                out_path = f"outputs/demo_gesture_{int(time.time())}.png"
                cv2.imwrite(out_path, frame)
                print(f"Saved {out_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()