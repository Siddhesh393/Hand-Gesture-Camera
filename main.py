import cv2
import time
import mediapipe as mp
import numpy as np
from gestures.zoom import apply_zoom, zoom_locked, zoom_scale, lock_zoom, unlock_zoom
from gestures.screenshot import take_photo

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
drawing = mp.solutions.drawing_utils

photo_timer_started = False
start_time = 0

cap = cv2.VideoCapture(0)

def flash_effect(frame, window_name="Camera Control"):
    """Creates a white flash animation when photo is captured."""
    h, w, _ = frame.shape
    flash = np.ones((h, w, 3), dtype=np.uint8) * 255  # pure white

    # Quick flash animation: fade-out effect
    for alpha in [1.0, 0.7, 0.5, 0.3, 0]:
        blended = cv2.addWeighted(flash, alpha, frame, 1 - alpha, 0)
        cv2.imshow(window_name, blended)
        cv2.waitKey(30)


def get_landmarks_list(hand_landmarks, frame):
    h, w, _ = frame.shape
    return [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

def is_palm_open(landmarks_list):
    # MediaPipe indices for fingertips and pips:
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks_list[tip][1] >= landmarks_list[pip][1]:  
            return False  # fingertip is not above pip
    return True

def is_fist(landmarks_list):
    # Finger tip and pip indices (MediaPipe standard)
    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    folded = []
    for tip, pip in zip(finger_tips, finger_pips):
        if landmarks_list[tip][1] > landmarks_list[pip][1]:  # tip below pip
            folded.append(True)
        else:
            folded.append(False)

    return all(folded)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # -----------------------------------------
    # Get landmarks_list or None if no hand
    # -----------------------------------------
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        landmarks_list = get_landmarks_list(hand_landmarks, frame)
    else:
        landmarks_list = None

    # -----------------------------------------
    # If timer NOT running → detect gestures + allow zoom
    # -----------------------------------------
    if not photo_timer_started:

        if landmarks_list is not None:

            # Palm → start timer + lock zoom
            if is_palm_open(landmarks_list):
                print("🖐 Palm detected — starting 3s timer...")
                lock_zoom()
                photo_timer_started = True
                start_time = time.time()

            # Fist → unlock zoom
            elif is_fist(landmarks_list):
                unlock_zoom()

        # Apply zoom (works with landmarks_list or None)
        frame, zoom_scale = apply_zoom(frame, landmarks_list)
        

    # -----------------------------------------
    # Timer running — keep zoom constant, ignore gestures
    # -----------------------------------------
    else:
        frame, _ = apply_zoom(frame, None)  # Keep locked zoom, ignore hand
        
        elapsed = time.time() - start_time
        remaining = 3 - elapsed

        if remaining > 0:
            cv2.putText(frame, f"Capturing in {int(remaining)}s",
                        (200, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 255), 3)

        else:
            print("📸 Taking photo...")

            flash_effect(frame)
            take_photo(frame)

            photo_timer_started = False

            time.sleep(1.0)
            unlock_zoom()

    # ---------------------------------------------------
    # ✅ SHOW ZOOM LEVEL ON SCREEN (NOT SAVED IN PHOTO)
    # ---------------------------------------------------
    cv2.putText(frame, f"Zoom: {zoom_scale:.1f}x",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 3)

    # ---------------------------------------------------
    cv2.imshow("Camera Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()



