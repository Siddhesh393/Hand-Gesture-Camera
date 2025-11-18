import cv2
import numpy as np

prev_distance = None
zoom_sensitivity = 0.15
zoom_scale = 1.0
zoom_locked = False

def lock_zoom():
    global zoom_locked
    zoom_locked = True

def unlock_zoom():
    global zoom_locked
    zoom_locked = False


# -----------------------------------------------------
# 1. Detect Zoom Gesture using (x, y) from landmarks_list
# -----------------------------------------------------
def fingers_for_zoom(landmarks_list):
    # (x, y) normalized
    lm = landmarks_list

    thumb_tip = lm[4]
    thumb_mcp = lm[2]

    index_tip = lm[8]
    index_pip = lm[6]

    middle_tip = lm[12]
    middle_pip = lm[10]

    ring_tip = lm[16]
    ring_pip = lm[14]

    pinky_tip = lm[20]
    pinky_pip = lm[18]

    thumb_open = thumb_tip[0] < thumb_mcp[0]
    index_open = index_tip[1] < index_pip[1]
    middle_closed = middle_tip[1] > middle_pip[1]
    ring_closed = ring_tip[1] > ring_pip[1]
    pinky_closed = pinky_tip[1] > pinky_pip[1]

    return thumb_open and index_open and middle_closed and ring_closed and pinky_closed


# -----------------------------------------------------
# 2. Apply Zoom using landmarks_list instead of mediapipe
# -----------------------------------------------------
def apply_zoom(frame, landmarks_list):
    global prev_distance, zoom_scale, zoom_locked

    h, w, _ = frame.shape
    center_x, center_y = w // 2, h // 2

    # -------------------------------------------------
    # CASE 1 — ZOOM IS LOCKED (always keep same zoom)
    # -------------------------------------------------
    if zoom_locked:
        new_w, new_h = int(w / zoom_scale), int(h / zoom_scale)
        x1 = max(center_x - new_w // 2, 0)
        y1 = max(center_y - new_h // 2, 0)
        x2 = min(center_x + new_w // 2, w)
        y2 = min(center_y + new_h // 2, h)

        cropped = frame[y1:y2, x1:x2]
        return cv2.resize(cropped, (w, h)), zoom_scale

    # -------------------------------------------------
    # CASE 2 — HAND NOT VISIBLE → KEEP LAST ZOOM
    # -------------------------------------------------
    if landmarks_list is None:
        new_w, new_h = int(w / zoom_scale), int(h / zoom_scale)
        x1 = max(center_x - new_w // 2, 0)
        y1 = max(center_y - new_h // 2, 0)
        x2 = min(center_x + new_w // 2, w)
        y2 = min(center_y + new_h // 2, h)

        cropped = frame[y1:y2, x1:x2]
        return cv2.resize(cropped, (w, h)), zoom_scale

    # -------------------------------------------------
    # CASE 3 — NO ZOOM GESTURE → KEEP LAST ZOOM
    # -------------------------------------------------
    if not fingers_for_zoom(landmarks_list):
        prev_distance = None
        new_w, new_h = int(w / zoom_scale), int(h / zoom_scale)
        x1 = max(center_x - new_w // 2, 0)
        y1 = max(center_y - new_h // 2, 0)
        x2 = min(center_x + new_w // 2, w)
        y2 = min(center_y + new_h // 2, h)

        cropped = frame[y1:y2, x1:x2]
        return cv2.resize(cropped, (w, h)), zoom_scale

    # -------------------------------------------------
    # CASE 4 — ZOOM GESTURE → ADJUST ZOOM
    # -------------------------------------------------
    thumb_tip = np.array([landmarks_list[4][0] * w,
                          landmarks_list[4][1] * h])
    index_tip = np.array([landmarks_list[8][0] * w,
                          landmarks_list[8][1] * h])

    distance = np.linalg.norm(thumb_tip - index_tip)

    if prev_distance is not None:
        diff = distance - prev_distance
        if abs(diff) > 2:
            zoom_scale += zoom_sensitivity if diff > 0 else -zoom_sensitivity
            zoom_scale = np.clip(zoom_scale, 1.0, 3.0)

    prev_distance = distance

    # Apply zoom
    new_w, new_h = int(w / zoom_scale), int(h / zoom_scale)
    x1 = max(center_x - new_w // 2, 0)
    y1 = max(center_y - new_h // 2, 0)
    x2 = min(center_x + new_w // 2, w)
    y2 = min(center_y + new_h // 2, h)

    cropped = frame[y1:y2, x1:x2]
    return cv2.resize(cropped, (w, h)), zoom_scale
