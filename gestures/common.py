import mediapipe as mp

mpHands = mp.solutions.hands

def find_finger_tip(processed):
    if processed.multi_hand_landmarks:
        hand_landmarks = processed.multi_hand_landmarks[0]
        return hand_landmarks.landmark[mpHands.HandLandmark.INDEX_FINGER_TIP]
    return None

def get_thumb_and_index(processed):
    if processed.multi_hand_landmarks:
        hand_landmarks = processed.multi_hand_landmarks[0]
        thumb_tip = hand_landmarks.landmark[mpHands.HandLandmark.THUMB_TIP]
        index_tip = hand_landmarks.landmark[mpHands.HandLandmark.INDEX_FINGER_TIP]
        return thumb_tip, index_tip
    return None, None
