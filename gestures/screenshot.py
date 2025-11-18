import cv2
import os
import time
import numpy as np
from datetime import datetime

def take_photo(frame):
    """Takes a photo with timestamp overlay, flash, and saves in photos/ folder."""
    photos_dir = "C:/Users/siddh/Progamming/Projects/Data_Science_Projects/Face_Detection/photos"
    os.makedirs(photos_dir, exist_ok=True)

    # Add timestamp overlay
    frame_copy = frame.copy()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame_copy, timestamp, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Flash effect
    white = np.full_like(frame_copy, 255)
    flash = cv2.addWeighted(white, 0.7, frame_copy, 0.3, 0)
    cv2.imshow("Flash", flash)
    cv2.waitKey(150)
    cv2.destroyWindow("Flash")

    # Save photo
    filename = os.path.join(photos_dir, f"photo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
    cv2.imwrite(filename, frame_copy)
    print(f"📸 Photo saved at: {filename}")
