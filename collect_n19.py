import os
import csv
import cv2
import mediapipe as mp
import numpy as np

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
RTSP_URL = "rtsp://admin:TIJEQB@192.168.1.14:554/h264_stream"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
CSV_FILE = "nhom19_gestures.csv"

# 4 ký hiệu số và chuỗi Hex của Nhóm 19
GESTURE_MAP = {
    ord('7'): ("7", "3CFD"),
    ord('2'): ("2", "3563"),
    ord('8'): ("8", "3B86"),
    ord('3'): ("3", "AC60"),
}

counts = {"7": 0, "2": 0, "8": 0, "3": 0}

def normalize_landmarks(landmarks):
    coords = np.array([[lm.x, lm.y] for lm in landmarks])
    coords -= coords[0]  # Dời gốc tọa độ về cổ tay (điểm 0)
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val
    return coords.flatten()

print("San sang! Giu phim 7, 2, 8 hoac 3 de thu thap mau. Nhan 'q' de thoat.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (960, 540))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    key = cv2.waitKey(1) & 0xFF

    if result.multi_hand_landmarks:
        for hand_lms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

            if key in GESTURE_MAP:
                label, hex_code = GESTURE_MAP[key]
                features = normalize_landmarks(hand_lms.landmark)
                with open(CSV_FILE, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([label] + features.tolist())
                counts[label] += 1
                cv2.putText(frame, f"DANG LUU SO {label} ({hex_code})", (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Hiển thị bộ đếm số mẫu đã thu thập ở góc dưới màn hình
    status = f"So mau - 7:{counts['7']} | 2:{counts['2']} | 8:{counts['8']} | 3:{counts['3']}"
    cv2.putText(frame, status, (20, 515), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

    cv2.imshow("Nhom 19 - Thu thap du lieu (7, 2, 8, 3)", frame)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()