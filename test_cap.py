import cv2

# Thay /h264_stream bằng /ch1/main nếu lúc nãy trên VLC bạn mở bằng đường dẫn đó
RTSP_URL = "rtsp://admin:TIJEQB@192.168.1.14:554/ch1/main"

cap = cv2.VideoCapture(RTSP_URL)

if not cap.isOpened():
    print("Không kết nối được với IP Camera!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Mất tín hiệu khung hình...")
        break

    # Thu nhỏ khung hình về 960x540 để xử lý mượt hơn
    frame = cv2.resize(frame, (960, 540))
    cv2.imshow("IP Camera Stream", frame)

    # Nhấn phím 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
