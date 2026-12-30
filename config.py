# --- CẤU HÌNH CAMERA & KHUNG HÌNH ---
RTSP_URL = "rtsp://admin:TIJEQB@192.168.1.71:554/h264_stream"
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# --- ĐƯỜNG DẪN DỮ LIỆU & MÔ HÌNH ---
FACES_DIR = "faces"
GESTURE_MODEL_PATH = "model_n19.pkl"
DEFAULT_CAPTURE_PREFIX = "Dao_Xuan_Phu"

# --- CẤU HÌNH YOLO11N-POSE (NỐI CÁNH TAY VỚI ĐÚNG NGƯỜI) ---
USE_POSE = True            # Nhấn phím 'p' khi đang chạy để bật/tắt nhanh và so sánh FPS
POSE_MODEL_PATH = "yolo11n-pose.pt"
POSE_IMGSZ = 320           # Độ phân giải nhỏ giúp giữ FPS cao
POSE_SKIP_FRAMES = 2       # Chạy YOLO-Pose mỗi 2 khung hình
POSE_CONF = 0.35
WRIST_MATCH_MAX_PX = 95.0  # Khoảng cách tối đa (pixel) giữa cổ tay MediaPipe và YOLO

# --- NGƯỠNG NHẬN DIỆN KHUÔN MẶT & CHE TAY ---
ENTER_THRESHOLD = 0.54
KEEP_THRESHOLD = 0.62
MAX_OCCLUDED_FRAMES = 240  # Giữ trạng thái ~8-10s khi tay che mặt

# --- NGƯỠNG CỬ CHỈ TAY & CHỐNG SPAM SPI ---
GESTURE_CONF_THRESHOLD = 70.0  # Chỉ chốt lệnh nếu xác suất >= 70%
STABLE_FRAMES_REQUIRED = 6     # Giữ ổn định 6 khung hình liên tiếp mới gửi SPI
SPI_RESEND_INTERVAL = 1.0      # Giữ nguyên tay -> nhắc lại mỗi 1.0 giây

# --- CẤU HÌNH SPI JETSON -> STM32 ---
SPI_BUS = 0
SPI_DEVICE = 0
SPI_MAX_SPEED_HZ = 500000
SPI_MODE = 0

# --- BẢNG MÃ HEX GỬI SPI & DANH SÁCH THÀNH VIÊN ---
HEX_BYTES_MAP = {
    "7": ("3CFD", [0x3C, 0xFD]),
    "2": ("3563", [0x35, 0x63]),
    "8": ("3B86", [0x3B, 0x86]),
    "3": ("AC60", [0xAC, 0x60]),
}

NAME_MAP = {
    "Do_Minh_Nhat": "Do Minh Nhat",
    "Dao_Xuan_Phu": "Dao Xuan Phu",
    "Nguyen_Phuc_Nguyen": "Nguyen Phuc Nguyen",
    "Nguyen_Nhu_Huy": "Nguyen Nhu Huy",
}
