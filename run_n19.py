import os
import pickle
import threading
import time
import cv2
import mediapipe as mp
import numpy as np

# Thử nạp thư viện SPI phần cứng của Jetson (chạy trên Laptop sẽ tự dùng chế độ mô phỏng SPI)
try:
    import spidev
    spi = spidev.SpiDev()
    spi.open(0, 0)  # SPI0, CS0 trên Jetson Nano (Pin 19 MOSI, Pin 23 SCLK, Pin 24 CS0)
    spi.max_speed_hz = 500000
    spi.mode = 0    # SPI Mode 0 (CPOL=0, CPHA=0) khớp mặc định với STM32
    HAS_SPI = True
    print("Da ket noi phan cung SPI Jetson -> STM32 Bluepill!")
except Exception:
    HAS_SPI = False
    print("Che do chay Laptop: Mo phong xuat chuoi byte SPI ra man hinh.")

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
RTSP_URL = "rtsp://admin:TIJEQB@15.15.13.51:554/h264_stream"

# --- LUỒNG ĐỌC CAMERA ĐA LUỒNG ---
class RTSPCameraStream:
    def __init__(self, url):
        self.url = url
        self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                self.cap.open(self.url, cv2.CAP_FFMPEG)
                time.sleep(0.5)
                continue
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret = ret
                    self.frame = frame
            else:
                self.cap.release()
                time.sleep(0.5)
                self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return False, None

    def release(self):
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()

with open("model_n19.pkl", "rb") as f:
    gesture_model = pickle.load(f)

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

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

# Hạ nhẹ ngưỡng nhận tay để bám tốt hơn khi tay giơ sát cam / che trước mặt
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.55,
    min_tracking_confidence=0.5
)
face_mesh_static = mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.35)
face_mesh_live = mp_face.FaceMesh(static_image_mode=False, max_num_faces=4, min_detection_confidence=0.35)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def calc_ear(landmarks, eye_indices):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in eye_indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h) if h > 0 else 0.3

# --- KIỂM TRA VÙNG CHỒNG LẤN GIỮA TAY VÀ MẶT ---
def boxes_overlap(box_a, box_b, margin=0.04):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (
        ax2 + margin < bx1 or
        ax1 - margin > bx2 or
        ay2 + margin < by1 or
        ay1 - margin > by2
    )

# --- TRÍCH XUẤT ĐẶC TRƯNG KHUÔN MẶT ---
def extract_face_signature(image_bgr, face_landmarks):
    h, w = image_bgr.shape[:2]
    lms = face_landmarks.landmark

    src_pts = np.array([
        [lms[33].x * w, lms[33].y * h],
        [lms[263].x * w, lms[263].y * h],
        [lms[13].x * w, lms[13].y * h]
    ], dtype=np.float32)

    dst_pts = np.array([
        [18.0, 24.0],
        [46.0, 24.0],
        [32.0, 48.0]
    ], dtype=np.float32)

    M = cv2.getAffineTransform(src_pts, dst_pts)
    aligned = cv2.warpAffine(image_bgr, M, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    oval_idx = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    oval_pts = np.array([[lms[i].x * w, lms[i].y * h, 1.0] for i in oval_idx], dtype=np.float32)
    oval_aligned = (oval_pts @ M.T).astype(np.int32)
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.fillConvexPoly(mask, oval_aligned, 255)
    mask[:15, :] = 0
    valid = mask > 0

    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    smooth_gray = cv2.GaussianBlur(clahe.apply(gray), (7, 7), 2.0).astype(np.float32)
    if np.any(valid):
        g_mean = np.mean(smooth_gray[valid])
        g_std = np.std(smooth_gray[valid]) + 1e-6
        norm_g = np.where(valid, (smooth_gray - g_mean) / g_std, 0.0)
    else:
        norm_g = smooth_gray
    struct_patch = cv2.resize(norm_g[15:61, 10:54], (12, 12), interpolation=cv2.INTER_AREA).flatten()
    struct_patch -= np.mean(struct_patch)
    feat_struct = struct_patch / (np.linalg.norm(struct_patch) + 1e-6)

    lab = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB), (5, 5), 1.5).astype(np.float32)
    lab_feats = []
    for ch in (1, 2):
        c_img = lab[:, :, ch]
        if np.any(valid):
            c_norm = np.where(valid, (c_img - np.mean(c_img[valid])) / (np.std(c_img[valid]) + 1e-6), 0.0)
        else:
            c_norm = c_img
        p = cv2.resize(c_norm[15:61, 10:54], (8, 8), interpolation=cv2.INTER_AREA).flatten()
        lab_feats.append(p)
    feat_lab = np.concatenate(lab_feats)
    feat_lab -= np.mean(feat_lab)
    feat_lab /= (np.linalg.norm(feat_lab) + 1e-6)

    def dist2d(a, b):
        return np.hypot(lms[a].x - lms[b].x, lms[a].y - lms[b].y) + 1e-6

    eye_span = dist2d(33, 263)
    vert_span = dist2d(168, 152)
    cheek_z = (lms[234].z + lms[454].z) / 2.0
    ratios = np.array([
        dist2d(133, 362) / eye_span,
        dist2d(33, 133) / eye_span,
        dist2d(362, 263) / eye_span,
        dist2d(159, 145) / dist2d(33, 133),
        dist2d(386, 374) / dist2d(362, 263),
        dist2d(105, 159) / vert_span,
        dist2d(334, 386) / vert_span,
        dist2d(168, 1) / vert_span,
        dist2d(98, 327) / eye_span,
        dist2d(61, 291) / eye_span,
        dist2d(0, 17) / vert_span,
        dist2d(17, 152) / vert_span,
        dist2d(234, 454) / eye_span,
        dist2d(172, 397) / eye_span,
        (lms[1].z - cheek_z) / eye_span,
        (lms[168].z - cheek_z) / eye_span,
        (lms[152].z - cheek_z) / eye_span,
        (lms[13].z - cheek_z) / eye_span,
    ], dtype=np.float32)
    ratios = (ratios - np.mean(ratios)) / (np.std(ratios) + 1e-6)
    feat_ratios = ratios / (np.linalg.norm(ratios) + 1e-6)

    return np.concatenate([
        feat_struct * np.sqrt(0.45),
        feat_lab * np.sqrt(0.25),
        feat_ratios * np.sqrt(0.30)
    ])

# --- CHỐNG GIẢ MẠO ---
def get_liveness_vector(flms, cx, cy):
    lms = flms.landmark
    nose_tip = np.array([lms[1].x, lms[1].y])
    left_cheek = np.array([lms[234].x, lms[234].y])
    right_cheek = np.array([lms[454].x, lms[454].y])
    forehead = np.array([lms[10].x, lms[10].y])
    chin = np.array([lms[152].x, lms[152].y])

    d_left = np.linalg.norm(nose_tip - left_cheek)
    d_right = np.linalg.norm(nose_tip - right_cheek)
    yaw_ratio = (d_left - d_right) / (d_left + d_right + 1e-6)

    d_up = np.linalg.norm(nose_tip - forehead)
    d_down = np.linalg.norm(nose_tip - chin)
    pitch_ratio = (d_up - d_down) / (d_up + d_down + 1e-6)

    ear = (calc_ear(lms, LEFT_EYE) + calc_ear(lms, RIGHT_EYE)) / 2.0
    face_h = d_up + d_down + 1e-6
    mouth_open = np.linalg.norm(np.array([lms[13].x, lms[13].y]) - np.array([lms[14].x, lms[14].y])) / face_h
    return np.array([yaw_ratio, pitch_ratio, ear, mouth_open, cx, cy])

def smooth_ptp(signal_1d):
    if len(signal_1d) < 4:
        return 0.0
    kernel = np.array([0.25, 0.5, 0.25])
    smoothed = np.convolve(signal_1d, kernel, mode="valid")
    return float(np.ptp(smoothed))

def detect_phone_or_paper_spoof(frame, x1, y1, x2, y2):
    h, w, _ = frame.shape
    fh = max(1, y2 - y1)
    face_roi = frame[y1:y2, x1:x2]
    if face_roi.size == 0:
        return False

    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    glare_ratio = np.mean(gray_face > 240)
    if glare_ratio > 0.12:
        return True

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    top_y1 = max(0, y1 - int(0.22 * fh))
    bot_y2 = min(h, y2 + int(0.22 * fh))

    if y1 - top_y1 >= 6:
        top_strip = hsv[top_y1:y1, x1:x2]
        top_white = np.mean((top_strip[:, :, 2] > 218) & (top_strip[:, :, 1] < 45))
        if top_white > 0.35:
            return True

    if bot_y2 - y2 >= 6:
        bot_strip = hsv[y2:bot_y2, x1:x2]
        bot_white = np.mean((bot_strip[:, :, 2] > 218) & (bot_strip[:, :, 1] < 45))
        if bot_white > 0.35:
            return True

    return False

FACES_DIR = "faces"
def load_known_faces():
    faces_list = []
    if os.path.exists(FACES_DIR):
        for filename in os.listdir(FACES_DIR):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                stem = os.path.splitext(filename)[0]
                base_key = "_".join(stem.split("_")[:3]) if len(stem.split("_")) >= 3 else stem
                display_name = NAME_MAP.get(base_key, stem)
                img = cv2.imread(os.path.join(FACES_DIR, filename))
                if img is not None:
                    res = face_mesh_static.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    if res.multi_face_landmarks:
                        sig = extract_face_signature(img, res.multi_face_landmarks[0])
                        faces_list.append((display_name, sig))
                        print(f"Da nap khuon mat: {display_name} ({filename})")
    return faces_list

known_faces = load_known_faces()

def normalize_hand(landmarks):
    coords = np.array([[lm.x, lm.y] for lm in landmarks])
    coords -= coords[0]
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val
    return coords.flatten()

def send_spi_bytes(byte_list):
    if HAS_SPI:
        spi.xfer2(list(byte_list))

cam = RTSPCameraStream(RTSP_URL)
print("He thong Nhom 19 san sang! Nhan 'q' de thoat, 'r' de reset, 'c' de luu them goc mat.")

ENTER_THRESHOLD = 0.54
KEEP_THRESHOLD = 0.62
MAX_OCCLUDED_FRAMES = 240  # Giữ trạng thái tối đa ~8-10 giây khi tay che mặt

# --- THAM SỐ LỌC ỔN ĐỊNH & CHỐNG SPAM SPI ---
GESTURE_CONF_THRESHOLD = 70.0  # Chỉ chốt lệnh nếu xác suất >= 70%
STABLE_FRAMES_REQUIRED = 6     # Giữ ổn định 6 khung hình liên tiếp mới gửi SPI
SPI_RESEND_INTERVAL = 1.0      # Nếu giữ nguyên tay, gửi nhắc lại mỗi 1.0 giây

pending_gesture = None
pending_count = 0
last_sent_gesture = None
last_sent_time = 0.0
spi_status_text = "SPI OUT: Cho tin hieu hop le..."
spi_status_color = (180, 180, 180)

# --- BỘ THEO DÕI TRẠNG THÁI RIÊNG CHO TỪNG KHUÔN MẶT (MULTI-PERSON) ---
face_tracks = []
last_hand_boxes = []
hand_memory_frames = 0

def create_track(cx, cy, bw, box_norm):
    return {
        "cx": cx,
        "cy": cy,
        "bw": bw,
        "box": box_norm,
        "live_history": [],
        "liveness_score": 0.0,
        "is_live_human": False,
        "verified_name": None,
        "hold_frames": 0,
        "spoof_detect_frames": 0,
        "mismatch_frames": 0,
        "missing_frames": 0,
        "occluded_frames": 0,
    }

def reset_track(tr):
    tr["live_history"].clear()
    tr["liveness_score"] = 0.0
    tr["is_live_human"] = False
    tr["verified_name"] = None
    tr["hold_frames"] = 0
    tr["spoof_detect_frames"] = 0
    tr["mismatch_frames"] = 0
    tr["occluded_frames"] = 0

while True:
    ret, frame = cam.read()
    if not ret or frame is None:
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
        continue

    frame = cv2.resize(frame, (960, 540))
    clean_frame = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        face_tracks.clear()
        pending_gesture = None
        pending_count = 0
        last_sent_gesture = None

    if key == ord('c'):
        os.makedirs(FACES_DIR, exist_ok=True)
        save_name = f"Dao_Xuan_Phu_goc_{int(time.time())}.png"
        cv2.imwrite(os.path.join(FACES_DIR, save_name), clean_frame)
        print(f"Da luu them goc mat moi: {save_name}")
        known_faces = load_known_faces()

    face_res = face_mesh_live.process(rgb)
    hand_res = hands.process(rgb)

    # Lấy vùng bao (bounding box chuẩn hóa) của các bàn tay hiện tại
    current_hand_boxes = []
    if hand_res.multi_hand_landmarks:
        for hlms in hand_res.multi_hand_landmarks:
            hxs = [lm.x for lm in hlms.landmark]
            hys = [lm.y for lm in hlms.landmark]
            current_hand_boxes.append((min(hxs), min(hys), max(hxs), max(hys)))
        last_hand_boxes = current_hand_boxes
        hand_memory_frames = 15
    elif hand_memory_frames > 0:
        hand_memory_frames -= 1
    else:
        last_hand_boxes = []

    active_hand_boxes = current_hand_boxes if current_hand_boxes else last_hand_boxes

    visible_faces_info = []  # Lưu (cx, cy, is_auth, verified_name)
    valid_names = []
    has_stranger = False
    used_track_indices = set()

    if face_res.multi_face_landmarks:
        h, w, _ = frame.shape
        for flms in face_res.multi_face_landmarks:
            xs = [int(lm.x * w) for lm in flms.landmark]
            ys = [int(lm.y * h) for lm in flms.landmark]
            x1, y1, x2, y2 = max(0, min(xs) - 15), max(0, min(ys) - 20), min(w, max(xs) + 15), min(h, max(ys) + 15)

            cx = (x1 + x2) / (2.0 * w)
            cy = (y1 + y2) / (2.0 * h)
            bw = (x2 - x1) / float(w)
            face_box = (x1 / float(w), y1 / float(h), x2 / float(w), y2 / float(h))

            hand_occluding_face = any(boxes_overlap(face_box, hb, margin=0.05) for hb in active_hand_boxes)

            # Ghép khuôn mặt hiện tại với track tương ứng từ khung hình trước
            best_idx = None
            best_pos_dist = 0.20
            for idx, tr in enumerate(face_tracks):
                if idx in used_track_indices:
                    continue
                pos_dist = np.hypot(cx - tr["cx"], cy - tr["cy"])
                if pos_dist < best_pos_dist:
                    best_pos_dist = pos_dist
                    best_idx = idx

            if best_idx is not None:
                used_track_indices.add(best_idx)
                tr = face_tracks[best_idx]
                center_jump = np.hypot(cx - tr["cx"], cy - tr["cy"])
                scale_jump = abs(bw - tr["bw"]) / (tr["bw"] + 1e-6)
                if (center_jump > 0.085 or scale_jump > 0.14) and not (tr["is_live_human"] and hand_occluding_face):
                    reset_track(tr)
                tr["cx"], tr["cy"], tr["bw"], tr["box"] = cx, cy, bw, face_box
                tr["missing_frames"] = 0
            else:
                tr = create_track(cx, cy, bw, face_box)
                face_tracks.append(tr)
                used_track_indices.add(len(face_tracks) - 1)

            best_name = None
            min_dist = 999.0
            if known_faces:
                live_sig = extract_face_signature(clean_frame, flms)
                for name, ref_sig in known_faces:
                    dist = float(np.linalg.norm(live_sig - ref_sig))
                    if dist < min_dist:
                        min_dist = dist
                        best_name = name

            active_threshold = KEEP_THRESHOLD if (tr["is_live_human"] and tr["verified_name"] == best_name) else ENTER_THRESHOLD
            face_auth = False

            if min_dist < active_threshold and best_name is not None:
                tr["mismatch_frames"] = 0
                tr["occluded_frames"] = 0
                if tr["verified_name"] != best_name:
                    reset_track(tr)
                    tr["verified_name"] = best_name

                is_media_spoof = False if (tr["is_live_human"] and hand_occluding_face) else detect_phone_or_paper_spoof(clean_frame, x1, y1, x2, y2)

                if is_media_spoof:
                    tr["is_live_human"] = False
                    tr["liveness_score"] = 0.0
                    tr["live_history"].clear()
                    tr["spoof_detect_frames"] += 4
                    member_status = f"GIA MAO DIEN THOAI / ANH IN: ({tr['verified_name']})!"
                    member_color = (0, 0, 255)
                    has_stranger = True
                else:
                    tr["hold_frames"] = 180
                    if not tr["is_live_human"]:
                        feat_vec = get_liveness_vector(flms, cx, cy)
                        tr["live_history"].append(feat_vec)
                        if len(tr["live_history"]) > 45:
                            tr["live_history"].pop(0)

                        if len(tr["live_history"]) >= 6:
                            arr = np.array(tr["live_history"])
                            yaw_delta = smooth_ptp(arr[:, 0])
                            pitch_delta = smooth_ptp(arr[:, 1])
                            blink_delta = smooth_ptp(arr[:, 2])
                            mouth_delta = smooth_ptp(arr[:, 3])

                            vel_x = np.diff(arr[:, 4])
                            vel_y = np.diff(arr[:, 5])
                            jitter_2d = np.mean(np.abs(np.diff(vel_x))) + np.mean(np.abs(np.diff(vel_y)))

                            real_blink_or_mouth = (blink_delta > 0.018 or mouth_delta > 0.012) and (jitter_2d < 0.014)
                            real_head_3d = (yaw_delta > 0.022 or pitch_delta > 0.018) and (jitter_2d < 0.012)

                            if real_blink_or_mouth or real_head_3d:
                                tr["liveness_score"] = min(100.0, tr["liveness_score"] + 34.0)
                                tr["spoof_detect_frames"] = max(0, tr["spoof_detect_frames"] - 2)
                            else:
                                tr["spoof_detect_frames"] += 2 if jitter_2d > 0.006 else 1
                                tr["liveness_score"] = max(0.0, tr["liveness_score"] - 1.5)

                        if tr["liveness_score"] >= 100.0:
                            tr["is_live_human"] = True

                    if tr["is_live_human"]:
                        member_status = f"{tr['verified_name']} [HOP LE] (d={min_dist:.2f})"
                        member_color = (0, 255, 0)
                        face_auth = True
                        if tr["verified_name"] not in valid_names:
                            valid_names.append(tr["verified_name"])
                    else:
                        if tr["spoof_detect_frames"] >= 18:
                            member_status = f"GIA MAO ANH TINH: ({tr['verified_name']})!"
                            member_color = (0, 0, 255)
                            has_stranger = True
                        else:
                            member_status = f"Xac minh {tr['verified_name']} ({int(tr['liveness_score'])}%)..."
                            member_color = (0, 165, 255)
            else:
                if tr["is_live_human"] and tr["verified_name"] is not None and hand_occluding_face and tr["occluded_frames"] <= MAX_OCCLUDED_FRAMES:
                    tr["occluded_frames"] += 1
                    tr["hold_frames"] = max(tr["hold_frames"], 120)
                    member_status = f"{tr['verified_name']} [GIU TRANG THAI - CHE TAY]"
                    member_color = (0, 255, 0)
                    face_auth = True
                    if tr["verified_name"] not in valid_names:
                        valid_names.append(tr["verified_name"])
                else:
                    tr["mismatch_frames"] += 1
                    if tr["is_live_human"] and tr["verified_name"] is not None and tr["mismatch_frames"] <= 15:
                        member_status = f"{tr['verified_name']} [GIU TRANG THAI] (d={min_dist:.2f})"
                        member_color = (0, 255, 0)
                        face_auth = True
                        if tr["verified_name"] not in valid_names:
                            valid_names.append(tr["verified_name"])
                    else:
                        reset_track(tr)
                        member_status = f"CANH BAO: Nguoi la! (d={min_dist:.2f})"
                        member_color = (0, 0, 255)
                        has_stranger = True

            visible_faces_info.append((cx, cy, face_auth, tr["verified_name"]))
            cv2.rectangle(frame, (x1, y1), (x2, y2), member_color, 2)
            cv2.putText(frame, member_status, (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, member_color, 2)

    # Dọn dẹp hoặc duy trì track khi mặt bị tay che khuất hoàn toàn
    active_tracks = []
    for idx, tr in enumerate(face_tracks):
        if idx not in used_track_indices:
            tr["missing_frames"] += 1
            hand_covering_track = any(boxes_overlap(tr["box"], hb, margin=0.07) for hb in active_hand_boxes)

            if tr["is_live_human"]:
                if hand_covering_track and tr["missing_frames"] <= MAX_OCCLUDED_FRAMES:
                    tr["hold_frames"] = max(tr["hold_frames"], 120)
                    active_tracks.append(tr)
                elif tr["hold_frames"] > 0 and tr["missing_frames"] <= 75:
                    if not hand_res.multi_hand_landmarks:
                        tr["hold_frames"] -= 1
                    active_tracks.append(tr)
            elif tr["missing_frames"] <= 8:
                active_tracks.append(tr)
        else:
            active_tracks.append(tr)
    face_tracks = active_tracks

    # Tổng hợp thanh trạng thái phía trên cho nhiều người
    if valid_names:
        names_str = ", ".join(valid_names)
        if has_stranger:
            top_status = f"Hop le: {names_str} | CANH BAO: Co nguoi la!"
            top_color = (0, 200, 255)
        else:
            top_status = f"Thanh vien ({len(valid_names)}): {names_str} [HOP LE]"
            top_color = (0, 255, 0)
    else:
        held_valid = [tr["verified_name"] for tr in face_tracks if tr["is_live_human"] and tr["verified_name"]]
        if held_valid and not visible_faces_info:
            top_status = f"Thanh vien: {', '.join(set(held_valid))} [GIU TRANG THAI - CHE TAY]"
            top_color = (0, 255, 0)
        else:
            top_status = "CANH BAO: Nguoi la - Khoa dieu khien!"
            top_color = (0, 0, 255)

    # --- NHẬN DIỆN CỬ CHỈ TAY, LỌC ỔN ĐỊNH & GỬI SPI ---
    any_valid_present = bool(valid_names) or any(tr["is_live_human"] for tr in face_tracks)
    gesture_text = "Cu chi: Cho tin hieu..." if any_valid_present else "Cu chi: [DA KHOA - Can xac thuc nguoi that]"
    gesture_color = (0, 255, 255) if any_valid_present else (0, 0, 255)

    valid_hand_candidates = []  # Lưu (prob, pred_label, owner_name) của các tay hợp lệ
    auth_hands_per_owner = {}   # Đếm số bàn tay đang giơ của từng thành viên hợp lệ

    if hand_res.multi_hand_landmarks:
        hand_statuses = []
        for hand_lms in hand_res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            hx = float(np.mean([lm.x for lm in hand_lms.landmark]))
            hy = float(np.mean([lm.y for lm in hand_lms.landmark]))

            hand_auth = False
            owner_name = None

            if visible_faces_info:
                # Gắn bàn tay với khuôn mặt gần nhất trong khung hình
                nearest_face = min(visible_faces_info, key=lambda f: np.hypot(hx - f[0], hy - f[1]))
                hand_auth = nearest_face[2]
                owner_name = nearest_face[3]
            else:
                held_tracks = [tr for tr in face_tracks if tr["is_live_human"] and tr["verified_name"]]
                if held_tracks:
                    nearest_tr = min(held_tracks, key=lambda t: np.hypot(hx - t["cx"], hy - t["cy"]))
                    hand_auth = True
                    owner_name = nearest_tr["verified_name"]

            if hand_auth and owner_name is not None:
                auth_hands_per_owner[owner_name] = auth_hands_per_owner.get(owner_name, 0) + 1
                feat = normalize_hand(hand_lms.landmark).reshape(1, -1)
                pred_label = str(gesture_model.predict(feat)[0])
                prob = float(np.max(gesture_model.predict_proba(feat)) * 100.0)
                short_name = owner_name.split()[-1]

                if pred_label in HEX_BYTES_MAP and prob >= GESTURE_CONF_THRESHOLD:
                    hex_str, _ = HEX_BYTES_MAP[pred_label]
                    valid_hand_candidates.append((prob, pred_label, owner_name))
                    hand_statuses.append(f"[{short_name}] So:{pred_label} ({hex_str}, {prob:.0f}%)")
                else:
                    hand_statuses.append(f"[{short_name}] Dang on dinh ({prob:.0f}%)...")
                gesture_color = (0, 255, 255)
            else:
                hand_statuses.append("TU CHOI: Nguoi la khong duoc dieu khien!")
                if not any_valid_present:
                    gesture_color = (0, 0, 255)

        if hand_statuses:
            gesture_text = " | ".join(hand_statuses)

    # Xử lý Debounce & chặn xung đột lệnh trước khi đẩy ra SPI
    now = time.time()
    same_owner_two_hands = [name for name, cnt in auth_hands_per_owner.items() if cnt > 1]

    if same_owner_two_hands:
        # 1 thành viên giơ 2 tay cùng lúc -> khóa SPI ngay, không cần chờ cả 2 tay >= 70%
        pending_gesture = None
        pending_count = 0
        last_sent_gesture = None
        short_names = ", ".join(n.split()[-1] for n in same_owner_two_hands)
        spi_status_text = f"SPI OUT: [XUNG DOT - {short_names} dang gio 2 tay, chi gio 1 tay!]"
        spi_status_color = (0, 0, 255)
    elif valid_hand_candidates:
        distinct_labels = sorted({item[1] for item in valid_hand_candidates})

        if len(distinct_labels) > 1:
            # 2 thành viên khác nhau giơ 2 số khác nhau -> khóa SPI tránh xung đột
            pending_gesture = None
            pending_count = 0
            last_sent_gesture = None
            conflict_str = " & ".join(distinct_labels)
            spi_status_text = f"SPI OUT: [XUNG DOT LENH ({conflict_str}) - Chi giu 1 cu chi!]"
            spi_status_color = (0, 0, 255)
        else:
            best_prob, best_label, best_owner = max(valid_hand_candidates, key=lambda x: x[0])

            if best_label == pending_gesture:
                pending_count += 1
            else:
                pending_gesture = best_label
                pending_count = 1

            if pending_count >= STABLE_FRAMES_REQUIRED:
                hex_str, byte_arr = HEX_BYTES_MAP[best_label]
                spi_hex = f"0x{byte_arr[0]:02X} 0x{byte_arr[1]:02X}"
                if (best_label != last_sent_gesture) or (now - last_sent_time >= SPI_RESEND_INTERVAL):
                    send_spi_bytes(byte_arr)
                    last_sent_gesture = best_label
                    last_sent_time = now
                    mode_tag = "SPI HW" if HAS_SPI else "SPI SIM"
                    print(f"[{time.strftime('%H:%M:%S')}] [{mode_tag}] User: {best_owner} | So: {best_label} | HEX: {hex_str} | Bytes: {spi_hex} ({best_prob:.0f}%)")
                spi_status_text = f"SPI OUT ({'HW' if HAS_SPI else 'SIM'}): DA GUI So {best_label} -> {spi_hex} [{best_owner.split()[-1]}]"
                spi_status_color = (0, 255, 0)
            else:
                spi_status_text = f"SPI OUT: Dang giu on dinh So {best_label} ({pending_count}/{STABLE_FRAMES_REQUIRED})..."
                spi_status_color = (0, 200, 255)
    else:
        # Khi hạ tay hoặc chỉ có người lạ -> reset bộ đệm để lần giơ tay sau gửi ngay
        pending_gesture = None
        pending_count = 0
        last_sent_gesture = None
        if any_valid_present:
            spi_status_text = "SPI OUT: Cho cu chi hop le..."
            spi_status_color = (180, 180, 180)
        else:
            spi_status_text = "SPI OUT: [DA KHOA]"
            spi_status_color = (0, 0, 255)

    # Khung hiển thị trạng thái 3 dòng phía trên
    cv2.rectangle(frame, (15, 15), (945, 122), (20, 20, 20), -1)
    cv2.putText(frame, f"NHOM 19 - {top_status}", (25, 43),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, top_color, 2)
    cv2.putText(frame, gesture_text, (25, 76),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, gesture_color, 2)
    cv2.putText(frame, spi_status_text, (25, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, spi_status_color, 2)

    cv2.imshow("Nhom 19 - AI + Anti-Spoofing (10 Diem)", frame)
    if key == ord('q'):
        break

if HAS_SPI:
    spi.close()
cam.release()
cv2.destroyAllWindows()
