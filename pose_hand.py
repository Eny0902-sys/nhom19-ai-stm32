import pickle
import cv2
import mediapipe as mp
import numpy as np
import config


def normalize_hand(landmarks):
    coords = np.array([[lm.x, lm.y] for lm in landmarks])
    coords -= coords[0]
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords /= max_val
    return coords.flatten()


def _extract_pose_people(pose_res):
    people = []
    if not pose_res or pose_res[0].keypoints is None or pose_res[0].keypoints.xy is None:
        return people
    kpts_xy = pose_res[0].keypoints.xy.cpu().numpy()
    if pose_res[0].keypoints.conf is not None:
        kpts_conf = pose_res[0].keypoints.conf.cpu().numpy()
    else:
        kpts_conf = np.ones((len(kpts_xy), 17), dtype=np.float32)

    for xy, cf in zip(kpts_xy, kpts_conf):
        if len(xy) < 11:
            continue
        head_pts = [xy[i] for i in range(5) if cf[i] > 0.25 and (xy[i][0] > 1 or xy[i][1] > 1)]
        if head_pts:
            head_xy = tuple(np.mean(head_pts, axis=0))
        elif cf[5] > 0.25 and cf[6] > 0.25:
            sh_mid = (xy[5] + xy[6]) / 2.0
            sh_w = np.linalg.norm(xy[5] - xy[6])
            head_xy = (float(sh_mid[0]), float(sh_mid[1] - 0.55 * sh_w))
        else:
            head_xy = None

        people.append({
            "xy": xy,
            "conf": cf,
            "head_xy": head_xy,
            "is_auth": False,
            "owner_name": None,
        })
    return people


def _draw_pose_arms(frame, person):
    xy, cf = person["xy"], person["conf"]
    color = (0, 255, 0) if person["is_auth"] else (0, 0, 255)
    for a, b in ((5, 7), (7, 9), (6, 8), (8, 10)):
        if cf[a] > 0.25 and cf[b] > 0.25:
            p1 = (int(xy[a][0]), int(xy[a][1]))
            p2 = (int(xy[b][0]), int(xy[b][1]))
            if (p1[0] > 1 or p1[1] > 1) and (p2[0] > 1 or p2[1] > 1):
                cv2.line(frame, p1, p2, color, 2)
    for idx in (5, 6, 7, 8, 9, 10):
        if cf[idx] > 0.25 and (xy[idx][0] > 1 or xy[idx][1] > 1):
            cv2.circle(frame, (int(xy[idx][0]), int(xy[idx][1])), 4, color, -1)


class PoseHandManager:
    def __init__(self):
        with open(config.GESTURE_MODEL_PATH, "rb") as f:
            self.gesture_model = pickle.load(f)

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.5
        )

        self.use_pose = config.USE_POSE
        self.pose_model = None
        if self.use_pose:
            try:
                from ultralytics import YOLO
                self.pose_model = YOLO(config.POSE_MODEL_PATH)
                print(f"Da nap mo hinh khung xuong: {config.POSE_MODEL_PATH}")
            except Exception as e:
                self.use_pose = False
                print(f"Khong nap duoc YOLO-Pose ({e}) -> Dung che do gan tay theo khuon mat.")

        self.cached_pose_people = []
        self.last_hand_boxes = []
        self.hand_memory_frames = 0

    def toggle_pose(self):
        if self.pose_model is not None:
            self.use_pose = not self.use_pose
            self.cached_pose_people = []
            print(f"Che do YOLO-Pose: {'BAT' if self.use_pose else 'TAT'}")

    def detect_hands_and_pose(self, clean_frame, rgb, frame_idx):
        hand_res = self.hands.process(rgb)

        current_hand_boxes = []
        if hand_res.multi_hand_landmarks:
            for hlms in hand_res.multi_hand_landmarks:
                hxs = [lm.x for lm in hlms.landmark]
                hys = [lm.y for lm in hlms.landmark]
                current_hand_boxes.append((min(hxs), min(hys), max(hxs), max(hys)))
            self.last_hand_boxes = current_hand_boxes
            self.hand_memory_frames = 15
        elif self.hand_memory_frames > 0:
            self.hand_memory_frames -= 1
        else:
            self.last_hand_boxes = []

        active_hand_boxes = current_hand_boxes if current_hand_boxes else self.last_hand_boxes

        if self.use_pose and self.pose_model is not None:
            if (frame_idx % config.POSE_SKIP_FRAMES == 1) or not self.cached_pose_people:
                pose_res = self.pose_model.predict(
                    clean_frame, imgsz=config.POSE_IMGSZ, conf=config.POSE_CONF, verbose=False
                )
                self.cached_pose_people = _extract_pose_people(pose_res)
        else:
            self.cached_pose_people = []

        return hand_res, active_hand_boxes

    def match_and_draw_pose(self, frame, visible_faces_info, held_tracks):
        if not self.cached_pose_people:
            return False

        h, w, _ = frame.shape
        for p in self.cached_pose_people:
            p["is_auth"] = False
            p["owner_name"] = None

        face_anchors = [(f[0] * w, f[1] * h, f[2] * w, f[3], f[4]) for f in visible_faces_info]
        if not face_anchors:
            for tr in held_tracks:
                face_anchors.append((tr["cx"] * w, tr["cy"] * h, tr["bw"] * w, True, tr["verified_name"]))

        pair_dists = []
        for fi, (fx, fy, fbw_px, _, _) in enumerate(face_anchors):
            max_head_dist = max(75.0, fbw_px * 1.15)
            for pi, p in enumerate(self.cached_pose_people):
                if p["head_xy"] is None:
                    continue
                d_px = float(np.hypot(p["head_xy"][0] - fx, p["head_xy"][1] - fy))
                if d_px <= max_head_dist:
                    pair_dists.append((d_px, fi, pi))

        pair_dists.sort(key=lambda x: x[0])
        matched_faces, matched_poses = set(), set()
        for _, fi, pi in pair_dists:
            if fi in matched_faces or pi in matched_poses:
                continue
            matched_faces.add(fi)
            matched_poses.add(pi)
            self.cached_pose_people[pi]["is_auth"] = face_anchors[fi][3]
            self.cached_pose_people[pi]["owner_name"] = face_anchors[fi][4]

        pose_has_stranger = False
        for p in self.cached_pose_people:
            _draw_pose_arms(frame, p)
            if not p["is_auth"]:
                pose_has_stranger = True
        return pose_has_stranger

    def evaluate_hands(self, frame, hand_res, visible_faces_info, held_tracks, any_valid_present):
        h, w, _ = frame.shape
        gesture_text = "Cu chi: Cho tin hieu..." if any_valid_present else "Cu chi: [DA KHOA - Can xac thuc nguoi that]"
        gesture_color = (0, 255, 255) if any_valid_present else (0, 0, 255)

        valid_hand_candidates = []
        auth_hands_per_owner = {}

        if hand_res.multi_hand_landmarks:
            hand_statuses = []
            for hand_lms in hand_res.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_lms, self.mp_hands.HAND_CONNECTIONS)
                hx_px = float(np.mean([lm.x for lm in hand_lms.landmark])) * w
                hy_px = float(np.mean([lm.y for lm in hand_lms.landmark])) * h
                wrist_px = (hand_lms.landmark[0].x * w, hand_lms.landmark[0].y * h)

                hand_auth = False
                owner_name = None
                matched_by_pose = False

                # Ưu tiên 1: Nối cổ tay MediaPipe vào cổ tay (keypoint 9/10) của YOLO-Pose
                if self.cached_pose_people:
                    best_wrist_dist = config.WRIST_MATCH_MAX_PX
                    best_person = None
                    for p in self.cached_pose_people:
                        xy, cf = p["xy"], p["conf"]
                        for w_idx in (9, 10):
                            if cf[w_idx] > 0.25 and (xy[w_idx][0] > 1 or xy[w_idx][1] > 1):
                                d_w = float(np.hypot(wrist_px[0] - xy[w_idx][0], wrist_px[1] - xy[w_idx][1]))
                                if d_w < best_wrist_dist:
                                    best_wrist_dist = d_w
                                    best_person = p
                    if best_person is not None:
                        matched_by_pose = True
                        hand_auth = best_person["is_auth"]
                        owner_name = best_person["owner_name"]

                # Ưu tiên 2 (Dự phòng): Gán theo khuôn mặt gần nhất đúng tỉ lệ pixel 16:9
                if not matched_by_pose:
                    if visible_faces_info:
                        nearest_face = min(visible_faces_info, key=lambda f: np.hypot(hx_px - f[0] * w, hy_px - f[1] * h))
                        hand_auth = nearest_face[3]
                        owner_name = nearest_face[4]
                    elif held_tracks:
                        nearest_tr = min(held_tracks, key=lambda t: np.hypot(hx_px - t["cx"] * w, hy_px - t["cy"] * h))
                        hand_auth = True
                        owner_name = nearest_tr["verified_name"]

                if hand_auth and owner_name is not None:
                    auth_hands_per_owner[owner_name] = auth_hands_per_owner.get(owner_name, 0) + 1
                    feat = normalize_hand(hand_lms.landmark).reshape(1, -1)
                    pred_label = str(self.gesture_model.predict(feat)[0])
                    prob = float(np.max(self.gesture_model.predict_proba(feat)) * 100.0)
                    short_name = owner_name.split()[-1]

                    if pred_label in config.HEX_BYTES_MAP and prob >= config.GESTURE_CONF_THRESHOLD:
                        hex_str, _ = config.HEX_BYTES_MAP[pred_label]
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

        return valid_hand_candidates, auth_hands_per_owner, gesture_text, gesture_color
