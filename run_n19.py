import os
import time
import cv2
import config
from hardware import RTSPCameraStream, SPIController
from face_auth import FaceAuthManager
from pose_hand import PoseHandManager


def main():
    spi_ctrl = SPIController()
    cam = RTSPCameraStream(config.RTSP_URL)
    face_mgr = FaceAuthManager()
    pose_hand_mgr = PoseHandManager()

    print("He thong Nhom 19 san sang!")
    print("Phim tat: 'q' Thoat | 'r' Reset | 'p' Bat/Tat Pose | 'n' Them nguoi moi | 'c' Chup them goc mat")

    pending_gesture = None
    pending_count = 0
    last_sent_gesture = None
    last_sent_time = 0.0
    spi_status_text = "SPI OUT: Cho tin hieu hop le..."
    spi_status_color = (180, 180, 180)

    active_capture_prefix = config.DEFAULT_CAPTURE_PREFIX
    frame_idx = 0
    prev_loop_time = time.time()
    fps_smooth = 0.0

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                continue

            frame_idx += 1
            now_loop = time.time()
            dt = now_loop - prev_loop_time
            prev_loop_time = now_loop
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

            frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            clean_frame = frame.copy()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                face_mgr.reset()
                pending_gesture = None
                pending_count = 0
                last_sent_gesture = None
            elif key == ord('p'):
                pose_hand_mgr.toggle_pose()
            elif key == ord('n'):
                print("\n--- THEM KHUON MAT MOI ---")
                raw_name = input("Nhap ten nguoi moi (khong dau, VD: Nguyen Van A): ").strip()
                if raw_name:
                    safe_prefix = "_".join(raw_name.split())
                    active_capture_prefix = safe_prefix
                    os.makedirs(config.FACES_DIR, exist_ok=True)
                    save_name = f"{safe_prefix}_goc_{int(time.time())}.png"
                    cv2.imwrite(os.path.join(config.FACES_DIR, save_name), clean_frame)
                    print(f"Da luu va nap khuon mat moi: {raw_name} ({save_name})")
                    face_mgr.load_known_faces()
                    face_mgr.reset()
                prev_loop_time = time.time()
            elif key == ord('c'):
                os.makedirs(config.FACES_DIR, exist_ok=True)
                save_name = f"{active_capture_prefix}_goc_{int(time.time())}.png"
                cv2.imwrite(os.path.join(config.FACES_DIR, save_name), clean_frame)
                print(f"Da luu them goc mat cho [{active_capture_prefix}]: {save_name}")
                face_mgr.load_known_faces()

            # 1. Phát hiện tay & khung xương Pose
            hand_res, active_hand_boxes = pose_hand_mgr.detect_hands_and_pose(clean_frame, rgb, frame_idx)

            # 2. Xác thực khuôn mặt & chống giả mạo
            visible_faces_info, valid_names, has_stranger = face_mgr.process(
                frame, clean_frame, rgb, active_hand_boxes, bool(hand_res.multi_hand_landmarks)
            )
            held_tracks = face_mgr.get_held_valid_tracks()

            # 3. Ghép mặt với khung xương & vẽ cánh tay
            if pose_hand_mgr.match_and_draw_pose(frame, visible_faces_info, held_tracks):
                has_stranger = True

            # 4. Tổng hợp thanh trạng thái phía trên
            if valid_names:
                names_str = ", ".join(valid_names)
                if has_stranger:
                    top_status = f"Hop le: {names_str} | CANH BAO: Co nguoi la!"
                    top_color = (0, 200, 255)
                else:
                    top_status = f"Thanh vien ({len(valid_names)}): {names_str} [HOP LE]"
                    top_color = (0, 255, 0)
            else:
                held_valid = [tr["verified_name"] for tr in held_tracks]
                if held_valid and not visible_faces_info:
                    top_status = f"Thanh vien: {', '.join(set(held_valid))} [GIU TRANG THAI - CHE TAY]"
                    top_color = (0, 255, 0)
                else:
                    top_status = "CANH BAO: Nguoi la - Khoa dieu khien!"
                    top_color = (0, 0, 255)

            # 5. Đọc cử chỉ tay & gán chủ nhân
            any_valid_present = bool(valid_names) or bool(held_tracks)
            valid_hand_candidates, auth_hands_per_owner, gesture_text, gesture_color = pose_hand_mgr.evaluate_hands(
                frame, hand_res, visible_faces_info, held_tracks, any_valid_present
            )

            # 6. Chặn xung đột (1 người 2 tay / 2 người 2 số) & Debounce gửi SPI
            now = time.time()
            same_owner_two_hands = [name for name, cnt in auth_hands_per_owner.items() if cnt > 1]

            if same_owner_two_hands:
                pending_gesture = None
                pending_count = 0
                last_sent_gesture = None
                short_names = ", ".join(n.split()[-1] for n in same_owner_two_hands)
                spi_status_text = f"SPI OUT: [XUNG DOT - {short_names} dang gio 2 tay, chi gio 1 tay!]"
                spi_status_color = (0, 0, 255)
            elif valid_hand_candidates:
                distinct_labels = sorted({item[1] for item in valid_hand_candidates})
                if len(distinct_labels) > 1:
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

                    if pending_count >= config.STABLE_FRAMES_REQUIRED:
                        hex_str, byte_arr = config.HEX_BYTES_MAP[best_label]
                        spi_hex = f"0x{byte_arr[0]:02X} 0x{byte_arr[1]:02X}"
                        if (best_label != last_sent_gesture) or (now - last_sent_time >= config.SPI_RESEND_INTERVAL):
                            spi_ctrl.send(byte_arr)
                            last_sent_gesture = best_label
                            last_sent_time = now
                            print(f"[{time.strftime('%H:%M:%S')}] [SPI {spi_ctrl.mode_tag}] User: {best_owner} | So: {best_label} | HEX: {hex_str} | Bytes: {spi_hex} ({best_prob:.0f}%)")
                        spi_status_text = f"SPI OUT ({spi_ctrl.mode_tag}): DA GUI So {best_label} -> {spi_hex} [{best_owner.split()[-1]}]"
                        spi_status_color = (0, 255, 0)
                    else:
                        spi_status_text = f"SPI OUT: Dang giu on dinh So {best_label} ({pending_count}/{config.STABLE_FRAMES_REQUIRED})..."
                        spi_status_color = (0, 200, 255)
            else:
                pending_gesture = None
                pending_count = 0
                last_sent_gesture = None
                if any_valid_present:
                    spi_status_text = "SPI OUT: Cho cu chi hop le..."
                    spi_status_color = (180, 180, 180)
                else:
                    spi_status_text = "SPI OUT: [DA KHOA]"
                    spi_status_color = (0, 0, 255)

            # 7. Vẽ khung hiển thị 3 dòng + FPS & trạng thái Pose
            cv2.rectangle(frame, (15, 15), (945, 122), (20, 20, 20), -1)
            cv2.putText(frame, f"NHOM 19 - {top_status}", (25, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, top_color, 2)
            cv2.putText(frame, gesture_text, (25, 76),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, gesture_color, 2)
            cv2.putText(frame, spi_status_text, (25, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, spi_status_color, 2)

            pose_tag = "POSE:ON" if pose_hand_mgr.use_pose else "POSE:OFF"
            cv2.putText(frame, f"FPS: {fps_smooth:.1f} | {pose_tag}", (745, 43),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 220, 0), 2)

            cv2.imshow("Nhom 19 - AI + Anti-Spoofing (10 Diem)", frame)
    finally:
        spi_ctrl.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
