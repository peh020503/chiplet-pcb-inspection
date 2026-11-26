import cv2
import argparse
from pathlib import Path
import time

def open_camera(cam_id=1, width=1600, height=1200, exposure=-6):
    # Windows에서는 DSHOW가 USB 카메라에 안정적인 경우가 많음
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"[ERROR] camera {cam_id} open failed")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # 수동 노출. 카메라에 따라 안 먹을 수도 있음.
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        time.sleep(0.1)
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    except Exception:
        pass

    time.sleep(0.5)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_exp = cap.get(cv2.CAP_PROP_EXPOSURE)

    print("--------------------------------")
    print(f"CAM ID       : {cam_id}")
    print(f"REQUEST SIZE : {width} x {height}")
    print(f"ACTUAL SIZE  : {actual_w} x {actual_h}")
    print(f"EXPOSURE     : {actual_exp}")
    print("--------------------------------")

    # 초기 버퍼 비우기
    for _ in range(10):
        cap.grab()
        time.sleep(0.03)

    return cap

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True, help="board name, e.g. A or B")
    parser.add_argument("--quad", required=True, help="quadrant name, e.g. Q1 Q2 Q3 Q4")
    parser.add_argument("--cam", type=int, default=1)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1200)
    parser.add_argument("--exposure", type=float, default=-6)
    parser.add_argument("--out", default="map_dataset/raw_capture")
    args = parser.parse_args()

    board = str(args.board).upper()
    quad = str(args.quad).upper()

    out_dir = Path(args.out) / f"board{board}" / quad
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_camera(args.cam, args.width, args.height, args.exposure)
    if cap is None:
        return

    count = 1
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] frame read failed")
            continue

        preview = frame.copy()

        text1 = f"BOARD {board} / {quad}"
        text2 = "S: save | Q: quit | R: reset count"
        text3 = f"next file: board{board}_{quad}_{count:03d}.png"

        cv2.rectangle(preview, (0, 0), (preview.shape[1], 105), (0, 0, 0), -1)
        cv2.putText(preview, text1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(preview, text2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(preview, text3, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 255, 180), 2)

        # 화면에 맞게 축소 표시
        h, w = preview.shape[:2]
        max_w, max_h = 1280, 900
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            show = cv2.resize(preview, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            show = preview

        cv2.imshow("PCB Dataset Capture", show)
        key = cv2.waitKey(1) & 0xFF

        if key in [ord("q"), ord("Q"), 27]:
            break

        elif key in [ord("s"), ord("S"), 13]:
            filename = f"board{board}_{quad}_{count:03d}.png"
            save_path = out_dir / filename

            # 화면 글씨 없는 원본 frame 저장
            cv2.imwrite(str(save_path), frame)
            print(f"[SAVED] {save_path}")

            count += 1

        elif key in [ord("r"), ord("R")]:
            count = 1
            print("[INFO] count reset")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
