import cv2
import argparse
from pathlib import Path
import time
import serial
import numpy as np

PORT = "COM3"
BAUD = 115200

CAM_ID = 1

# 기본 촬영 해상도: 8MP
DEFAULT_WIDTH = 3264
DEFAULT_HEIGHT = 2448

# 조명 밝기
LIGHT_POWER = 1000
LIGHT_MIN = 100
LIGHT_MAX = 2000
LIGHT_STEP = 100

# 카메라 노출
CAM_EXPOSURE = -4

# 현재 UI에서 좌우 반전했던 기준 반영
MOTOR_X_SIGN = -1
MOTOR_Y_SIGN = 1
SWAP_LEFT_RIGHT = True

JOG_FEEDRATE = 300
JOG_FEEDRATE_FAST = 700
STEP_SIZE = 0.2
STEP_PRESETS = [0.05, 0.2, 1.0, 3.0]

ser = None
light_on = False
cap_global = None

calib_loaded = False
calib_mtx = None
calib_dist = None
calib_map1 = None
calib_map2 = None
calib_path_used = None


def find_npz_auto():
    candidates = list(Path(".").rglob("*.npz"))

    if not candidates:
        return None

    # camera_params, calib 이름 우선
    preferred = []
    for p in candidates:
        name = p.name.lower()
        full = str(p).lower()
        score = 0
        if "camera_params" in name:
            score += 100
        if "calib" in name or "calibration" in name:
            score += 50
        if "camera" in name:
            score += 30
        if "external" in full or "alignment" in full:
            score += 10
        preferred.append((score, p))

    preferred.sort(key=lambda x: x[0], reverse=True)
    return preferred[0][1]


def load_calibration(npz_arg, width, height):
    """
    npz에서 카메라 내부행렬/왜곡계수 불러와서 undistort map 생성.
    지원 key 예:
    - mtx, dist
    - camera_matrix, dist_coeffs
    - K, D
    """
    global calib_loaded, calib_mtx, calib_dist, calib_map1, calib_map2, calib_path_used

    if npz_arg is None or str(npz_arg).lower() == "none":
        print("[CALIB] npz 사용 안 함")
        return False

    if str(npz_arg).lower() == "auto":
        path = find_npz_auto()
    else:
        path = Path(npz_arg)

    if path is None or not Path(path).exists():
        print("[CALIB] npz 파일을 찾지 못함. 왜곡보정 없이 저장")
        return False

    path = Path(path)

    try:
        data = np.load(str(path))

        print("[CALIB] npz:", path)
        print("[CALIB] keys:", data.files)

        # matrix key 찾기
        mtx = None
        for key in ["mtx", "camera_matrix", "K", "cam_mtx", "intrinsic"]:
            if key in data.files:
                mtx = data[key]
                print("[CALIB] matrix key:", key)
                break

        # distortion key 찾기
        dist = None
        for key in ["dist", "dist_coeffs", "D", "distortion", "coeffs"]:
            if key in data.files:
                dist = data[key]
                print("[CALIB] dist key:", key)
                break

        if mtx is None or dist is None:
            print("[CALIB][WARN] mtx/dist key를 못 찾음. 왜곡보정 없이 저장")
            return False

        mtx = np.asarray(mtx, dtype=np.float64)
        dist = np.asarray(dist, dtype=np.float64)

        image_size = (int(width), int(height))

        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            mtx,
            dist,
            image_size,
            1,
            image_size
        )

        map1, map2 = cv2.initUndistortRectifyMap(
            mtx,
            dist,
            None,
            new_mtx,
            image_size,
            cv2.CV_16SC2
        )

        calib_mtx = mtx
        calib_dist = dist
        calib_map1 = map1
        calib_map2 = map2
        calib_path_used = path
        calib_loaded = True

        print("[CALIB] undistort ON")
        print("[CALIB] image size:", image_size)
        print("[CALIB] roi:", roi)

        return True

    except Exception as e:
        print("[CALIB][ERROR]", e)
        calib_loaded = False
        return False


def undistort_frame(frame):
    if not calib_loaded or calib_map1 is None or calib_map2 is None:
        return frame

    try:
        return cv2.remap(frame, calib_map1, calib_map2, cv2.INTER_LINEAR)
    except Exception as e:
        print("[CALIB][ERROR] remap 실패:", e)
        return frame


def connect_grbl(port=PORT, baud=BAUD):
    global ser

    try:
        ser = serial.Serial(port, baud, timeout=0.2)
        print("GRBL 부팅 대기 4초...")
        time.sleep(4)

        ser.reset_input_buffer()
        ser.write(b"\r\n\r\n")
        time.sleep(1)

        print("[GRBL] 연결 성공:", port)
        return ser

    except Exception as e:
        print("[GRBL] 연결 실패:", e)
        ser = None
        return None


def send_raw(cmd, show=False):
    global ser

    if ser is None:
        return False

    try:
        if not cmd.endswith("\n"):
            cmd += "\n"

        if show:
            print("[CMD]", cmd.strip())

        ser.write(cmd.encode("ascii", errors="ignore"))
        ser.flush()
        return True

    except Exception as e:
        print("[GRBL] 명령 전송 실패:", e)
        return False


def send_cmd(cmd, wait=0.08, show=True):
    ok = send_raw(cmd, show=show)
    if ok and wait > 0:
        time.sleep(wait)
    return ok


def init_grbl():
    global light_on

    if ser is None:
        print("[GRBL] 연결 안 됨. 모터/조명 없이 카메라만 사용")
        return False

    send_cmd("$X", wait=0.3)
    send_cmd("G21", wait=0.05)
    send_cmd("G91", wait=0.05)

    send_cmd(f"M3 S{LIGHT_POWER}", wait=0.2)
    light_on = True

    send_cmd("M9", wait=0.05, show=False)

    print(f"[GRBL] 초기화 완료 / 조명 ON / S={LIGHT_POWER}")
    return True


def light_toggle():
    global light_on

    if ser is None:
        print("[LIGHT] GRBL 연결 안 됨")
        return

    if light_on:
        ok = send_cmd("M5", wait=0.1)
        if ok:
            light_on = False
            print("[LIGHT] OFF")
    else:
        ok = send_cmd(f"M3 S{LIGHT_POWER}", wait=0.1)
        if ok:
            light_on = True
            print(f"[LIGHT] ON / S={LIGHT_POWER}")


def light_up():
    global LIGHT_POWER, light_on

    LIGHT_POWER = min(LIGHT_MAX, LIGHT_POWER + LIGHT_STEP)
    print(f"[LIGHT] 밝기 증가: S={LIGHT_POWER}")

    if ser is not None:
        light_on = True
        send_cmd(f"M3 S{LIGHT_POWER}", wait=0.08)


def light_down():
    global LIGHT_POWER

    LIGHT_POWER = max(LIGHT_MIN, LIGHT_POWER - LIGHT_STEP)
    print(f"[LIGHT] 밝기 감소: S={LIGHT_POWER}")

    if ser is not None and light_on:
        send_cmd(f"M3 S{LIGHT_POWER}", wait=0.08)


def exposure_up():
    global CAM_EXPOSURE, cap_global

    CAM_EXPOSURE += 1
    if cap_global is not None:
        cap_global.set(cv2.CAP_PROP_EXPOSURE, CAM_EXPOSURE)
    print(f"[CAM] exposure 밝게: {CAM_EXPOSURE}")


def exposure_down():
    global CAM_EXPOSURE, cap_global

    CAM_EXPOSURE -= 1
    if cap_global is not None:
        cap_global.set(cv2.CAP_PROP_EXPOSURE, CAM_EXPOSURE)
    print(f"[CAM] exposure 어둡게: {CAM_EXPOSURE}")


def jog_stage(key, fast=False):
    global STEP_SIZE

    if ser is None:
        print("[JOG] GRBL 연결 안 됨")
        return

    step = STEP_SIZE * (5.0 if fast else 1.0)
    feed = JOG_FEEDRATE_FAST if fast else JOG_FEEDRATE

    dx_screen = 0.0
    dy_screen = 0.0

    k = key.lower()

    if k == "w":
        dy_screen = step
    elif k == "s":
        dy_screen = -step
    elif k == "a":
        dx_screen = -step
    elif k == "d":
        dx_screen = step
    else:
        return

    if SWAP_LEFT_RIGHT:
        dx_screen *= -1.0

    cmd_x = MOTOR_X_SIGN * dx_screen
    cmd_y = MOTOR_Y_SIGN * dy_screen

    cmd = f"G91\nG21\nG0 X{cmd_x:.4f} Y{cmd_y:.4f} F{feed}\nG90\n"
    ok = send_raw(cmd, show=False)

    if ok:
        print(
            f"[JOG] {key.upper()} "
            f"screen_dx={dx_screen:.3f}, screen_dy={dy_screen:.3f}, "
            f"cmdX={cmd_x:.3f}, cmdY={cmd_y:.3f}, step={STEP_SIZE:.3f}"
        )


def cycle_step():
    global STEP_SIZE

    current = STEP_SIZE
    next_val = STEP_PRESETS[0]

    for v in STEP_PRESETS:
        if current < v - 1e-9:
            next_val = v
            break
    else:
        next_val = STEP_PRESETS[0]

    STEP_SIZE = float(next_val)
    print(f"[STEP] STEP_SIZE = {STEP_SIZE:.3f} mm")


def increase_step():
    global STEP_SIZE
    STEP_SIZE = min(10.0, STEP_SIZE * 2.0)
    print(f"[STEP] STEP_SIZE = {STEP_SIZE:.3f} mm")


def decrease_step():
    global STEP_SIZE
    STEP_SIZE = max(0.001, STEP_SIZE / 2.0)
    print(f"[STEP] STEP_SIZE = {STEP_SIZE:.3f} mm")


def open_camera(cam_id=1, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, exposure=-4):
    global cap_global, CAM_EXPOSURE

    CAM_EXPOSURE = exposure

    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"[ERROR] camera {cam_id} open failed")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        time.sleep(0.1)
        cap.set(cv2.CAP_PROP_EXPOSURE, CAM_EXPOSURE)
    except Exception:
        pass

    cap_global = cap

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

    if actual_w != width or actual_h != height:
        print("[WARN] 요청 해상도와 실제 해상도가 다름. npz 해상도와 맞는지 확인 필요")

    for _ in range(10):
        cap.grab()
        time.sleep(0.02)

    return cap


def draw_info(frame, board, quad, count):
    preview = frame.copy()

    h, w = preview.shape[:2]

    cv2.rectangle(preview, (0, 0), (w, 170), (0, 0, 0), -1)

    cv2.putText(
        preview,
        f"BOARD {board} / {quad}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        preview,
        "C/Enter: SAVE | Q/ESC: QUIT | O/P: LIGHT | WASD: JOG | Shift+WASD: FAST",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        preview,
        f"next: board{board}_{quad}_{count:03d}.png | {w}x{h} | step={STEP_SIZE:.3f}mm | light={'ON' if light_on else 'OFF'} S={LIGHT_POWER} | exp={CAM_EXPOSURE}",
        (20, 108),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (180, 255, 180),
        2,
    )

    calib_text = "calib=ON" if calib_loaded else "calib=OFF"
    cv2.putText(
        preview,
        f"[/]: light down/up | Y/U: exposure down/up | +/-: step | J: preset | {calib_text}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 255),
        1,
    )

    return preview


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True, help="board name, e.g. A or B")
    parser.add_argument("--quad", required=True, help="quadrant name, e.g. Q1 Q2 Q3 Q4")
    parser.add_argument("--cam", type=int, default=CAM_ID)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--exposure", type=float, default=CAM_EXPOSURE)
    parser.add_argument("--out", default="map_dataset/raw_capture")
    parser.add_argument("--calib", default="auto", help="npz 경로. 기본 auto, 사용 안 하면 none")
    parser.add_argument("--save-raw", action="store_true", help="왜곡보정 없이 raw frame 저장")
    parser.add_argument("--no-grbl", action="store_true", help="카메라만 사용하고 GRBL 연결 안 함")
    args = parser.parse_args()

    board = str(args.board).upper()
    quad = str(args.quad).upper()

    out_dir = Path(args.out) / f"board{board}" / quad
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_grbl:
        connect_grbl()
        init_grbl()
    else:
        print("[INFO] --no-grbl 모드: 카메라만 사용")

    cap = open_camera(args.cam, args.width, args.height, args.exposure)
    if cap is None:
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not args.save_raw:
        load_calibration(args.calib, actual_w, actual_h)
    else:
        print("[CALIB] --save-raw 모드: 왜곡보정 없이 저장")

    count = 1

    print()
    print("============================================")
    print("촬영 조작키")
    print("C 또는 Enter : 사진 저장")
    print("Q 또는 ESC   : 종료")
    print("O 또는 P     : 조명 ON/OFF")
    print("W/A/S/D      : 모터 이동")
    print("Shift+WASD   : 빠른 이동")
    print("[ / ]        : 조명 밝기 감소/증가")
    print("Y / U        : 카메라 노출 감소/증가")
    print("+ / -        : step 증가/감소")
    print("J            : step preset 변경")
    print("저장 해상도  : 기본 3264 x 2448")
    print("왜곡보정     : 기본 npz auto 적용")
    print("============================================")
    print()

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("[WARN] frame read failed")
            continue

        if args.save_raw:
            save_frame = frame
        else:
            save_frame = undistort_frame(frame)

        preview = draw_info(save_frame, board, quad, count)

        h, w = preview.shape[:2]
        max_w, max_h = 1280, 900
        scale = min(max_w / w, max_h / h, 1.0)

        if scale < 1.0:
            show = cv2.resize(
                preview,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            show = preview

        cv2.imshow("PCB Dataset Capture + GRBL + 3264 + NPZ", show)

        key_raw = cv2.waitKeyEx(1)
        if key_raw == -1:
            continue

        key = key_raw & 0xFF

        if key in [ord("q"), ord("Q"), 27]:
            break

        elif key in [ord("c"), ord("C"), 13]:
            filename = f"board{board}_{quad}_{count:03d}.png"
            save_path = out_dir / filename

            cv2.imwrite(str(save_path), save_frame)
            print(f"[SAVED] {save_path} / shape={save_frame.shape} / calib={'ON' if calib_loaded and not args.save_raw else 'OFF'}")
            count += 1

        elif key in [ord("o"), ord("O"), ord("p"), ord("P")]:
            light_toggle()

        elif key in [ord("]"), ord("}")]:
            light_up()

        elif key in [ord("["), ord("{")]:
            light_down()

        elif key in [ord("u"), ord("U")]:
            exposure_up()

        elif key in [ord("y"), ord("Y")]:
            exposure_down()

        elif key in [ord("w"), ord("a"), ord("s"), ord("d")]:
            jog_stage(chr(key), fast=False)

        elif key in [ord("W"), ord("A"), ord("S"), ord("D")]:
            jog_stage(chr(key), fast=True)

        elif key in [ord("+"), ord("=")]:
            increase_step()

        elif key in [ord("-"), ord("_")]:
            decrease_step()

        elif key in [ord("j"), ord("J")]:
            cycle_step()

    cap.release()
    cv2.destroyAllWindows()

    if ser is not None:
        try:
            send_cmd("M5", wait=0.1)
            print("[LIGHT] 종료 시 OFF")
        except Exception:
            pass

        try:
            ser.close()
            print("[GRBL] serial closed")
        except Exception:
            pass


if __name__ == "__main__":
    main()
