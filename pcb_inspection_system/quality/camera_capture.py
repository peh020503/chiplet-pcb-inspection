from pathlib import Path
import time

import cv2
import numpy as np

from config import CALIBRATION_NPZ_PATH, CAPTURED_DIR
from engines.common import stamp
from quality.calibration import CameraCalibrator


# ─────────────────────────────────────────────────────────────
# Camera mode setting
# ─────────────────────────────────────────────────────────────
# 실시간 미리보기용 저해상도
PREVIEW_WIDTH = 1024
PREVIEW_HEIGHT = 768

# 촬영/판정용 고해상도
CAPTURE_WIDTH = 3264
CAPTURE_HEIGHT = 2448

# 최종 검사 입력 이미지 크기
INSPECTION_SIZE = 2048

# 고해상도 CAPTURE_WIDTH × CAPTURE_HEIGHT 기준 crop 좌표
# 기존 옛날 코드 기준값 유지
CROP_X = 980
CROP_Y = 650
CROP_W = 1250
CROP_H = 1250

# 고해상도 전환 후 버릴 프레임 수
WARMUP_FRAMES = 6

# 전체 고해상도 원본도 debug용으로 저장할지 여부
SAVE_FULL_DEBUG = True


class CameraCapture:
    """
    CameraCapture

    동작 구조:
    1. start()
       - 카메라를 PREVIEW_WIDTH × PREVIEW_HEIGHT로 연다.
       - 실시간 UI 미리보기는 저해상도 1024×768 기준으로 빠르게 표시한다.

    2. read()
       - 현재 preview frame을 읽어서 UI에 전달한다.

    3. save_frame()
       - 촬영/판정 순간에만 CAPTURE_WIDTH × CAPTURE_HEIGHT로 전환한다.
       - 고해상도 프레임을 캡처한다.
       - CROP_X, CROP_Y, CROP_W, CROP_H 기준으로 검사 영역만 crop한다.
       - crop 이미지를 INSPECTION_SIZE × INSPECTION_SIZE로 저장한다.
       - 저장 후 다시 preview 해상도로 복귀한다.

    주의:
    - quality_view.py에서 CameraCapture(1)로 호출하면 카메라 1번을 사용한다.
    - 이 파일의 __init__ 기본값은 0이어도, UI에서 1을 넘기면 1번 카메라가 열린다.
    """

    def __init__(self, camera_index=0, calibration_path=CALIBRATION_NPZ_PATH):
        self.camera_index = camera_index
        self.cap = None
        self.calibrator = CameraCalibrator(calibration_path)

        # U 키로 ON/OFF 가능
        self.undistort_enabled = self.calibrator.loaded

        self.last_actual_width = None
        self.last_actual_height = None
        self.current_mode = None

    @property
    def calibration_available(self):
        return self.calibrator.loaded

    # ─────────────────────────────────────────────────────────
    # Camera open / mode
    # ─────────────────────────────────────────────────────────
    def start(self):
        """
        카메라를 preview 모드로 시작한다.
        """
        if self.cap is None:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

            if not self.cap.isOpened():
                return False

            self._set_camera_mode(PREVIEW_WIDTH, PREVIEW_HEIGHT, fps=30, mode_name="PREVIEW")

        return self.cap.isOpened()

    def _set_camera_mode(self, width, height, fps=15, mode_name=""):
        """
        카메라 해상도/프레임레이트 설정.
        """
        if self.cap is None:
            return False

        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, int(fps))

        # 드라이버 적용 대기
        time.sleep(0.15)

        self.last_actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.last_actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.current_mode = mode_name

        print(f"[CAMERA] index={self.camera_index} mode={mode_name}")
        print(f"[CAMERA] request={width}x{height} fps={fps}")
        print(f"[CAMERA] actual={self.last_actual_width}x{self.last_actual_height}")
        print(f"[CAMERA] opened={self.cap.isOpened()}")

        return self.cap.isOpened()

    def set_preview_mode(self):
        """
        preview 해상도 1024×768로 복귀.
        """
        return self._set_camera_mode(
            PREVIEW_WIDTH,
            PREVIEW_HEIGHT,
            fps=30,
            mode_name="PREVIEW",
        )

    def set_capture_mode(self):
        """
        capture 해상도 3264×2448로 전환.
        """
        return self._set_camera_mode(
            CAPTURE_WIDTH,
            CAPTURE_HEIGHT,
            fps=15,
            mode_name="CAPTURE",
        )

    # ─────────────────────────────────────────────────────────
    # Read / process
    # ─────────────────────────────────────────────────────────
    def read_raw(self):
        if self.cap is None:
            return False, None
        return self.cap.read()

    def process_frame(self, frame):
        """
        왜곡보정 적용.
        calibration이 프레임 크기와 맞지 않거나 오류가 나면 원본 frame 반환.
        """
        if frame is None:
            return frame

        if self.undistort_enabled and self.calibration_available:
            try:
                return self.calibrator.undistort(frame)
            except Exception as exc:
                print(f"[CAMERA][WARN] undistort failed, use raw frame: {exc}")
                return frame

        return frame

    def read(self):
        """
        UI preview용 frame 읽기.
        """
        ok, frame = self.read_raw()
        if not ok:
            return ok, frame

        self.last_actual_height, self.last_actual_width = frame.shape[:2]
        return True, self.process_frame(frame)

    def toggle_undistort(self):
        self.undistort_enabled = not self.undistort_enabled
        return self.undistort_enabled

    # ─────────────────────────────────────────────────────────
    # Capture / save
    # ─────────────────────────────────────────────────────────
    def _flush_frames(self, n=WARMUP_FRAMES):
        """
        해상도 전환 후 이전 버퍼 프레임 제거.
        """
        if self.cap is None:
            return

        for _ in range(int(n)):
            self.cap.read()
            time.sleep(0.03)

    def capture_high_res_frame(self):
        """
        촬영 순간 고해상도 frame을 캡처한다.
        실패하면 None 반환.
        """
        if self.cap is None:
            return None

        # capture 모드로 전환
        self.set_capture_mode()

        # 전환 직후 버퍼 안정화
        self._flush_frames(WARMUP_FRAMES)

        ok, frame = self.cap.read()

        if not ok or frame is None:
            print("[CAMERA][WARN] high-res capture failed")
            return None

        self.last_actual_height, self.last_actual_width = frame.shape[:2]

        print(f"[CAMERA] captured high-res frame: {self.last_actual_width}x{self.last_actual_height}")

        return self.process_frame(frame)

    def crop_inspection_region(self, frame):
        """
        고해상도 frame에서 검사 영역만 crop 후 INSPECTION_SIZE 정사각형으로 resize.

        CROP_X/Y/W/H는 CAPTURE_WIDTH × CAPTURE_HEIGHT 기준값이다.
        실제 카메라가 3264×2448로 잡히지 않았을 경우를 대비해 비율 보정한다.
        """
        if frame is None:
            raise RuntimeError("crop_inspection_region: frame is None")

        h, w = frame.shape[:2]

        sx = w / float(CAPTURE_WIDTH)
        sy = h / float(CAPTURE_HEIGHT)

        x0 = int(CROP_X * sx)
        y0 = int(CROP_Y * sy)
        cw = int(CROP_W * sx)
        ch = int(CROP_H * sy)

        x0 = max(0, min(w - 1, x0))
        y0 = max(0, min(h - 1, y0))
        x1 = max(x0 + 1, min(w, x0 + max(1, cw)))
        y1 = max(y0 + 1, min(h, y0 + max(1, ch)))

        crop = frame[y0:y1, x0:x1].copy()

        if crop.size == 0:
            raise RuntimeError(
                f"crop failed: frame={w}x{h}, crop=({x0},{y0},{x1},{y1})"
            )

        if crop.shape[0] != INSPECTION_SIZE or crop.shape[1] != INSPECTION_SIZE:
            crop = cv2.resize(
                crop,
                (INSPECTION_SIZE, INSPECTION_SIZE),
                interpolation=cv2.INTER_AREA,
            )

        return crop

    def save_image(self, path, image):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError(f"image encode failed: {path}")

        buf.tofile(str(path))
        return path

    def save_frame(self, frame=None):
        """
        검사 이미지 저장.

        quality_view.py에서 save_frame(self.current_camera_frame) 형태로 호출해도,
        가능하면 현재 preview frame이 아니라 고해상도 frame을 새로 캡처해서 저장한다.

        고해상도 캡처 실패 시 fallback:
        - 전달받은 frame이 있으면 그 frame을 기준으로 crop/resize 저장
        """
        CAPTURED_DIR.mkdir(parents=True, exist_ok=True)

        high_frame = None

        try:
            high_frame = self.capture_high_res_frame()
        finally:
            # 촬영 성공/실패와 상관없이 preview로 복귀
            try:
                self.set_preview_mode()
                self._flush_frames(2)
            except Exception as exc:
                print(f"[CAMERA][WARN] preview restore failed: {exc}")

        if high_frame is None:
            if frame is None:
                raise RuntimeError("high-res capture failed and fallback frame is None")
            print("[CAMERA][WARN] use fallback preview frame for save")
            full_frame = self.process_frame(frame.copy())
        else:
            full_frame = high_frame.copy()

        crop = self.crop_inspection_region(full_frame)

        t = stamp()
        suffix = "undistorted" if self.undistort_enabled and self.calibration_available else "raw"

        crop_path = CAPTURED_DIR / f"capture_inspection_{suffix}_{t}.png"
        self.save_image(crop_path, crop)

        if SAVE_FULL_DEBUG:
            full_path = CAPTURED_DIR / f"capture_full_{suffix}_{t}.png"
            self.save_image(full_path, full_frame)

        print(f"[CAMERA] saved inspection crop: {crop_path}")

        return Path(crop_path)

    # ─────────────────────────────────────────────────────────
    # Close
    # ─────────────────────────────────────────────────────────
    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.current_mode = None

    def stop(self):
        self.release()
