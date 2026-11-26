# core/04_camera.py
import cv2
import time
from . import _state
from . import config

def force_camera_exposure(camera, label=""):
    """V24 패치: 노출값을 강제 고정"""
    try:
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25) # 0.25 = Manual
        time.sleep(0.05)
        camera.set(cv2.CAP_PROP_EXPOSURE, config.START_EXPOSURE)
        time.sleep(0.05)
        # 윈도우 환경 CAP_DSHOW의 경우 노출 설정 적용을 위해 프레임 읽기가 필요할 수 있음
        for _ in range(3):
            camera.read()
    except Exception as e:
        print(f"[CAM] {label} Exposure setting failed: {e}")

def _try_open_camera(camera_id, backend, width, height):
    """V24: CAP_DSHOW 전용으로 열기 시도"""
    cap = cv2.VideoCapture(camera_id, backend)
    if not cap.isOpened():
        return None
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_REQUEST_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # 지연 방지

    time.sleep(0.5) # DSHOW 웜업 시간
    
    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        return None
        
    return cap

def open_camera_auto():
    """카메라 연결을 시도하고 성공 시 _state 갱신"""
    if _state.cap is not None:
        _state.cap.release()
        _state.cap = None

    print(f"[CAM] Try Open ID {config.CAM_ID} with CAP_DSHOW")
    cap = _try_open_camera(config.CAM_ID, cv2.CAP_DSHOW, _state.current_camera_w, _state.current_camera_h)
    
    if cap is not None:
        _state.cap = cap
        _state.active_camera_id = config.CAM_ID
        _state.active_camera_backend = cv2.CAP_DSHOW
        _state.active_camera_backend_name = "DSHOW"
        
        force_camera_exposure(cap, "INIT")
        print(f"[CAM] Opened ID {config.CAM_ID} ({_state.current_camera_w}x{_state.current_camera_h})")
        return True
    
    print("[CAM] Failed to open camera.")
    return False

def switch_camera_mode(mode):
    """LOW / FINE 모드 전환"""
    if mode not in ["LOW", "FINE"]:
        return False
        
    if _state.current_camera_mode == mode and _state.cap is not None:
        return True # 이미 해당 모드

    _state.current_camera_mode = mode
    if mode == "LOW":
        _state.current_camera_w = config.LOW_W
        _state.current_camera_h = config.LOW_H
        _state.USE_UNDISTORT = config.LOW_UNDISTORT_DEFAULT
    else:
        _state.current_camera_w = config.FINE_W
        _state.current_camera_h = config.FINE_H
        _state.USE_UNDISTORT = config.FINE_UNDISTORT_DEFAULT
        
    return open_camera_auto()

def get_fresh_frame(discard=2):
    """버퍼를 비우고 최신 프레임을 가져옴"""
    if _state.cap is None or not _state.cap.isOpened():
        return None
        
    # 버퍼에 쌓인 오래된 프레임 날리기
    for _ in range(discard):
        _state.cap.grab()
        
    ret, frame = _state.cap.read()
    if not ret:
        return None
        
    _state.last_raw_frame = frame.copy()
    _state.last_frame_shape = frame.shape
    return frame