# core/09_ui_input.py
import cv2
import time
from . import _state
from . import config
from . import grbl_motion as motion
from . import detect as detect
from . import align as align

def mouse_callback(event, x, y, flags, param):
    """OpenCV 윈도우 마우스 이벤트 처리"""
    if _state.display_scale != 1.0 and _state.display_scale > 0:
        x = int(x / _state.display_scale)
        y = int(y / _state.display_scale)

    if event == cv2.EVENT_LBUTTONDOWN:
        _state.dragging = True
        _state.drag_start = (x, y)
        _state.drag_end = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if _state.dragging:
            _state.drag_end = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        _state.dragging = False
        _state.drag_end = (x, y)
        
        # 1. 티칭 모드 처리 (T: Target, C: Template, B: Bump)
        if _state.teach_mode == "TARGET":
            detect.set_target_from_drag(_state.drag_start[0], _state.drag_start[1], x, y)
            _state.teach_mode = None
        elif _state.teach_mode == "TEMPLATE":
            detect.set_template_from_drag(_state.last_raw_frame, _state.drag_start[0], _state.drag_start[1], x, y)
            _state.teach_mode = None
        
        # 2. 클릭 이동 모드 처리
        elif _state.click_move_mode:
            if abs(_state.drag_start[0] - x) < 5 and abs(_state.drag_start[1] - y) < 5:
                if _state.last_frame_shape:
                    cx, cy = _state.last_frame_shape[1]/2, _state.last_frame_shape[0]/2
                    dx_px, dy_px = x - cx, y - cy
                    px2mm = config.get_active_pixel_to_mm()
                    dx_mm, dy_mm = dx_px * px2mm, dy_px * px2mm
                    
                    # 안전 제한
                    if abs(dx_mm) <= config.CLICK_MOVE_MAX_MM and abs(dy_mm) <= config.CLICK_MOVE_MAX_MM:
                        motion.move_stage_screen(dx_mm, dy_mm, config.JOG_FEEDRATE_FAST)
                        _state.status_text = f"CLICK MOVED: X {dx_mm:+.3f}, Y {dy_mm:+.3f}"
                        time.sleep(config.CLICK_MOVE_SETTLE_SEC)
            _state.click_move_mode = False

def start_coord_input_mode():
    _state.coord_input_mode = True
    _state.coord_input_buffer = ""
    _state.status_text = "INPUT COORD (X,Y) and Press ENTER"

def handle_coord_input_key(key):
    if key in (13, 10): # ENTER
        parse_coord_input(_state.coord_input_buffer)
        _state.coord_input_mode = False
    elif key == 27: # ESC
        _state.coord_input_mode = False
        _state.status_text = "COORD INPUT CANCELLED"
    elif key == 8: # BACKSPACE
        _state.coord_input_buffer = _state.coord_input_buffer[:-1]
    elif 32 <= key <= 126:
        _state.coord_input_buffer += chr(key)

def parse_coord_input(text):
    try:
        parts = text.replace(" ", "").split(",")
        if len(parts) == 2:
            tx, ty = float(parts[0]), float(parts[1])
            dx, dy = tx - _state.current_x, ty - _state.current_y
            if abs(dx) < config.COORD_MOVE_MAX_MM and abs(dy) < config.COORD_MOVE_MAX_MM:
                motion.move_stage_screen(dx, dy, config.JOG_FEEDRATE_FAST)
                _state.status_text = f"MOVED TO {tx}, {ty}"
            else:
                _state.status_text = "MOVE ERROR: OUT OF RANGE"
    except:
        _state.status_text = "COORD INPUT ERROR (Use Format: 1.5, -2.0)"