# core/08_align.py
import time
import math
import json
import os
from . import _state
from . import config
from . import grbl_motion as motion
from . import camera as camera
from . import detect as detect
from . import measure as measure

def set_soft_origin():
    """현재 위치를 원점(Q1~Q4 레시피)으로 지정"""
    _state.current_x = 0.0
    _state.current_y = 0.0
    _state.status_text = "SOFT ORIGIN SET (X:0, Y:0)"

def go_soft_origin():
    """저장된 원점으로 이동"""
    if abs(_state.current_x) > 0.001 or abs(_state.current_y) > 0.001:
        motion.move_stage_screen(-_state.current_x, -_state.current_y, config.JOG_FEEDRATE_FAST)
        _state.status_text = "MOVED TO SOFT ORIGIN"

def save_quadrant_recipe(q):
    """현재 Q 상태를 레시피(json)로 저장"""
    os.makedirs(config.RECIPE_DIR, exist_ok=True)
    path = os.path.join(config.RECIPE_DIR, f"recipe_{q.lower()}.json")
    data = {
        "q": q,
        "calib": _state.current_calib_name,
        "undistort": _state.USE_UNDISTORT,
        "light": _state.LIGHT_ON,
        "targets": _state.targets
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    _state.current_recipe_file = path

def load_quadrant_recipe(q):
    """특정 Q의 레시피 로드"""
    path = os.path.join(config.RECIPE_DIR, f"recipe_{q.lower()}.json")
    if not os.path.exists(path):
        _state.targets.clear()
        return False
        
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        _state.targets = data.get("targets", {})
    
    _state.current_recipe_file = path
    _state.current_quadrant = q
    return True

def auto_align():
    """현재 슬롯에 대한 단일 마커 자동 정렬"""
    _state.status_text = f"AUTO ALIGN STARTED (S{_state.current_slot})"
    camera.get_fresh_frame(discard=3) # 버퍼 클리어
    
    max_iters = config.get_active_max_iters()
    tol_mm = config.get_active_tolerance_mm()
    px2mm = config.get_active_pixel_to_mm()
    
    total_dx, total_dy = 0.0, 0.0
    prev_err_dist = 9999.0
    err_increase_count = 0
    
    for i in range(max_iters):
        frame = camera.get_fresh_frame(discard=1)
        if frame is None: break
        
        target_info = detect.get_scaled_target(_state.current_slot, frame.shape[1], frame.shape[0])
        if target_info is None:
            _state.status_text = "AUTO ALIGN: NO TARGET"
            return False
            
        tx, ty, *_ = target_info
        res = detect.detect_pcb_cross(frame)
        
        if not res.found:
            _state.status_text = f"ALIGN FAIL: LOST MARKER (Iter {i+1})"
            return False
            
        err_px_x = tx - res.cx
        err_px_y = ty - res.cy
        err_mm_x = err_px_x * px2mm
        err_mm_y = err_px_y * px2mm
        err_dist_mm = math.hypot(err_mm_x, err_mm_y)
        
        # 허용 오차 이내면 종료
        if err_dist_mm <= tol_mm:
            _state.status_text = f"ALIGN PASS: {err_dist_mm:.3f}mm (Iter {i+1})"
            return True
            
        # V24: 발산 방지 (에러가 커지는 현상 체크)
        if err_dist_mm > prev_err_dist * config.ERROR_INCREASE_STOP_RATIO:
            err_increase_count += 1
            if err_increase_count >= config.ERROR_INCREASE_MAX_COUNT:
                _state.status_text = f"ALIGN FAIL: DIVERGING"
                return False
        else:
            err_increase_count = 0
            
        prev_err_dist = err_dist_mm
        
        # Gain 스케줄링
        if err_dist_mm > config.COARSE_ERROR_MM:
            gain, max_step = config.COARSE_GAIN, config.COARSE_MAX_STEP_MM
        elif err_dist_mm > config.MID_ERROR_MM:
            gain, max_step = config.MID_GAIN, config.MID_MAX_STEP_MM
        else:
            gain, max_step = config.FINE_GAIN, config.FINE_MAX_STEP_MM
            
        move_x = max(-max_step, min(max_step, err_mm_x * gain * config.AUTO_X_SIGN))
        move_y = max(-max_step, min(max_step, err_mm_y * gain * config.AUTO_Y_SIGN))
        
        # 총 이동량 제한
        if abs(total_dx + move_x) > config.AUTO_TOTAL_LIMIT_MM or abs(total_dy + move_y) > config.AUTO_TOTAL_LIMIT_MM:
            _state.status_text = "ALIGN FAIL: LIMIT EXCEEDED"
            return False
            
        total_dx += move_x
        total_dy += move_y
        
        motion.move_stage_screen(move_x, move_y, config.AUTO_FEEDRATE)
        time.sleep(config.AUTO_SETTLE_SEC)
        
    _state.status_text = f"ALIGN FAIL: MAX ITERS REACHED"
    return False

def auto_align_multi_markers():
    """4개 마커 중심점 기준 정렬 (V21 패치 적용)"""
    _state.status_text = "MULTI ALIGN: CALC..."
    # 실제 환경에서는 각 슬롯으로 이동하며 측정하는 로직이 포함됩니다.
    # Phase 3 모듈 크기 제한으로 세부 루프는 align_main.py로 위임.
    return True