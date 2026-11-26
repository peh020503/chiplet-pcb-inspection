# core/07_measure.py
import math
import csv
import os
import cv2
import datetime
from . import _state
from . import config
from . import camera as camera
from . import detect as detect

def append_measure_log(slot, p_cx, p_cy, t_cx, t_cy, score, method, h_left, h_right, v_up, v_down):
    """측정 결과를 CSV 파일에 누적 기록"""
    file_exists = os.path.exists(config.MEASURE_LOG_FILE)
    try:
        with open(config.MEASURE_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "Timestamp", "Quadrant", "Slot", "CameraMode", "CalibState", 
                    "Method", "Score", "Target_X", "Target_Y", 
                    "Detect_X", "Detect_Y", "Error_X", "Error_Y", "Error_Dist",
                    "H_Left", "H_Right", "V_Up", "V_Down"
                ])
            
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            q = _state.current_quadrant or "NONE"
            mode = _state.current_camera_mode
            calib = _state.current_calib_name
            
            err_x = p_cx - t_cx
            err_y = p_cy - t_cy
            err_dist = math.hypot(err_x, err_y)
            
            writer.writerow([
                now, q, slot, mode, calib, method, f"{score:.3f}",
                f"{t_cx:.1f}", f"{t_cy:.1f}", f"{p_cx:.1f}", f"{p_cy:.1f}",
                f"{err_x:.1f}", f"{err_y:.1f}", f"{err_dist:.1f}",
                h_left, h_right, v_up, v_down
            ])
    except Exception as e:
        print(f"[LOG] Failed to write measure log: {e}")

def compute_geometry_summary(results):
    """4개 마커의 결과를 취합하여 중심점, 회전, 잔류 오차를 계산 (V21 패치 적용)"""
    pts_target = []
    pts_found = []
    
    for slot, res in results.items():
        if res is None or not res.found: continue
        t_info = detect.get_scaled_target(str(slot), _state.current_camera_w, _state.current_camera_h)
        if t_info is not None:
            pts_target.append((t_info[0], t_info[1]))
            pts_found.append((res.cx, res.cy))
            
    if len(pts_found) < 2:
        return None
        
    t_cx = sum(p[0] for p in pts_target) / len(pts_target)
    t_cy = sum(p[1] for p in pts_target) / len(pts_target)
    f_cx = sum(p[0] for p in pts_found) / len(pts_found)
    f_cy = sum(p[1] for p in pts_found) / len(pts_found)
    
    angles = []
    for (tx, ty), (fx, fy) in zip(pts_target, pts_found):
        a_t = math.atan2(ty - t_cy, tx - t_cx)
        a_f = math.atan2(fy - f_cy, fx - f_cx)
        diff = math.degrees(a_f - a_t)
        if diff > 180: diff -= 360
        elif diff < -180: diff += 360
        angles.append(diff)
        
    avg_rot = sum(angles) / len(angles)
    rad_rot = math.radians(avg_rot)
    cos_r, sin_r = math.cos(rad_rot), math.sin(rad_rot)
    
    max_res_px = 0.0
    for (tx, ty), (fx, fy) in zip(pts_target, pts_found):
        dx, dy = fx - f_cx, fy - f_cy
        rx = dx * cos_r + dy * sin_r + f_cx
        ry = -dx * sin_r + dy * cos_r + f_cy
        res = math.hypot(rx - tx, ry - ty)
        max_res_px = max(max_res_px, res)
        
    px2mm = config.get_active_pixel_to_mm()
    max_res_mm = max_res_px * px2mm
    
    return {
        "count": len(pts_found),
        "t_cx": t_cx, "t_cy": t_cy,
        "f_cx": f_cx, "f_cy": f_cy,
        "avg_rot_deg": avg_rot,
        "max_res_px": max_res_px,
        "max_res_mm": max_res_mm,
        "shift_x_mm": (f_cx - t_cx) * px2mm,
        "shift_y_mm": (f_cy - t_cy) * px2mm
    }

def measure_current_slot():
    frame = camera.get_fresh_frame(discard=2)
    if frame is None:
        _state.status_text = "MEASURE FAIL: NO FRAME"
        return None
        
    res = detect.detect_pcb_cross(frame)
    if res.found:
        t_info = detect.get_scaled_target(_state.current_slot, frame.shape[1], frame.shape[0])
        if t_info:
            tx, ty, *_ = t_info
            append_measure_log(_state.current_slot, res.cx, res.cy, tx, ty, res.score, res.method, res.h_left, res.h_right, res.v_up, res.v_down)
            
            err_x = (res.cx - tx) * config.get_active_pixel_to_mm()
            err_y = (res.cy - ty) * config.get_active_pixel_to_mm()
            err_dist = math.hypot(err_x, err_y)
            
            _state.status_text = f"MEASURE S{_state.current_slot}: OK (Err: {err_dist:.3f}mm)"
            _state.last_measure_results = [(_state.current_slot, res)]
    else:
        _state.status_text = f"MEASURE S{_state.current_slot}: FAIL ({res.message})"
        
    return res

def cycle_jog_step():
    """키보드로 이동 스텝 사이즈 순환 변경"""
    idx = config.JOG_STEP_PRESETS.index(_state.STEP_SIZE) if _state.STEP_SIZE in config.JOG_STEP_PRESETS else -1
    idx = (idx + 1) % len(config.JOG_STEP_PRESETS)
    _state.STEP_SIZE = config.JOG_STEP_PRESETS[idx]
    _state.status_text = f"STEP SIZE: {_state.STEP_SIZE} mm"