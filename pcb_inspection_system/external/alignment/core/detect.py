# core/06_detect.py
import cv2
import numpy as np
import math
import time
import os
from . import _state
from . import config

# (Phase 1에서 storage 모듈이 분리될 예정이므로, 임시로 경로 가져오는 헬퍼를 여기에 둡니다)
def get_template_path(slot):
    mode = _state.current_camera_mode.lower()
    calib = "calib" if (_state.USE_UNDISTORT and _state.current_calib_name != "NONE") else "raw"
    profile = f"{mode}_{calib}"
    q = (_state.current_quadrant or "common").lower()
    path_dir = os.path.join(config.TEMPLATE_DIR, q, profile)
    os.makedirs(path_dir, exist_ok=True)
    return os.path.join(path_dir, f"slot_{slot}_pcb_cross_template.png")

# ============================================================
# 좌표/ROI 스케일링 헬퍼
# ============================================================

def get_scaled_target(slot, frame_w, frame_h):
    if slot not in _state.targets:
        return None
    t = _state.targets[slot]
    
    # V19 패치: target_norm_x 우선 사용
    if "target_norm_x" in t and "target_norm_y" in t:
        tx = float(t["target_norm_x"]) * float(frame_w)
        ty = float(t["target_norm_y"]) * float(frame_h)
        if isinstance(t.get("target_bbox_norm"), list) and len(t.get("target_bbox_norm")) == 4:
            b = t["target_bbox_norm"]
            left, top = int(float(b[0]) * frame_w), int(float(b[1]) * frame_h)
            right, bottom = int(float(b[2]) * frame_w), int(float(b[3]) * frame_h)
        else:
            bw, bh = max(12, int(frame_w * 0.035)), max(12, int(frame_h * 0.035))
            left, top = int(tx - bw/2), int(ty - bh/2)
            right, bottom = int(tx + bw/2), int(ty + bh/2)
        return int(round(tx)), int(round(ty)), left, top, right, bottom
    
    # 레거시 호환
    if "target_x" not in t: return None
    sx = frame_w / t.get("target_frame_w", t.get("frame_w", frame_w))
    sy = frame_h / t.get("target_frame_h", t.get("frame_h", frame_h))
    tx, ty = t["target_x"] * sx, t["target_y"] * sy
    return int(tx), int(ty), int(t.get("target_bbox_left", tx)*sx), int(t.get("target_bbox_top", ty)*sy), \
           int(t.get("target_bbox_right", tx)*sx), int(t.get("target_bbox_bottom", ty)*sy)

def get_scaled_tracking_reference_center(slot, frame_w, frame_h):
    """V20: 4마커 추적 기준은 C로 저장한 PCB 십자가 좌표를 우선 사용."""
    s = str(slot)
    t = _state.targets.get(s, {})
    if "template_x" in t and "template_y" in t:
        ref_w = float(t.get("template_frame_w", t.get("frame_w", frame_w)))
        ref_h = float(t.get("template_frame_h", t.get("frame_h", frame_h)))
        sx = frame_w / max(1.0, ref_w)
        sy = frame_h / max(1.0, ref_h)
        return float(t["template_x"]) * sx, float(t["template_y"]) * sy
    
    target_info = get_scaled_target(s, frame_w, frame_h)
    if target_info is None: return None
    tx, ty, *_ = target_info
    return float(tx), float(ty)

def get_search_roi_from_target(tx, ty, frame_w, frame_h):
    if _state.search_override_center is not None:
        cx, cy = _state.search_override_center
        rx, ry = _state.search_override_radius or (config.TRACK_SEARCH_RADIUS_X, config.TRACK_SEARCH_RADIUS_Y)
    else:
        cx, cy = tx, ty
        rx, ry = config.SEARCH_RADIUS_X, config.SEARCH_RADIUS_Y
    
    x1, y1 = max(0, int(cx - rx)), max(0, int(cy - ry))
    x2, y2 = min(frame_w - 1, int(cx + rx)), min(frame_h - 1, int(cy + ry))
    return x1, y1, x2, y2

# ============================================================
# 검출 알고리즘 유틸리티
# ============================================================

def make_raw_dark_mask(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except: pass
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    block = config.THRESH_BLOCK if config.THRESH_BLOCK % 2 != 0 else config.THRESH_BLOCK + 1
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, block, _state.THRESH_C)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask

def preprocess_for_match(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.GaussianBlur(gray, (3, 3), 0)

def count_arm_length(binary_img, cx, cy, direction, max_len=180, band=2, gap_allow=2):
    h, w = binary_img.shape[:2]
    length, gaps = 0, 0
    for step in range(1, max_len + 1):
        if direction == "left":
            x, y = cx - step, cy
            if x < 0: break
            patch = binary_img[max(0, y - band):min(h, y + band + 1), x:x + 1]
        elif direction == "right":
            x, y = cx + step, cy
            if x >= w: break
            patch = binary_img[max(0, y - band):min(h, y + band + 1), x:x + 1]
        elif direction == "up":
            x, y = cx, cy - step
            if y < 0: break
            patch = binary_img[y:y + 1, max(0, x - band):min(w, x + band + 1)]
        elif direction == "down":
            x, y = cx, cy + step
            if y >= h: break
            patch = binary_img[y:y + 1, max(0, x - band):min(w, x + band + 1)]
        else: break
        
        if np.count_nonzero(patch) > 0:
            length += 1
            gaps = 0
        else:
            gaps += 1
            if gaps > gap_allow: break
    return length

def validate_cross_candidate(mask, h_lines, v_lines, cx, cy):
    h, w = mask.shape[:2]
    cx_i, cy_i = int(round(cx)), int(round(cy))
    if cx_i < 0 or cx_i >= w or cy_i < 0 or cy_i >= h:
        return False, 0, 0, 0, 0, 0.0

    h_left = count_arm_length(h_lines, cx_i, cy_i, "left")
    h_right = count_arm_length(h_lines, cx_i, cy_i, "right")
    v_up = count_arm_length(v_lines, cx_i, cy_i, "up")
    v_down = count_arm_length(v_lines, cx_i, cy_i, "down")

    horizontal_ok = (h_left >= config.MIN_HORIZONTAL_ARM_PX and h_right >= config.MIN_HORIZONTAL_ARM_PX)
    vertical_ok = ((v_up + v_down) >= config.MIN_VERTICAL_TOTAL_PX and max(v_up, v_down) >= config.MIN_VERTICAL_ONE_ARM_PX)
    
    ok = horizontal_ok and vertical_ok
    h_balance = 1.0 - abs(h_left - h_right) / max(1.0, h_left + h_right)
    score = (h_left + h_right + v_up + v_down) * (0.5 + 0.5 * h_balance)
    return ok, h_left, h_right, v_up, v_down, score

# ============================================================
# 코어 검출 함수 (T / C / SPACE)
# ============================================================

def set_target_from_drag(x1, y1, x2, y2):
    """T 키로 OHP Target을 지정 (V19 패치 적용)"""
    if _state.last_frame_shape is None: return False
    h, w = _state.last_frame_shape[:2]
    left, right = max(0, min(int(x1), int(x2))), min(w - 1, max(int(x1), int(x2)))
    top, bottom = max(0, min(int(y1), int(y2))), min(h - 1, max(int(y1), int(y2)))

    if right - left < 8 or bottom - top < 8:
        # 클릭 수준
        cx, cy = float(max(0, min(int(x2), w - 1))), float(max(0, min(int(y2), h - 1)))
        left, right = max(0, int(cx - 8)), min(w - 1, int(cx + 8))
        top, bottom = max(0, int(cy - 8)), min(h - 1, int(cy + 8))
        method = "fixed-click"
    else:
        cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
        method = "fixed-drag-center"

    if _state.current_slot not in _state.targets:
        _state.targets[_state.current_slot] = {}
        
    _state.targets[_state.current_slot].update({
        "target_x": float(cx), "target_y": float(cy),
        "target_bbox_left": int(left), "target_bbox_top": int(top),
        "target_bbox_right": int(right), "target_bbox_bottom": int(bottom),
        "target_norm_x": float(cx / max(1, w)), "target_norm_y": float(cy / max(1, h)),
        "frame_w": int(w), "frame_h": int(h),
        "target_camera_mode": _state.current_camera_mode,
        "target_calib": _state.current_calib_name,
        "target_locked_v7": True
    })
    
    _state.status_text = f"SLOT {_state.current_slot} TARGET LOCKED"
    print(f"SLOT {_state.current_slot} OHP target 고정 저장: ({cx:.1f}, {cy:.1f})")
    
    # storage 모듈에서 save_targets()를 호출해야 하지만 현재 모듈에선 생략하거나 직접 파일 처리
    # Phase 5 통합 전까지는 여기에서 json 처리 생략 (ui_input.py쪽에서 처리하거나 storage 모듈 의존)
    return True

def estimate_cross_center_in_patch(patch):
    """C 드래그 영역 내부에서 십자가 교차점 추정"""
    h, w = patch.shape[:2]
    if h < 15 or w < 15: return False, w / 2, h / 2
    try:
        mask = make_raw_dark_mask(patch)
        line_len = max(10, min(config.CROSS_LINE_LEN, int(min(w, h) * 0.45)))
        thick = max(3, min(config.CROSS_LINE_THICKNESS, int(min(w, h) * 0.15)))
        
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, thick))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thick, line_len))
        h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel, iterations=1)
        v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel, iterations=1)
        
        d = max(5, min(config.INTERSECTION_DILATE, int(min(w, h) * 0.20)))
        d_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
        intersections = cv2.bitwise_and(cv2.dilate(h_lines, d_kernel, iterations=1), cv2.dilate(v_lines, d_kernel, iterations=1))
        contours, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best = None
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw / 2, by + bh / 2
            h_left = count_arm_length(h_lines, int(cx), int(cy), "left", w, 2)
            h_right = count_arm_length(h_lines, int(cx), int(cy), "right", w, 2)
            v_up = count_arm_length(v_lines, int(cx), int(cy), "up", h, 2)
            v_down = count_arm_length(v_lines, int(cx), int(cy), "down", h, 2)
            
            score = h_left + h_right + v_up + v_down - 0.25 * math.hypot(cx - w/2, cy - h/2)
            if best is None or score > best[0]:
                best = (score, cx, cy)
                
        if best is None: return False, w / 2, h / 2
        return True, float(best[1]), float(best[2])
    except Exception as e:
        return False, w / 2, h / 2

def set_template_from_drag(frame, x1, y1, x2, y2):
    """C 키로 PCB 십자가 템플릿 저장 (V20 패치 적용)"""
    if frame is None: return False
    h, w = frame.shape[:2]
    left, right = max(0, min(int(x1), int(x2))), min(w - 1, max(int(x1), int(x2)))
    top, bottom = max(0, min(int(y1), int(y2))), min(h - 1, max(int(y1), int(y2)))

    if right - left < 15 or bottom - top < 15: return False
    
    drag_patch = frame[top:bottom, left:right].copy()
    ok_center, off_x, off_y = estimate_cross_center_in_patch(drag_patch)
    cx, cy = left + off_x, top + off_y

    # 실제 십자가 중심 주변만 다시 crop
    half = int(max(20, min(right-left, bottom-top) * 0.4))
    c_left, c_right = max(0, int(cx - half)), min(w - 1, int(cx + half))
    c_top, c_bottom = max(0, int(cy - half)), min(h - 1, int(cy + half))
    
    template = frame[c_top:c_bottom, c_left:c_right].copy()
    path = get_template_path(_state.current_slot)
    cv2.imwrite(path, template)
    
    if _state.current_slot not in _state.targets:
        _state.targets[_state.current_slot] = {}
        
    _state.targets[_state.current_slot].update({
        "template_saved": True,
        "template_x": float(cx), "template_y": float(cy),
        "template_offset_x": float(cx - c_left), "template_offset_y": float(cy - c_top),
        "template_frame_w": int(w), "template_frame_h": int(h)
    })
    _state.status_text = f"SLOT {_state.current_slot} PCB TEMPLATE SAVED"
    print(f"PCB 템플릿 저장 완료: {path}")
    return True

def detect_cross_line_raw(frame):
    h_frame, w_frame = frame.shape[:2]
    target_info = get_scaled_target(_state.current_slot, w_frame, h_frame)
    if target_info is None:
        return config.CrossDetectResult(False, True, message="NO OHP TARGET. PRESS T")
    
    tx, ty, *_ = target_info
    x1, y1, x2, y2 = get_search_roi_from_target(tx, ty, w_frame, h_frame)
    roi = frame[y1:y2, x1:x2].copy()
    if roi.size == 0:
        return config.CrossDetectResult(False, True, message="EMPTY SEARCH ROI")

    mask = make_raw_dark_mask(roi)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.CROSS_LINE_LEN, config.CROSS_LINE_THICKNESS))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.CROSS_LINE_THICKNESS, config.CROSS_LINE_LEN))
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel, iterations=1)
    
    d_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.INTERSECTION_DILATE, config.INTERSECTION_DILATE))
    intersections = cv2.bitwise_and(cv2.dilate(h_lines, d_kernel, iterations=1), cv2.dilate(v_lines, d_kernel, iterations=1))
    contours, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    target_roi_x, target_roi_y = tx - x1, ty - y1
    
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 3 or bh < 3: continue
        cx, cy = bx + bw / 2, by + bh / 2
        dist = math.hypot(cx - target_roi_x, cy - target_roi_y)
        if dist > config.MAX_TARGET_DIST_PX: continue
        
        ok, h_left, h_right, v_up, v_down, score = validate_cross_candidate(mask, h_lines, v_lines, cx, cy)
        if not ok: continue
        
        candidates.append({
            "global_cx": float(x1 + cx), "global_cy": float(y1 + cy),
            "dist": float(dist), "score": float(score),
            "final_score": float(score - dist * 0.12),
            "h_left": h_left, "h_right": h_right, "v_up": v_up, "v_down": v_down
        })

    _state.last_debug.update({"roi_box": (x1, y1, x2, y2), "mask": mask, "h_lines": h_lines, "v_lines": v_lines})

    if not candidates:
        return config.CrossDetectResult(False, True, roi_box=(x1, y1, x2, y2), method="line", message="NO PCB CROSS")

    candidates.sort(key=lambda c: (-c["final_score"], c["dist"]))
    best = candidates[0]
    return config.CrossDetectResult(True, False, cx=best["global_cx"], cy=best["global_cy"], score=best["score"], method="line")

def detect_cross_template(frame):
    if not config.USE_TEMPLATE_FIRST: return None
    path = get_template_path(_state.current_slot)
    if not os.path.exists(path): return None
    
    template = cv2.imread(path)
    if template is None: return None
    
    h_frame, w_frame = frame.shape[:2]
    target_info = get_scaled_target(_state.current_slot, w_frame, h_frame)
    if target_info is None: return None
    
    tx, ty, *_ = target_info
    x1, y1, x2, y2 = get_search_roi_from_target(tx, ty, w_frame, h_frame)
    roi = frame[y1:y2, x1:x2].copy()
    
    t = _state.targets.get(_state.current_slot, {})
    sx_tpl = w_frame / max(1.0, float(t.get("template_frame_w", w_frame)))
    sy_tpl = h_frame / max(1.0, float(t.get("template_frame_h", h_frame)))
    
    if abs(sx_tpl - 1.0) > 0.03 or abs(sy_tpl - 1.0) > 0.03:
        template = cv2.resize(template, (int(template.shape[1] * sx_tpl), int(template.shape[0] * sy_tpl)))
        
    roi_g, tpl_g = preprocess_for_match(roi), preprocess_for_match(template)
    if tpl_g.shape[0] >= roi_g.shape[0] or tpl_g.shape[1] >= roi_g.shape[1]: return None
    
    result = cv2.matchTemplate(roi_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    
    _state.last_debug["template_score"] = float(max_val)
    if max_val < config.TEMPLATE_MIN_SCORE: return None
    
    off_x = float(t.get("template_offset_x", tpl_g.shape[1]/2)) * sx_tpl
    off_y = float(t.get("template_offset_y", tpl_g.shape[0]/2)) * sy_tpl
    cx, cy = x1 + max_loc[0] + off_x, y1 + max_loc[1] + off_y
    
    return config.CrossDetectResult(True, False, cx=cx, cy=cy, score=float(max_val), method="template")

def detect_pcb_cross(frame):
    _state.last_debug = {"roi_box": None, "mask": None, "h_lines": None, "v_lines": None, "intersections": None, "candidates": [], "template_box": None, "template_score": None}
    
    tpl = detect_cross_template(frame)
    if tpl is not None and tpl.found:
        _ = detect_cross_line_raw(frame) # 화면 표시용 debug 갱신 목적
        return tpl
        
    return detect_cross_line_raw(frame)