# core/10_render.py
import cv2
import numpy as np
from . import _state
from . import config

def draw_all_marker_overlays(frame):
    """현재 슬롯의 타겟, 십자선, 탐색 반경 등을 그림"""
    h, w = frame.shape[:2]
    
    # 1. 화면 중앙 십자선
    cv2.line(frame, (w//2, 0), (w//2, h), (50, 50, 50), 1)
    cv2.line(frame, (0, h//2), (w, h//2), (50, 50, 50), 1)
    
    # 2. 티칭 드래그 박스
    if _state.dragging and _state.drag_start and _state.drag_end:
        x1, y1 = _state.drag_start
        x2, y2 = _state.drag_end
        color = (255, 100, 100) if _state.teach_mode == "TARGET" else (100, 255, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, _state.teach_mode or "DRAG", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 3. OHP Target 표시
    from . import detect as detect
    t_info = detect.get_scaled_target(_state.current_slot, w, h)
    if t_info:
        tx, ty, left, top, right, bottom = t_info
        cv2.rectangle(frame, (left, top), (right, bottom), (200, 200, 0), 2)
        cv2.drawMarker(frame, (tx, ty), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(frame, f"T{_state.current_slot}", (right+5, top+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)
        
    # 4. 검출된 PCB Cross 표시
    if _state.last_detect and _state.last_detect.found:
        cx, cy = int(_state.last_detect.cx), int(_state.last_detect.cy)
        cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 25, 2)
        cv2.putText(frame, f"S:{_state.last_detect.score:.2f}", (cx+15, cy-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

def draw_input_overlays(frame):
    h, w = frame.shape[:2]
    if _state.coord_input_mode:
        cv2.rectangle(frame, (w//2 - 200, h//2 - 40), (w//2 + 200, h//2 + 40), (0,0,0), -1)
        cv2.rectangle(frame, (w//2 - 200, h//2 - 40), (w//2 + 200, h//2 + 40), (255,255,255), 2)
        cv2.putText(frame, f"X,Y: {_state.coord_input_buffer}_", (w//2 - 180, h//2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)

def draw_right_panel(frame):
    """우측 컨트롤 패널 렌더링 (config.SHOW_RIGHT_PANEL = True 일 때만)"""
    h, w = frame.shape[:2]
    panel_w = config.RIGHT_PANEL_W
    if w < panel_w + 500: return frame # 화면이 너무 작으면 생략
    
    # 패널 영역 어둡게
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    x_base = w - panel_w + 20
    y = 40
    cv2.putText(frame, "ALIGNMENT CONTROL (V24)", (x_base, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    y += 40
    cv2.putText(frame, f"STAGE X : {_state.current_x:+.3f} mm", (x_base, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    y += 30
    cv2.putText(frame, f"STAGE Y : {_state.current_y:+.3f} mm", (x_base, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    y += 40
    cv2.putText(frame, f"STATUS : {_state.status_text}", (x_base, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return frame

def render_main_display(frame):
    """모든 그리기 로직을 통합하여 최종 프레임 반환"""
    out = frame.copy()
    
    if config.SHOW_ALL_MARKER_OVERLAY:
        draw_all_marker_overlays(out)
        
    draw_input_overlays(out)
    
    if config.SHOW_RIGHT_PANEL:
        out = draw_right_panel(out)
        
    # 하단 상태 바 (간략)
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h-30), (w, h), (0,0,0), -1)
    info = f"CAM: {_state.current_camera_mode} | SLOT: {_state.current_slot} | STEP: {_state.STEP_SIZE}mm | Q: {_state.current_quadrant}"
    cv2.putText(out, info, (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    
    return out