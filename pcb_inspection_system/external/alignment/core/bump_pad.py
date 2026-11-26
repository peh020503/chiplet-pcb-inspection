# core/11_bump_pad.py
import cv2
import numpy as np
from . import _state
from . import config

def start_bump_teach_mode():
    _state.teach_mode = "BUMP"
    _state.status_text = "DRAG BUMP ROI (3x3 Grid Area)"

def _v16_detect_pad_preview(crop):
    """V16 패치: 범프 패드 9개(3x3) 인식 로직"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # 흑백 반전 후 이진화 (패드가 밝게 보이도록)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pads = []
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 20 < area < 800: # 범프 크기 필터링
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                pads.append((cx, cy, cnt))
                
    # Y 정렬 후 X 정렬 (3x3 그리드 매핑을 위함)
    pads.sort(key=lambda p: p[1]) 
    return pads

def check_bumps(frame):
    """저장된 ROI를 기반으로 범프 상태를 검사"""
    if _state.BUMP_ROI is None:
        _state.status_text = "BUMP CHECK FAIL: NO ROI"
        return False
        
    x1, y1, x2, y2 = _state.BUMP_ROI
    crop = frame[y1:y2, x1:x2].copy()
    
    pads = _v16_detect_pad_preview(crop)
    
    if len(pads) >= 9:
        _state.LAST_FINAL_STATE = "PASS"
        _state.status_text = f"BUMP PASS: {len(pads)} pads found"
    else:
        _state.LAST_FINAL_STATE = "FAIL"
        _state.status_text = f"BUMP FAIL: {len(pads)}/9 pads found"
        
    _state.last_bump_results = {"state": _state.LAST_FINAL_STATE, "count": len(pads)}
    return True