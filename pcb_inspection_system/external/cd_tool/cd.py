"""
SMILE-style CD Measurement Tool for PCB / wafer-pattern images

기존 CD 검사 파일을 바탕으로, SEM metrology open-source인 SMILE의 구조를 참고해
UI와 분석 흐름을 정리한 버전입니다.

반영한 포인트
- Image view + metric/parameter panel 구조
- ROI 선택
- illumination flattening
- rotation correction toggle
- edge detection method 선택: erf / gradient / threshold
- CD 결과 테이블
- CSV, JSON, annotated image, profile plot 저장

실행:
    python cd_metrology_tool_smile_style.py

필요 패키지:
    pip install opencv-python numpy scipy matplotlib
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, Any

import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.optimize import curve_fit
    from scipy.special import erf
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

import tkinter as tk
from tkinter import filedialog


# =============================================================================
# 설정값
# =============================================================================

@dataclass
class ToolParams:
    design_um: float = 50.0
    known_mark_distance_um: float = 30000.0

    window_w: int = 1780
    window_h: int = 950
    panel_w: int = 500
    top_h: int = 82
    bottom_h: int = 34

    use_clahe: bool = True
    use_flatten: bool = True
    use_denoise: bool = True
    use_auto_rotate: bool = False
    flatten_sigma: float = 45.0
    clahe_clip: float = 2.0
    clahe_grid: int = 16
    denoise_kernel: int = 3

    avg_width_px: int = 21
    profile_oversample: float = 4.0
    edge_method: str = "erf"     # erf / gradient / threshold
    edge_smooth_sigma: float = 2.0
    min_edge_prom_ratio: float = 0.25
    threshold_fraction: float = 0.50

    pass_pct: float = 10.0
    margin_pct: float = 20.0

    output_dir: str = r"C:\jun\cd_results"


@dataclass
class Measurement:
    index: int
    file: str
    timestamp: str
    method: str
    channel: str
    p1_x: float
    p1_y: float
    p2_x: float
    p2_y: float
    length_px: float
    length_um: float
    width_px: float
    width_um: float
    design_um: float
    error_um: float
    error_pct: float
    edge_sigma: float
    status: str


# =============================================================================
# 유틸리티
# =============================================================================

def imread_unicode(path: str | Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    ext = os.path.splitext(str(path))[1]
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def ensure_odd(v: int) -> int:
    v = max(1, int(v))
    return v if v % 2 == 1 else v + 1


def draw_text_bg(img, text, org, scale=0.55, fg=(255, 255, 255), bg=(0, 0, 0), thick=1, pad=3):
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = org
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    cv2.rectangle(img, (x - pad, y - th - base - pad), (x + tw + pad, y + pad), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, fg, thick, cv2.LINE_AA)


def safe_smooth(profile: np.ndarray, sigma: float) -> np.ndarray:
    profile = profile.astype(np.float32)
    if SCIPY_OK:
        return gaussian_filter1d(profile, sigma=sigma)
    k = ensure_odd(int(sigma * 6 + 1))
    return cv2.GaussianBlur(profile.reshape(1, -1), (k, 1), sigmaX=sigma).ravel()


def safe_find_peaks(values: np.ndarray, height: float, distance: int):
    if SCIPY_OK:
        return find_peaks(values, height=height, distance=distance)
    peaks = []
    last = -10**9
    for i in range(1, len(values) - 1):
        if i - last < distance:
            continue
        if values[i] >= height and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            peaks.append(i)
            last = i
    return np.array(peaks, dtype=int), {}


# =============================================================================
# v2 enhanced edge utility
# =============================================================================

def parabolic_subpixel(values: np.ndarray, peak_idx: int) -> float:
    """?? ?? 3?? ??? ???? ?? ??."""
    if peak_idx <= 0 or peak_idx >= len(values) - 1:
        return 0.0

    y0 = float(values[peak_idx - 1])
    y1 = float(values[peak_idx])
    y2 = float(values[peak_idx + 1])

    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return 0.0

    delta = 0.5 * (y0 - y2) / denom
    return max(-1.0, min(1.0, delta))


def adaptive_edge_threshold(abs_deriv: np.ndarray, base_ratio: float = 0.25) -> float:
    """??? ??? ??? ??? edge threshold."""
    if abs_deriv.size == 0:
        return 0.0

    signal_level = float(np.percentile(abs_deriv, 95))
    noise_level = float(np.median(abs_deriv))

    if signal_level <= 0:
        return 0.0

    snr_ratio = signal_level / max(noise_level, 1e-6)

    if snr_ratio > 10:
        ratio = base_ratio
    elif snr_ratio > 5:
        ratio = base_ratio * 1.3
    else:
        ratio = base_ratio * 1.6

    return max(signal_level * ratio, noise_level * 3.0)


def rotate_bound(image: np.ndarray, angle_deg: float, border_value=(255, 255, 255)) -> np.ndarray:
    h, w = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - cx
    M[1, 2] += nh / 2.0 - cy
    return cv2.warpAffine(image, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


# =============================================================================
# 메인 클래스
# =============================================================================

class CDMetrologyTool:
    CALIBRATION_FILE = "cd_calibration.json"
    PARAM_FILE = "cd_tool_params.json"

    def __init__(self):
        self.params = ToolParams()
        self.load_params()

        self.measurements: list[Measurement] = []
        self.image_path: Optional[str] = None
        self.img_orig: Optional[np.ndarray] = None
        self.img_proc: Optional[np.ndarray] = None
        self.gray: Optional[np.ndarray] = None
        self.gray_enh: Optional[np.ndarray] = None
        self.gray_flat: Optional[np.ndarray] = None
        self.rg_contrast: Optional[np.ndarray] = None

        self.channel_names = ["gray", "gray_enhanced", "flattened", "R-G_contrast"]
        self.ch_idx = 1
        self.um_per_pixel: Optional[float] = None
        self.detected_marks: list[dict[str, Any]] = []

        self.win_w = self.params.window_w
        self.win_h = self.params.window_h
        self.panel_w = self.params.panel_w
        self.top_h = self.params.top_h
        self.bottom_h = self.params.bottom_h
        self.img_area_w = self.win_w - self.panel_w
        self.img_area_h = self.win_h - self.top_h - self.bottom_h

        self.display = np.zeros((self.win_h, self.win_w, 3), dtype=np.uint8)
        self._cached_view: Optional[np.ndarray] = None

        self.zoom = 0.3
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.cursor_screen = (0, 0)
        self.cursor_in_image = False
        self.shift_pressed = False

        self.mode = "measure"  # measure / calibrate / roi
        self.start_pt_orig: Optional[tuple[float, float]] = None
        self.roi_start_orig: Optional[tuple[float, float]] = None
        self.roi_rect: Optional[tuple[int, int, int, int]] = None
        self.lines_drawn: list[tuple[tuple[float, float], tuple[float, float], str]] = []
        self.last_profile: Optional[dict[str, Any]] = None

        self.try_load_calibration()
        self.draw_welcome()

    # ------------------------------------------------------------------
    # 설정 저장/로드
    # ------------------------------------------------------------------

    def load_params(self):
        if not os.path.exists(self.PARAM_FILE):
            return
        try:
            with open(self.PARAM_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(self.params, k):
                    setattr(self.params, k, v)
            print(f"✅ parameter loaded: {self.PARAM_FILE}")
        except Exception as e:
            print(f"⚠️ parameter load failed: {e}")

    def save_params(self):
        with open(self.PARAM_FILE, "w", encoding="utf-8") as f:
            json.dump(asdict(self.params), f, indent=2, ensure_ascii=False)
        print(f"💾 parameter saved: {self.PARAM_FILE}")

    def save_calibration(self):
        if self.um_per_pixel is None:
            return
        data = {
            "um_per_pixel": self.um_per_pixel,
            "date": datetime.now().isoformat(),
            "known_mark_distance_um": self.params.known_mark_distance_um,
        }
        with open(self.CALIBRATION_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"💾 calibration saved: {self.CALIBRATION_FILE}")

    def try_load_calibration(self):
        if not os.path.exists(self.CALIBRATION_FILE):
            return False
        try:
            with open(self.CALIBRATION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.um_per_pixel = float(data["um_per_pixel"])
            print(f"✅ calibration loaded: {self.um_per_pixel:.6f} µm/px")
            return True
        except Exception as e:
            print(f"⚠️ calibration load failed: {e}")
            return False

    # ------------------------------------------------------------------
    # 이미지 열기/전처리
    # ------------------------------------------------------------------

    def open_image_dialog(self):
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Open PCB / wafer-pattern image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")],
        )
        root.destroy()
        if not path:
            return False
        return self.load_image(path)

    def load_image(self, path: str | Path):
        img = imread_unicode(path)
        if img is None:
            print(f"❌ image load failed: {path}")
            return False

        self.image_path = str(path)
        self.img_orig = img
        self.measurements.clear()
        self.detected_marks.clear()
        self.lines_drawn.clear()
        self.start_pt_orig = None
        self.roi_start_orig = None
        self.roi_rect = None
        self.last_profile = None

        print(f"\n📷 loaded: {os.path.basename(str(path))}  {img.shape[1]}x{img.shape[0]}")
        self.apply_preprocess()
        self.fit_to_window()
        return True

    def apply_preprocess(self):
        if self.img_orig is None:
            return
        img = self.img_orig.copy()

        if self.params.use_denoise:
            k = ensure_odd(self.params.denoise_kernel)
            if k > 1:
                img = cv2.GaussianBlur(img, (k, k), 0.8)

        if self.params.use_auto_rotate:
            angle = self.estimate_rotation_angle(img)
            if abs(angle) > 0.15:
                print(f"🔄 auto rotate: {angle:+.3f} deg")
                img = rotate_bound(img, angle)

        self.img_proc = img
        self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if self.params.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=float(self.params.clahe_clip),
                tileGridSize=(int(self.params.clahe_grid), int(self.params.clahe_grid)),
            )
            self.gray_enh = clahe.apply(self.gray)
        else:
            self.gray_enh = self.gray.copy()

        self.gray_flat = self.flatten_gray(self.gray) if self.params.use_flatten else self.gray.copy()

        b, g, r = cv2.split(img)
        self.rg_contrast = cv2.subtract(r, g)

        self.update_view_cache()
        self.render()

    def flatten_gray(self, gray: np.ndarray):
        sigma = float(self.params.flatten_sigma)
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg = np.maximum(bg, 1)
        flat = cv2.divide(gray, bg, scale=255)
        return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def estimate_rotation_angle(self, img: np.ndarray):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = self.flatten_gray(gray)
        edges = cv2.Canny(gray, 60, 160)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=80, maxLineGap=10)
        if lines is None:
            return 0.0
        residuals = []
        for x1, y1, x2, y2 in lines[:, 0, :]:
            dx, dy = x2 - x1, y2 - y1
            if dx == 0 and dy == 0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            if -45 <= angle <= 45:
                residual = angle
            elif angle > 45:
                residual = angle - 90
            else:
                residual = angle + 90
            if abs(residual) < 10:
                residuals.append(residual)
        if not residuals:
            return 0.0
        return -float(np.median(residuals))

    def get_channel(self):
        channels = [self.gray, self.gray_enh, self.gray_flat, self.rg_contrast]
        if channels[self.ch_idx] is None:
            return self.gray
        return channels[self.ch_idx]

    # ------------------------------------------------------------------
    # 캘리브레이션
    # ------------------------------------------------------------------

    def detect_alignment_marks(self, debug=True):
        if self.gray is None:
            return []
        gray = self.gray.copy()
        h, w = gray.shape
        if gray.mean() > 127:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        else:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        infos = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 50:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / float(max(bh, 1))
            fill = area / float(max(bw * bh, 1))
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            infos.append({"center": (float(cx), float(cy)), "bbox": (x, y, bw, bh), "area": area,
                          "fill": fill, "aspect": aspect, "size": max(bw, bh)})
        infos.sort(key=lambda c: c["size"], reverse=True)

        min_size = min(h, w) * 0.005
        max_size = min(h, w) * 0.30
        candidates = []
        for c in infos:
            if min_size <= c["size"] <= max_size and 0.5 < c["aspect"] < 2.0 and 0.08 < c["fill"] < 0.75:
                candidates.append(c)
        if len(candidates) < 2:
            print("❌ alignment mark detection failed. Use manual calibration C.")
            return []
        ref = candidates[0]["size"]
        marks = [c for c in candidates if c["size"] > ref * 0.55][:4]
        marks = self.sort_marks_by_position(marks)
        if debug:
            print(f"✅ marks detected: {len(marks)}")
            for i, m in enumerate(marks):
                print(f"  #{i+1}: center={m['center']}, size={m['size']}px")
        return marks

    @staticmethod
    def sort_marks_by_position(marks):
        if len(marks) >= 4:
            by_y = sorted(marks[:4], key=lambda m: m["center"][1])
            top = sorted(by_y[:2], key=lambda m: m["center"][0])
            bot = sorted(by_y[2:4], key=lambda m: m["center"][0])
            return [top[0], top[1], bot[0], bot[1]]
        return sorted(marks, key=lambda m: (m["center"][1], m["center"][0]))

    def auto_calibrate(self):
        if self.img_proc is None:
            return
        marks = self.detect_alignment_marks(debug=True)
        if len(marks) < 2:
            return
        self.detected_marks = marks
        p1 = marks[0]["center"]
        p2 = marks[1]["center"]
        px_dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        self.um_per_pixel = self.params.known_mark_distance_um / px_dist
        print(f"✅ auto calibration: {self.um_per_pixel:.6f} µm/px")
        self.save_calibration()
        self.render()

    def manual_calibrate(self, p1, p2):
        length_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        try:
            known_um = float(input(f"Known length in µm? [clicked {length_px:.1f}px]: ").strip())
            self.um_per_pixel = known_um / length_px
            print(f"✅ manual calibration: {self.um_per_pixel:.6f} µm/px")
            self.save_calibration()
        except Exception:
            print("❌ invalid input")

    # ------------------------------------------------------------------
    # 좌표/뷰
    # ------------------------------------------------------------------

    def image_bounds(self):
        return 0, self.top_h, self.img_area_w, self.top_h + self.img_area_h

    def screen_to_orig(self, sx, sy):
        ox = sx / self.zoom + self.pan_x
        oy = (sy - self.top_h) / self.zoom + self.pan_y
        return float(ox), float(oy)

    def orig_to_screen(self, ox, oy):
        sx = int(round((ox - self.pan_x) * self.zoom))
        sy = int(round((oy - self.pan_y) * self.zoom + self.top_h))
        return sx, sy

    def update_view_cache(self):
        if self.img_proc is None:
            return
        h, w = self.img_proc.shape[:2]
        view_w_orig = self.img_area_w / self.zoom
        view_h_orig = self.img_area_h / self.zoom
        self.pan_x = max(0, min(max(0, w - view_w_orig), self.pan_x))
        self.pan_y = max(0, min(max(0, h - view_h_orig), self.pan_y))
        x0, y0 = int(self.pan_x), int(self.pan_y)
        x1 = min(w, int(self.pan_x + view_w_orig) + 1)
        y1 = min(h, int(self.pan_y + view_h_orig) + 1)
        crop = self.img_proc[y0:y1, x0:x1]
        target_w = min(self.img_area_w, max(1, int(crop.shape[1] * self.zoom)))
        target_h = min(self.img_area_h, max(1, int(crop.shape[0] * self.zoom)))
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA if self.zoom < 1 else cv2.INTER_NEAREST)
        view = np.zeros((self.win_h, self.win_w, 3), dtype=np.uint8)
        view[self.top_h:self.top_h + target_h, :target_w] = resized
        self._cached_view = view

    def fit_to_window(self):
        if self.img_proc is None:
            return
        h, w = self.img_proc.shape[:2]
        self.zoom = min(self.img_area_w / w, self.img_area_h / h) * 0.95
        self.zoom = max(0.05, min(50.0, self.zoom))
        self.pan_x, self.pan_y = 0.0, 0.0
        self.update_view_cache()
        self.render()

    # ------------------------------------------------------------------
    # 렌더링
    # ------------------------------------------------------------------

    def draw_welcome(self):
        self.display[:] = (36, 36, 36)
        draw_text_bg(self.display, "PCB / Wafer Pattern CD Metrology Tool", (420, 350), 1.0, (0, 255, 255), (36, 36, 36), 2, 0)
        draw_text_bg(self.display, "SMILE-style: image view + metric/parameter panel", (455, 395), 0.62, (220, 220, 220), (36, 36, 36), 1, 0)
        lines = ["O: open image", "K: auto calibration / C: manual calibration", "B: ROI select / X: clear ROI", "Click two points to measure CD", "H: help / ESC: quit"]
        y = 455
        for line in lines:
            draw_text_bg(self.display, line, (560, y), 0.65, (210, 210, 210), (36, 36, 36), 1, 0)
            y += 34

    def render(self):
        if self._cached_view is None:
            return
        self.display = self._cached_view.copy()
        x0, y0, x1, y1 = self.image_bounds()
        cv2.rectangle(self.display, (x0, y0), (x1 - 1, y1 - 1), (80, 80, 80), 1)

        if self.roi_rect is not None:
            rx, ry, rw, rh = self.roi_rect
            s1 = self.orig_to_screen(rx, ry)
            s2 = self.orig_to_screen(rx + rw, ry + rh)
            cv2.rectangle(self.display, s1, s2, (0, 255, 255), 2)
            draw_text_bg(self.display, "ROI", (s1[0] + 5, max(y0 + 18, s1[1] - 5)), 0.55, (0, 0, 0), (0, 255, 255), 1)

        for i, m in enumerate(self.detected_marks):
            sx, sy = self.orig_to_screen(*m["center"])
            if 0 <= sx < self.img_area_w and y0 <= sy <= y1:
                cv2.drawMarker(self.display, (sx, sy), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 2)
                cv2.circle(self.display, (sx, sy), 15, (0, 0, 255), 2)
                draw_text_bg(self.display, f"M{i+1}", (sx + 18, sy - 12), 0.55, (255, 255, 255), (0, 0, 180), 1)

        for p1, p2, label in self.lines_drawn:
            s1 = self.orig_to_screen(*p1)
            s2 = self.orig_to_screen(*p2)
            cv2.line(self.display, s1, s2, (0, 255, 0), 2)
            mx, my = (s1[0] + s2[0]) // 2, (s1[1] + s2[1]) // 2
            draw_text_bg(self.display, label, (mx + 5, my - 5), 0.55, (0, 0, 0), (0, 255, 0), 1)

        if self.cursor_in_image and self.img_proc is not None:
            cx, cy = self.cursor_screen
            cv2.line(self.display, (cx, y0), (cx, y1), (0, 255, 255), 1)
            cv2.line(self.display, (x0, cy), (x1, cy), (0, 255, 255), 1)
            cv2.circle(self.display, (cx, cy), 4, (0, 255, 255), 1)

        if self.start_pt_orig is not None and self.cursor_in_image:
            s1 = self.orig_to_screen(*self.start_pt_orig)
            s2 = self.get_snapped_endpoint_screen()
            color = (255, 0, 255) if self.mode == "calibrate" else (0, 255, 0)
            cv2.line(self.display, s1, s2, color, 2)
            cv2.circle(self.display, s1, 5, (0, 0, 255), -1)
            cv2.circle(self.display, s2, 5, color, -1)
            p2 = self.screen_to_orig(*s2)
            length_px = np.hypot(p2[0] - self.start_pt_orig[0], p2[1] - self.start_pt_orig[1])
            txt = f"{length_px:.1f}px"
            if self.um_per_pixel:
                txt += f" / {length_px * self.um_per_pixel:.2f}um"
            draw_text_bg(self.display, txt, ((s1[0] + s2[0]) // 2 + 10, (s1[1] + s2[1]) // 2 - 8), 0.55)

        if self.mode == "roi" and self.roi_start_orig is not None and self.cursor_in_image:
            s1 = self.orig_to_screen(*self.roi_start_orig)
            s2 = self.cursor_screen
            cv2.rectangle(self.display, s1, s2, (0, 255, 255), 2)

        self.draw_top_bar()
        self.draw_side_panel()
        self.draw_bottom_bar()

    def draw_top_bar(self):
        cv2.rectangle(self.display, (0, 0), (self.win_w, self.top_h), (28, 28, 28), -1)
        cv2.line(self.display, (0, self.top_h), (self.win_w, self.top_h), (80, 80, 80), 1)
        fname = os.path.basename(self.image_path) if self.image_path else "None"
        cal = f"{self.um_per_pixel:.5f} um/px" if self.um_per_pixel else "NOT CAL"
        line1 = f"File: {fname[:45]} | Zoom: {self.zoom*100:.0f}% | Mode: {self.mode.upper()} | Cal: {cal} | MANUAL | V2"
        line2 = f"Channel: {self.channel_names[self.ch_idx]} | Edge: {self.params.edge_method} | Design: {self.params.design_um:.2f}um | ROI: {'ON' if self.roi_rect else 'OFF'} | Flatten:{self.params.use_flatten} CLAHE:{self.params.use_clahe} Rotate:{self.params.use_auto_rotate}"
        cv2.putText(self.display, line1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(self.display, line2, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 240, 240), 1, cv2.LINE_AA)

    def draw_bottom_bar(self):
        y = self.top_h + self.img_area_h
        cv2.rectangle(self.display, (0, y), (self.win_w, self.win_h), (28, 28, 28), -1)
        cv2.line(self.display, (0, y), (self.win_w, y), (80, 80, 80), 1)
        if self.mode == "roi":
            hint = "ROI mode: click 1st corner and 2nd corner | ESC/right-click cancel"
        elif self.start_pt_orig is None:
            hint = "O open | two-click CD measure | B ROI | K auto-cal | C manual-cal | E edge method | P plot | V save | H help"
        else:
            hint = "Click 2nd point | SHIFT H/V lock | ESC/right-click cancel"
        cv2.putText(self.display, hint, (14, y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 255), 1, cv2.LINE_AA)

    def draw_side_panel(self):
        x0 = self.img_area_w
        cv2.rectangle(self.display, (x0, 0), (self.win_w, self.win_h), (42, 42, 42), -1)
        cv2.line(self.display, (x0, 0), (x0, self.win_h), (90, 90, 90), 1)
        x = x0 + 18
        y = 32
        cv2.putText(self.display, "METRICS / PARAMS", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (0, 255, 255), 2, cv2.LINE_AA)
        y += 38
        design = float(self.params.design_um)
        pass_low = design * (1.0 - float(self.params.pass_pct) / 100.0)
        pass_high = design * (1.0 + float(self.params.pass_pct) / 100.0)
        margin_low = design * (1.0 - float(self.params.margin_pct) / 100.0)
        margin_high = design * (1.0 + float(self.params.margin_pct) / 100.0)

        if self.um_per_pixel:
            design_px = design / max(float(self.um_per_pixel), 1e-9)
            pixel_note = f"{design_px:.1f} px"
        else:
            pixel_note = "NOT CAL"

        items = [
            ("Design CD", f"{design:.2f} um"),
            ("um/px", f"{self.um_per_pixel:.5f}" if self.um_per_pixel else "NOT CAL"),
            ("CD pixels", pixel_note),
            ("PASS", f"{pass_low:.2f}~{pass_high:.2f} um"),
            ("MARGIN-", f"{margin_low:.2f}~{pass_low:.2f}"),
            ("MARGIN+", f"{pass_high:.2f}~{margin_high:.2f}"),
            ("FAIL", f"<{margin_low:.2f} / >{margin_high:.2f}"),
            ("Measurements", str(len(self.measurements))),
        ]
        for k, v in items:
            cv2.putText(self.display, f"{k:<13}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (185, 185, 185), 1, cv2.LINE_AA)
            cv2.putText(self.display, v, (x + 128, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
            y += 25
        y += 15
        cv2.line(self.display, (x, y), (self.win_w - 18, y), (90, 90, 90), 1)
        y += 28
        cv2.putText(self.display, "Recent CD results", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (0, 220, 255), 1, cv2.LINE_AA)
        y += 25
        cv2.putText(self.display, f"{'#':>2} {'CD(um)':>8} {'Err%':>7} {'Status':>7}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 230, 230), 1, cv2.LINE_AA)
        y += 18
        cv2.line(self.display, (x, y), (self.win_w - 18, y), (80, 80, 80), 1)
        y += 20
        for m in self.measurements[-13:]:
            color = (0, 230, 0) if m.status == "PASS" else ((0, 180, 255) if m.status == "MARGIN" else (0, 0, 255))
            cv2.putText(self.display, f"{m.index:>2} {m.width_um:>8.2f} {m.error_pct:>+7.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(self.display, m.status, (x + 205, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
            y += 23
        y = self.win_h - 190
        cv2.line(self.display, (x, y), (self.win_w - 18, y), (90, 90, 90), 1)
        y += 28
        helps = ["Keys", "O open   K auto-cal   C manual-cal", "B ROI    X clear ROI  G design CD", "1/2/3/4 channel       E edge method", "L flatten  Q CLAHE    T rotate", "Mouse wheel zoom      WASD pan", "P profile plot        V save", "F fit     Z clear     ESC quit"]
        for i, line in enumerate(helps):
            cv2.putText(self.display, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255) if i == 0 else (190, 190, 190), 1, cv2.LINE_AA)
            y += 21

    # ------------------------------------------------------------------
    # 측정 알고리즘
    # ------------------------------------------------------------------

    def get_snapped_endpoint_screen(self):
        if self.start_pt_orig is None:
            return self.cursor_screen
        sx, sy = self.orig_to_screen(*self.start_pt_orig)
        cx, cy = self.cursor_screen
        dx, dy = cx - sx, cy - sy
        if self.shift_pressed:
            return (cx, sy) if abs(dx) >= abs(dy) else (sx, cy)
        if abs(dx) > 20 or abs(dy) > 20:
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle < 4 or angle > 176:
                return cx, sy
            if 86 < angle < 94:
                return sx, cy
        return cx, cy

    def sample_profile(self, p1, p2):
        img = self.get_channel()
        if img is None:
            return None
        p1v, p2v = np.array(p1, np.float32), np.array(p2, np.float32)
        length = float(np.linalg.norm(p2v - p1v))
        if length < 5:
            return None
        n = max(20, int(length * self.params.profile_oversample))
        direction = (p2v - p1v) / length
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        avg_width = max(1, int(self.params.avg_width_px))
        profiles = []
        for off in np.linspace(-avg_width / 2, avg_width / 2, avg_width):
            q1 = p1v + normal * off
            q2 = p2v + normal * off
            xs = np.linspace(q1[0], q2[0], n).astype(np.float32)
            ys = np.linspace(q1[1], q2[1], n).astype(np.float32)
            prof = cv2.remap(img, xs.reshape(-1, 1), ys.reshape(-1, 1), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel()
            profiles.append(prof)
        arr = np.asarray(profiles, dtype=np.float32)
        return {"profile": arr.mean(axis=0), "std": arr.std(axis=0), "px_per_sample": length / n, "length_px": length, "p1": p1, "p2": p2}

    def detect_edges(self, profile, px_per_sample):
        method = self.params.edge_method.lower()
        if method == "threshold":
            return self.detect_edges_threshold(profile)
        if method == "gradient":
            return self.detect_edges_gradient(profile, px_per_sample)
        return self.detect_edges_erf(profile, px_per_sample)

    def detect_edges_gradient(self, profile, px_per_sample):
        """
        v2 ??:
        - adaptive threshold
        - parabolic subpixel ??
        - ?? gradient peak ???? edge ?? ??? ??
        """
        smooth = safe_smooth(profile, self.params.edge_smooth_sigma)
        deriv = np.gradient(smooth)
        abs_d = np.abs(deriv)

        if abs_d.max() <= 0:
            return np.array([]), np.array([]), np.array([])

        if self.um_per_pixel:
            min_dist = max(3, int(10.0 / self.um_per_pixel / max(px_per_sample, 1e-6)))
        else:
            min_dist = 5

        threshold = adaptive_edge_threshold(abs_d, self.params.min_edge_prom_ratio)
        peaks, _ = safe_find_peaks(abs_d, height=threshold, distance=min_dist)

        edges = []
        pols = []

        for pk in peaks:
            delta = parabolic_subpixel(abs_d, int(pk))
            edges.append(float(pk) + delta)
            pols.append(float(np.sign(deriv[pk])))

        return (
            np.array(edges, dtype=np.float32),
            np.full(len(edges), np.nan, dtype=np.float32),
            np.array(pols, dtype=np.float32),
        )

    def detect_edges_threshold(self, profile):
        smooth = safe_smooth(profile, self.params.edge_smooth_sigma)
        lo, hi = float(np.percentile(smooth, 10)), float(np.percentile(smooth, 90))
        thr = lo + (hi - lo) * self.params.threshold_fraction
        edges, pols = [], []
        for i in range(len(smooth) - 1):
            a, b = smooth[i] - thr, smooth[i + 1] - thr
            if a * b < 0:
                t = abs(a) / (abs(a) + abs(b))
                edges.append(i + t)
                pols.append(float(np.sign(smooth[i + 1] - smooth[i])))
        edges = np.array(edges, dtype=np.float32)
        return edges, np.full(len(edges), np.nan), np.array(pols, dtype=np.float32)

    @staticmethod
    def _erf_model(x, a, b, x0, sigma):
        return a + b * erf((x - x0) / (sigma * np.sqrt(2)))

    def detect_edges_erf(self, profile, px_per_sample):
        """
        v2 ??:
        - adaptive threshold
        - ?? peak ?? ?? adaptive fitting window
        - curve_fit bounds ??
        - ?? ? subpixel gradient fallback
        """
        if not SCIPY_OK:
            return self.detect_edges_gradient(profile, px_per_sample)

        smooth = safe_smooth(profile, self.params.edge_smooth_sigma)
        deriv = np.gradient(smooth)
        abs_d = np.abs(deriv)

        if abs_d.max() <= 0:
            return np.array([]), np.array([]), np.array([])

        if self.um_per_pixel:
            min_dist = max(3, int(10.0 / self.um_per_pixel / max(px_per_sample, 1e-6)))
        else:
            min_dist = 5

        threshold = adaptive_edge_threshold(abs_d, self.params.min_edge_prom_ratio)
        peaks, _ = safe_find_peaks(abs_d, height=threshold, distance=min_dist)

        edges, sigmas, pols = [], [], []

        for i, pk in enumerate(peaks):
            left_gap = (pk - peaks[i - 1]) if i > 0 else 50
            right_gap = (peaks[i + 1] - pk) if i < len(peaks) - 1 else 50

            window_half = max(8, min(int(min(left_gap, right_gap) // 3), 30))

            i0 = max(0, int(pk) - window_half)
            i1 = min(len(profile), int(pk) + window_half + 1)

            if i1 - i0 < 8:
                continue

            x = np.arange(i0, i1, dtype=np.float32)
            y = profile[i0:i1].astype(np.float32)

            pol = float(np.sign(deriv[pk]))
            amp = max(1.0, float(y.max() - y.min()) / 2.0)
            p0 = [float(y.mean()), float(pol * amp), float(pk), 3.0]

            try:
                bounds = (
                    [-np.inf, -np.inf, i0 - 1, 0.1],
                    [ np.inf,  np.inf, i1 + 1, 50.0],
                )

                popt, _ = curve_fit(
                    self._erf_model,
                    x,
                    y,
                    p0=p0,
                    bounds=bounds,
                    maxfev=3000,
                )

                x_edge = float(popt[2])
                sigma_fit = abs(float(popt[3]))

                if 0 <= x_edge < len(profile):
                    edges.append(x_edge)
                    sigmas.append(sigma_fit)
                    pols.append(float(np.sign(popt[1])))

            except Exception:
                delta = parabolic_subpixel(abs_d, int(pk))
                edges.append(float(pk) + delta)
                sigmas.append(np.nan)
                pols.append(pol)

        return (
            np.array(edges, dtype=np.float32),
            np.array(sigmas, dtype=np.float32),
            np.array(pols, dtype=np.float32),
        )

    def measure_between_points_manual(self, p1, p2):
        """
        ?? ?? ??:
        ???? ?? ? ? ??? ??? ??? ?? CD ??? ????.
        edge detection? ?? ??? ????, ??? ? ???? ???? ??? ???.
        """
        if self.um_per_pixel is None:
            print("?? calibrate first: K auto or C manual")
            return

        length_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if length_px < 1:
            print("? line too short")
            return

        width_px = length_px
        width_um = width_px * self.um_per_pixel

        err_um = width_um - self.params.design_um
        err_pct = err_um / max(self.params.design_um, 1e-9) * 100.0

        if abs(err_pct) <= self.params.pass_pct:
            status = "PASS"
        elif abs(err_pct) <= self.params.margin_pct:
            status = "MARGIN"
        else:
            status = "FAIL"

        idx_m = len(self.measurements) + 1

        m = Measurement(
            idx_m,
            os.path.basename(self.image_path or ""),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "manual_click",
            self.channel_names[self.ch_idx],
            round(p1[0], 2),
            round(p1[1], 2),
            round(p2[0], 2),
            round(p2[1], 2),
            round(length_px, 3),
            round(width_um, 3),
            round(width_px, 3),
            round(width_um, 3),
            round(self.params.design_um, 3),
            round(err_um, 3),
            round(err_pct, 3),
            -1.0,
            status,
        )

        self.measurements.append(m)

        label = f"{width_um:.2f}um"
        self.lines_drawn.append((p1, p2, label))

        self.last_profile = {
            "profile": np.array([], dtype=np.float32),
            "std": np.array([], dtype=np.float32),
            "edges": np.array([], dtype=np.float32),
            "sigmas": np.array([], dtype=np.float32),
            "polarities": np.array([], dtype=np.float32),
            "px_per_sample": 1.0,
            "p1": p1,
            "p2": p2,
        }

        print("\n" + "=" * 78)
        print("MANUAL CLICK CD")
        print(f"?? clicked distance: {length_px:.2f}px = {width_um:.3f}um")
        print(f"  #{idx_m:03d}: CD={width_um:8.3f}um | err={err_um:+7.3f}um ({err_pct:+6.2f}%) | {status}")
        print("=" * 78)

        self.render()


    def measure_between_points(self, p1, p2):
        if self.um_per_pixel is None:
            print("⚠️ calibrate first: K auto or C manual")
            return
        data = self.sample_profile(p1, p2)
        if data is None:
            print("❌ line too short")
            return
        profile, std, pps, length_px = data["profile"], data["std"], data["px_per_sample"], data["length_px"]
        edges, sigmas, pols = self.detect_edges(profile, pps)
        print("\n" + "=" * 78)
        print(f"📐 line: {length_px:.1f}px = {length_px * self.um_per_pixel:.2f}um | method={self.params.edge_method} | edges={len(edges)}")
        if len(edges) < 2:
            print("❌ not enough edges")
            print("=" * 78)
            return
        widths = []
        first_label = "meas"
        for i in range(len(edges) - 1):
            if pols[i] == 0 or pols[i + 1] == 0 or pols[i] == pols[i + 1]:
                continue
            width_px = float((edges[i + 1] - edges[i]) * pps)
            if width_px <= 0:
                continue
            width_um = width_px * self.um_per_pixel
            err_um = width_um - self.params.design_um
            err_pct = err_um / max(self.params.design_um, 1e-9) * 100.0
            if abs(err_pct) <= self.params.pass_pct:
                status = "PASS"
            elif abs(err_pct) <= self.params.margin_pct:
                status = "MARGIN"
            else:
                status = "FAIL"
            edge_sigma = float(np.nanmean([sigmas[i], sigmas[i + 1]])) if i < len(sigmas) - 1 else np.nan
            idx = len(self.measurements) + 1
            m = Measurement(idx, os.path.basename(self.image_path or ""), datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            self.params.edge_method, self.channel_names[self.ch_idx], round(p1[0], 2), round(p1[1], 2),
                            round(p2[0], 2), round(p2[1], 2), round(length_px, 3), round(length_px * self.um_per_pixel, 3),
                            round(width_px, 3), round(width_um, 3), round(self.params.design_um, 3), round(err_um, 3),
                            round(err_pct, 3), round(edge_sigma, 3) if not np.isnan(edge_sigma) else -1.0, status)
            self.measurements.append(m)
            widths.append(width_um)
            print(f"  #{idx:03d}: CD={width_um:8.3f}um | err={err_um:+7.3f}um ({err_pct:+6.2f}%) | {status}")
            if first_label == "meas":
                first_label = f"{width_um:.2f}um"
        if widths:
            print(f"📊 mean={np.mean(widths):.3f}um, 3σ={3*np.std(widths):.3f}um")
        print("=" * 78)
        self.lines_drawn.append((p1, p2, first_label))
        self.last_profile = {"profile": profile, "std": std, "edges": edges, "sigmas": sigmas, "polarities": pols, "px_per_sample": pps, "p1": p1, "p2": p2}
        self.render()

    # ------------------------------------------------------------------
    # 저장/플롯
    # ------------------------------------------------------------------

    def show_profile_plot(self, save_only=False):
        if self.last_profile is None or self.um_per_pixel is None:
            print("⚠️ no profile to plot")
            return None
        d = self.last_profile
        profile, std, edges, pols, pps = d["profile"], d["std"], d["edges"], d["polarities"], d["px_per_sample"]
        x_um = np.arange(len(profile)) * pps * self.um_per_pixel
        deriv = np.gradient(safe_smooth(profile, self.params.edge_smooth_sigma))
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), dpi=120)
        axes[0].plot(x_um, profile, "b-", lw=1, label="profile")
        axes[0].fill_between(x_um, profile - std, profile + std, alpha=0.25)
        for e, p in zip(edges, pols):
            axes[0].axvline(e * pps * self.um_per_pixel, color="g" if p > 0 else "r", ls="--", alpha=0.7)
        axes[0].set_title(f"Intensity profile ({self.params.edge_method})")
        axes[0].set_xlabel("Position (µm)")
        axes[0].set_ylabel("Intensity")
        axes[0].grid(alpha=0.3)
        axes[1].plot(x_um, deriv, "k-", lw=1)
        axes[1].axhline(0, color="gray", lw=0.7)
        for e, p in zip(edges, pols):
            axes[1].axvline(e * pps * self.um_per_pixel, color="g" if p > 0 else "r", ls="--", alpha=0.7)
        axes[1].set_title("Derivative")
        axes[1].set_xlabel("Position (µm)")
        axes[1].set_ylabel("dI/dx")
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        out_dir = Path(self.params.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"profile_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        fig.savefig(out_path)
        if save_only:
            plt.close(fig)
        else:
            plt.show()
            plt.close(fig)
        print(f"💾 profile plot saved: {out_path}")
        return str(out_path)

    def save_results(self):
        out_dir = Path(self.params.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.measurements:
            csv_path = out_dir / f"cd_measurements_{stamp}.csv"
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(asdict(self.measurements[0]).keys()))
                writer.writeheader()
                for m in self.measurements:
                    writer.writerow(asdict(m))
            print(f"💾 CSV saved: {csv_path}")
        widths = [m.width_um for m in self.measurements]
        js = {"image": self.image_path, "date": datetime.now().isoformat(), "params": asdict(self.params),
              "calibration": {"um_per_pixel": self.um_per_pixel},
              "summary": {"count": len(widths), "mean_um": float(np.mean(widths)) if widths else None, "std_um": float(np.std(widths)) if widths else None, "three_sigma_um": float(3 * np.std(widths)) if widths else None},
              "measurements": [asdict(m) for m in self.measurements]}
        json_path = out_dir / f"cd_summary_{stamp}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(js, f, indent=2, ensure_ascii=False)
        img_path = out_dir / f"annotated_{stamp}.png"
        imwrite_unicode(img_path, self.display)
        print(f"💾 JSON saved: {json_path}")
        print(f"💾 annotated image saved: {img_path}")
        self.save_params()

    # ------------------------------------------------------------------
    # 마우스/키보드
    # ------------------------------------------------------------------

    def mouse_callback(self, event, x, y, flags, param):
        self.cursor_screen = (x, y)
        self.shift_pressed = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
        bx0, by0, bx1, by1 = self.image_bounds()
        self.cursor_in_image = bx0 <= x < bx1 and by0 <= y < by1
        if self.img_proc is None:
            return
        if event == cv2.EVENT_MOUSEMOVE:
            self.render()
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            self.start_pt_orig = None
            self.roi_start_orig = None
            self.mode = "measure"
            self.render()
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            if not self.cursor_in_image:
                return
            ox, oy = self.screen_to_orig(x, y)
            self.zoom *= 1.25 if flags > 0 else 1 / 1.25
            self.zoom = max(0.05, min(50.0, self.zoom))
            self.pan_x = ox - x / self.zoom
            self.pan_y = oy - (y - self.top_h) / self.zoom
            self.update_view_cache()
            self.render()
            return
        if event != cv2.EVENT_LBUTTONDOWN or not self.cursor_in_image:
            return
        if self.mode == "roi":
            p = self.screen_to_orig(x, y)
            if self.roi_start_orig is None:
                self.roi_start_orig = p
                print(f"📍 ROI start: ({p[0]:.1f}, {p[1]:.1f})")
            else:
                p0 = self.roi_start_orig
                rx0, ry0 = int(min(p0[0], p[0])), int(min(p0[1], p[1]))
                rx1, ry1 = int(max(p0[0], p[0])), int(max(p0[1], p[1]))
                self.roi_rect = (rx0, ry0, max(1, rx1 - rx0), max(1, ry1 - ry0))
                print(f"✅ ROI set: {self.roi_rect}")
                self.roi_start_orig = None
                self.mode = "measure"
            self.render()
            return
        if self.start_pt_orig is None:
            self.start_pt_orig = self.screen_to_orig(x, y)
            print(f"📍 start: ({self.start_pt_orig[0]:.1f}, {self.start_pt_orig[1]:.1f})")
        else:
            end_screen = self.get_snapped_endpoint_screen()
            end_orig = self.screen_to_orig(*end_screen)
            if self.mode == "calibrate":
                self.manual_calibrate(self.start_pt_orig, end_orig)
                self.mode = "measure"
            else:
                self.measure_between_points_manual(self.start_pt_orig, end_orig)
            self.start_pt_orig = None
        self.render()

    def pan_step(self):
        return max(5, int(80 / max(self.zoom, 0.01)))

    def cycle_edge_method(self):
        methods = ["erf", "gradient", "threshold"]
        try:
            idx = methods.index(self.params.edge_method)
        except ValueError:
            idx = 0
        self.params.edge_method = methods[(idx + 1) % len(methods)]
        print(f"🔍 edge method -> {self.params.edge_method}")
        self.render()

    def print_help(self):
        print("\n" + "=" * 80)
        print("PCB / Wafer Pattern CD Metrology Tool")
        print("=" * 80)
        print("O open image | V save | P profile plot")
        print("K auto calibration | C manual calibration")
        print("B ROI select | X clear ROI")
        print("Click two points to measure CD | SHIFT H/V lock")
        print("G design CD | E edge method erf/gradient/threshold")
        print("L flatten | Q CLAHE | T auto-rotate")
        print("1/2/3/4 channel | Mouse wheel zoom | WASD pan | F fit")
        print("Z clear measurements | ESC quit")
        print("=" * 80)

    def run(self):
        cv2.namedWindow("CD Metrology Tool", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("CD Metrology Tool", self.mouse_callback)
        self.print_help()
        while True:
            cv2.imshow("CD Metrology Tool", self.display)
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if key == 27:
                if self.start_pt_orig is not None or self.roi_start_orig is not None:
                    self.start_pt_orig = None
                    self.roi_start_orig = None
                    self.mode = "measure"
                    self.render()
                    continue
                break
            if key in (ord("o"), ord("O")):
                self.open_image_dialog()
                continue
            if key in (ord("h"), ord("H")):
                self.print_help()
                continue
            if self.img_proc is None:
                continue
            if key in (ord("k"), ord("K")):
                self.auto_calibrate()
            elif key in (ord("c"), ord("C")):
                self.mode = "calibrate"
                self.start_pt_orig = None
                print("📏 manual calibration mode: click two known-distance points")
                self.render()
            elif key in (ord("b"), ord("B")):
                self.mode = "roi"
                self.start_pt_orig = None
                self.roi_start_orig = None
                print("⬚ ROI mode: click two corners")
                self.render()
            elif key in (ord("x"), ord("X")):
                self.roi_rect = None
                print("🧹 ROI cleared")
                self.render()
            elif key in (ord("g"), ord("G")):
                try:
                    self.params.design_um = float(input("Design CD in µm: ").strip())
                    self.render()
                except Exception:
                    print("❌ invalid input")
            elif key in (ord("e"), ord("E")):
                self.cycle_edge_method()
            elif key in (ord("l"), ord("L")):
                self.params.use_flatten = not self.params.use_flatten
                print(f"Flattening -> {self.params.use_flatten}")
                self.apply_preprocess()
            elif key in (ord("q"), ord("Q")):
                self.params.use_clahe = not self.params.use_clahe
                print(f"CLAHE -> {self.params.use_clahe}")
                self.apply_preprocess()
            elif key in (ord("t"), ord("T")):
                self.params.use_auto_rotate = not self.params.use_auto_rotate
                print(f"Auto rotation -> {self.params.use_auto_rotate}")
                self.apply_preprocess()
                self.fit_to_window()
            elif key in (ord("p"), ord("P")):
                self.show_profile_plot(False)
            elif key in (ord("v"), ord("V")):
                self.save_results()
            elif key in (ord("z"), ord("Z")):
                self.measurements.clear()
                self.lines_drawn.clear()
                self.last_profile = None
                print("🗑️ measurements cleared")
                self.render()
            elif key in (ord("f"), ord("F")):
                self.fit_to_window()
            elif key == ord("1"):
                self.ch_idx = 0; self.render()
            elif key == ord("2"):
                self.ch_idx = 1; self.render()
            elif key == ord("3"):
                self.ch_idx = 2; self.render()
            elif key == ord("4"):
                self.ch_idx = 3; self.render()
            elif key in (ord("w"), ord("W"), 82):
                self.pan_y -= self.pan_step(); self.update_view_cache(); self.render()
            elif key in (ord("s"), ord("S"), 84):
                self.pan_y += self.pan_step(); self.update_view_cache(); self.render()
            elif key in (ord("a"), ord("A"), 81):
                self.pan_x -= self.pan_step(); self.update_view_cache(); self.render()
            elif key in (ord("d"), ord("D"), 83):
                self.pan_x += self.pan_step(); self.update_view_cache(); self.render()
        cv2.destroyAllWindows()


def main():
    tool = CDMetrologyTool()
    tool.run()


if __name__ == "__main__":
    main()