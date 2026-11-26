# -*- coding: utf-8 -*-
"""
quality_view.py (재디자인 버전)

sorting_view.py와 동일한 디자인 시스템(Consolas 폰트, 색상, 레이아웃)을 적용하면서
기존 quality_view.py의 모든 기능은 그대로 유지한다.

주요 변경점:
- 우측 패널을 sorting_view 스타일로 재구성
- 결함명 한글 표시 (단선/단락/핀홀/변형)
- FINAL RESULT 박스 (큰 글자 + 색상 상태)
- 클래스별 검출 카운트 LED 표시
- 검출 목록 색상 코드 표시
- 기능 로직(검사 실행, 카메라, 모션 등)은 100% 보존
"""

import subprocess
import sys
import threading
import json
import csv
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk
import numpy as np

from external.alignment.core.config import CD_TOOL_PATH, RESULTS_DIR, check_external_paths
from engines.common import is_image
from quality.camera_capture import CameraCapture
from quality.pipeline import inspect_image
from quality.motion_controller import MotionController


# ────────────────────────────────────────────────────────────
# 디자인 토큰 (home_view 스타일: Deep Blue + White)
# ────────────────────────────────────────────────────────────
BG_MAIN = "#F4F7FB"
WHITE = "#FFFFFF"
NAVY = "#0B1F3A"
BLUE = "#0F4C81"
BLUE_DARK = "#083B66"
GRAY_TEXT = "#5F6B7A"
BORDER = "#D8E1EC"
PALE_BLUE = "#EAF2FB"
PALE_GREEN = "#EAF8EF"
PALE_ORANGE = "#FFF3E8"
PALE_RED = "#FDECEC"

COLOR_TITLE = BLUE
COLOR_OK = "#22A547"
COLOR_OK2 = "#22A547"
COLOR_OK_BORDER = "#9FD8AF"
COLOR_NG = "#D93A3A"
COLOR_WARN = "#E0A000"
COLOR_BTN_BLUE = BLUE
COLOR_BTN_GREEN = "#22A547"
COLOR_BTN_ORANGE = "#D97A2B"
COLOR_BTN_RED = "#C94343"
COLOR_TEXT_DARK = NAVY
FINAL_READY_BLACK = "#111111"
FINAL_RESULT_GREEN = "#22A547"
FINAL_TEXT_BLACK = "#111111"
COLOR_TEXT_MID = GRAY_TEXT
COLOR_TEXT_LIGHT = "#7A8696"
COLOR_BG_WHITE = WHITE
COLOR_BG_PANEL = BG_MAIN
COLOR_BG_MAIN = BG_MAIN
COLOR_BG_STATUS = WHITE
COLOR_BORDER_STATUS = BORDER
COLOR_DIVIDER = BORDER

FONT_SECTION = ("맑은 고딕", 10, "bold")
FONT_BIG_TITLE = ("맑은 고딕", 16, "bold")
FONT_LABEL = ("맑은 고딕", 9)
FONT_LABEL_BOLD = ("맑은 고딕", 9, "bold")
FONT_LABEL_MID = ("맑은 고딕", 10)
FONT_FINAL_RESULT = ("맑은 고딕", 22, "bold")
FONT_FINAL_SMALL = ("맑은 고딕", 8)
FONT_LOG = ("Consolas", 10)
# ────────────────────────────────────────────────────────────
# 결함 클래스 매핑 (영어 → 한글)
# ────────────────────────────────────────────────────────────
CLASS_NAMES = {
    0: "line_break",
    1: "bridge",
    2: "pinhole",
    3: "deformation",
    "0": "line_break",
    "1": "bridge",
    "2": "pinhole",
    "3": "deformation",
}

CLASS_NAMES_KR = {
    0: "line_break",
    1: "bridge",
    2: "pinhole",
    3: "deformation",
}

CLASS_COLORS_BGR = {
    0: (0, 0, 255),       # red - 단선
    1: (255, 0, 255),     # magenta - 단락
    2: (0, 165, 255),     # orange - 핀홀
    3: (0, 255, 255),     # yellow - 변형
}

# UI용 클래스 색상 (LED, 검출목록 등) - RGB hex
CLASS_COLORS_HEX = {
    # 결과 이미지 bbox/라벨 색상과 동일한 계열로 통일
    0: "#FF1E1E",  # line_break: red
    1: "#DC3CDC",  # bridge: purple
    2: "#28D2FF",  # pinhole: sky/cyan
    3: "#FFE600",  # deformation: yellow
}


# ────────────────────────────────────────────────────────────
# 이미지 처리 유틸리티 (기존 로직 그대로 유지)
# ────────────────────────────────────────────────────────────
def read_image(path):
    data = np.fromfile(str(path), np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def frame_to_photo(img, max_w=920, max_h=640):
    if img is None:
        img = np.zeros((500, 700, 3), np.uint8)
    h, w = img.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("image encode failed")
    return tk.PhotoImage(data=buf.tobytes())


def frame_to_photo_with_meta(img, max_w=920, max_h=640):
    if img is None:
        img = np.zeros((500, 700, 3), np.uint8)
    h, w = img.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("image encode failed")
    return tk.PhotoImage(data=buf.tobytes()), scale, nw, nh


def defect_crop_to_photo(img, max_w=680, max_h=620, min_scale=1.0, max_scale=6.0):
    if img is None or img.size == 0:
        img = np.zeros((240, 320, 3), np.uint8)
    h, w = img.shape[:2]
    fit_scale = min(max_w / max(w, 1), max_h / max(h, 1))
    scale = max(min_scale, min(fit_scale, max_scale))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("image encode failed")
    return tk.PhotoImage(data=buf.tobytes()), scale, nw, nh


def clamp_box_xyxy(box, w, h):
    if box is None or len(box) < 4:
        return None
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def yolo_to_xyxy(cx, cy, bw, bh, w, h):
    cx, cy, bw, bh = map(float, [cx, cy, bw, bh])
    x1 = (cx - bw / 2.0) * w
    y1 = (cy - bh / 2.0) * h
    x2 = (cx + bw / 2.0) * w
    y2 = (cy + bh / 2.0) * h
    return clamp_box_xyxy([x1, y1, x2, y2], w, h)


def draw_detections_on_image(image_bgr, detections):
    """
    결과 이미지 위에 bbox와 class/conf를 크게 표시한다.

    수정 사항:
    - 라벨링 글씨를 더 크게 표시
    - bbox를 더 두껍게 표시
    - 클래스마다 bbox/label 색상을 확실히 다르게 표시
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]

    # OpenCV 색상은 BGR 순서
    # class_id 기준:
    # 0 line_break  : 빨강
    # 1 bridge      : 보라
    # 2 pinhole     : 하늘색
    # 3 deformation : 노랑
    class_box_colors = {
        0: (30, 30, 255),      # red
        1: (220, 60, 220),     # purple
        2: (255, 210, 40),     # cyan / sky blue
        3: (0, 230, 255),      # yellow
    }

    class_label_colors = {
        0: (80, 80, 255),      # light red
        1: (235, 120, 235),    # light purple
        2: (255, 235, 80),     # light cyan
        3: (80, 245, 255),     # light yellow
    }

    for det in detections:
        box = clamp_box_xyxy(det.get("bbox"), w, h)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        class_id = det.get("class_id", None)

        try:
            cid = int(class_id)
        except Exception:
            cid = -1

        box_color = class_box_colors.get(cid, (0, 165, 255))
        label_bg = class_label_colors.get(cid, box_color)

        cls_name = get_class_name_kr(class_id)
        conf = det.get("conf", None)

        if conf is not None:
            try:
                label = f"{cls_name} {float(conf):.2f}"
            except Exception:
                label = f"{cls_name}"
        else:
            label = f"{cls_name}"

        font = cv2.FONT_HERSHEY_SIMPLEX

        # 핵심 조정값: 더 크게
        font_scale = 1.28
        text_thickness = 4
        box_thickness = 6
        pad = 11

        # bbox 표시
        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, box_thickness)

        # 라벨 배경 위치 계산
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

        tx = x1
        ty = y1 - 12

        # 위쪽 공간 부족하면 bbox 아래쪽으로 표시
        if ty - th - baseline < 0:
            ty = y1 + th + baseline + 12

        # 오른쪽으로 잘리면 왼쪽으로 당김
        if tx + tw + pad * 2 >= w:
            tx = max(0, w - tw - pad * 2 - 3)

        # 아래로 잘리면 위로 올림
        if ty + baseline + 6 >= h:
            ty = max(th + baseline + 6, h - baseline - 8)

        bg_x1 = max(0, tx)
        bg_y1 = max(0, ty - th - baseline - 6)
        bg_x2 = min(w - 1, tx + tw + pad * 2)
        bg_y2 = min(h - 1, ty + baseline + 6)

        # 라벨 배경
        overlay = out.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), label_bg, -1)
        out = cv2.addWeighted(overlay, 0.92, out, 0.08, 0)

        # 라벨 글씨
        cv2.putText(
            out,
            label,
            (tx + pad, ty),
            font,
            font_scale,
            (10, 10, 10),
            text_thickness,
            cv2.LINE_AA,
        )

    return out


def open_folder(path):
    path = Path(path)
    if path.exists():
        subprocess.Popen(["explorer", str(path)])


def get_class_name_kr(class_id):
    """클래스 ID → 영어 결함명"""
    try:
        return CLASS_NAMES_KR.get(int(class_id), f"class{class_id}")
    except Exception:
        return "defect"


# ════════════════════════════════════════════════════════════
# QualityView - sorting_view 스타일 적용
# ════════════════════════════════════════════════════════════
class QualityView(tk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.configure(bg=COLOR_BG_MAIN)
        # 메인 창 크기 조정
        # 너무 큰 전체화면이 아니라, 검사 화면이 한눈에 들어오는 중간 크기로 설정
        try:
            self.master.geometry("1680x980")
            self.master.minsize(1500, 900)
            self.master.configure(bg=BG_MAIN)
        except Exception:
            pass


        # ── 상태 변수 (기존 그대로) ─────────────────────────────
        self.selected_path = None
        self.camera_photo = None
        self.result_photo = None
        self.boogi_photo = None
        self.result_paths = []
        self.result_items = []
        self.last_result = None
        self.last_elapsed_sec = None

        self.result_original_bgr = None
        self.result_display_bgr = None
        self.result_detections = []
        self.result_canvas_photo = None
        self.result_canvas_scale = 1.0
        self.result_canvas_offset = (0, 0)
        self.result_canvas_image_id = None

        self.running = False
        self.camera = None
        self.motion = None
        self.quadrant_input_mode = False
        self.quadrant_input_buffer = ""
        self.last_frame = None
        self.current_camera_frame = None
        self.camera_loop_on = False

        # 클래스별 LED 위젯 저장
        self.class_leds = {}
        self.class_count_labels = {}

        # tk 변수
        self.conf_var = tk.StringVar(value="0.05")  # 기존 그대로
        self.pad_var = tk.StringVar(value="4")
        self.motion_step_var = tk.StringVar(value="1.0")
        self.status_var = tk.StringVar(value="READY")
        self.path_var = tk.StringVar(value="선택된 이미지 없음")

        # UI 빌드
        self._build_ui()
        self._bind_keys()
        self.log_external_status()

    # ────────────────────────────────────────────────────────
    # UI 헬퍼 (sorting_view 스타일)
    # ────────────────────────────────────────────────────────
    def _lab(self, parent, text="", fg=COLOR_TEXT_DARK, bg=COLOR_BG_WHITE,
             font=FONT_LABEL, anchor="w"):
        return tk.Label(parent, text=text, fg=fg, bg=bg, font=font,
                        anchor=anchor, padx=0, pady=0)

    def _led(self, parent, name, row, col, key, name_font=FONT_LABEL):
        dot = tk.Canvas(parent, width=13, height=13, bg=COLOR_BG_WHITE,
                        highlightthickness=0)
        dot.grid(row=row, column=col, sticky="w", padx=(0, 4), pady=2)
        oid = dot.create_oval(2, 2, 11, 11, fill=COLOR_NG, outline="#d0d0d0")

        txt = self._lab(parent, name, font=name_font, anchor="w")
        txt.grid(row=row, column=col + 1, sticky="w", padx=(0, 12), pady=2)
        return dot, oid

    def _btn(self, parent, text, bg, command, row, col, colspan=1, padx=2, pady=3):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg="white",
            activebackground=bg,
            activeforeground="white",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=FONT_LABEL_BOLD,
            anchor="center",
            cursor="hand2",
            padx=8,
            pady=6,
        )
        btn.grid(row=row, column=col, columnspan=colspan, sticky="ew",
                 padx=padx, pady=pady)
        return btn

    def _top_btn(self, parent, text, command):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=WHITE,
            fg=NAVY,
            activebackground=PALE_BLUE,
            activeforeground=BLUE_DARK,
            relief="solid",
            bd=1,
            highlightthickness=0,
            font=FONT_LABEL_BOLD,
            cursor="hand2",
            padx=12,
            pady=7,
        )
        return btn


    def _assets_dir(self):
        return Path(__file__).resolve().parents[1] / "assets"

    def _find_asset(self, names):
        assets = self._assets_dir()

        for name in names:
            p = assets / name
            if p.exists():
                return p

        if assets.exists():
            lower_names = {name.lower() for name in names}
            for p in assets.iterdir():
                if p.name.lower() in lower_names:
                    return p

        return None

    def _load_boogi(self):
        """
        품질판정 화면 오른쪽 상단 상상부기 이미지 로드.
        assets/sangsangboogi.webp, png, jpg 자동 인식.
        """
        try:
            boogi_path = self._find_asset([
                "sangsangboogi.webp",
                "sangsangboogi.WEBP",
                "sangsangboogi.png",
                "sangsangboogi.PNG",
                "sangsangboogi.jpg",
                "sangsangboogi.JPG",
                "sangsangboogi.jpeg",
                "sangsangboogi.JPEG",
                "boogi.webp",
                "boogi.WEBP",
                "boogi.png",
                "boogi.PNG",
                "boogi.jpg",
                "boogi.JPG",
            ])

            if boogi_path is None:
                print("[QUALITY] boogi image not found in assets")
                return None

            img = Image.open(boogi_path).convert("RGBA")
            img.thumbnail((68, 68), Image.LANCZOS)

            self.boogi_photo = ImageTk.PhotoImage(img)
            print(f"[QUALITY] boogi loaded: {boogi_path}")
            return self.boogi_photo

        except Exception as exc:
            print("[QUALITY] boogi load failed:", exc)
            return None


    def _set_led(self, dot_oid, state):
        """LED 색상 변경. state: 'ok', 'warn', 'ng', 'off'"""
        dot, oid = dot_oid
        color_map = {
            "ok": COLOR_OK,
            "warn": COLOR_WARN,
            "ng": COLOR_NG,
            "off": "#c0c0c0",
        }
        dot.itemconfigure(oid, fill=color_map.get(state, COLOR_NG))

    # ────────────────────────────────────────────────────────
    # UI 빌드 (메인 레이아웃)
    # ────────────────────────────────────────────────────────
    def _build_ui(self):
        self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=1)

        # ── 상단 헤더 ───────────────────────────────────────
        header = tk.Frame(
            self,
            bg=WHITE,
            height=86,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.columnconfigure(1, weight=1)

        title_box = tk.Frame(header, bg=WHITE)
        title_box.grid(row=0, column=0, sticky="w", padx=24, pady=14)

        tk.Label(
            title_box,
            text="Hansung University Capstone Design",
            font=("맑은 고딕", 11, "bold"),
            fg=BLUE,
            bg=WHITE,
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="PCB Quality Inspection",
            font=("맑은 고딕", 19, "bold"),
            fg=NAVY,
            bg=WHITE,
        ).pack(anchor="w", pady=(2, 0))


        # 오른쪽 상단 상상부기 강제 표시
        try:
            boogi = self._load_boogi()
            if boogi is not None:
                self.quality_boogi_label = tk.Label(
                    header,
                    image=boogi,
                    bg=WHITE,
                    bd=0,
                    highlightthickness=0,
                )
                self.quality_boogi_label.place(relx=0.985, rely=0.5, anchor="e")
                self.quality_boogi_label.lift()
        except Exception as exc:
            print("[QUALITY] boogi header display failed:", exc)

        top = tk.Frame(self, bg=BG_MAIN)
        top.grid(row=1, column=0, sticky="ew", padx=12, pady=(10, 8))
        top.columnconfigure(8, weight=1)

        self._top_btn(top, "처음 화면", self.leave_view).grid(row=0, column=0, padx=4)
        self._top_btn(top, "이미지 선택", self.select_image).grid(row=0, column=1, padx=4)
        self._top_btn(top, "폴더 선택", self.select_folder).grid(row=0, column=2, padx=4)
        self._top_btn(top, "선택 이미지 판정", lambda: self.run_inspection("rule_ai", force_camera_capture=False)).grid(row=0, column=3, padx=4)
        self._top_btn(top, "카메라 시작", self.start_camera).grid(row=0, column=4, padx=4)
        self._top_btn(top, "촬영 및 판정", self.capture_and_inspect).grid(row=0, column=5, padx=4)
        self._top_btn(top, "초기화", self.clear).grid(row=0, column=6, padx=4)
        tk.Label(
            top, textvariable=self.path_var, bg=BG_MAIN, fg=GRAY_TEXT,
            font=FONT_LABEL_BOLD, anchor="w"
        ).grid(row=0, column=8, sticky="ew", padx=(12, 4))

        # ── 메인 영역 ────────────────────────────────────────
        main = tk.Frame(self, bg=BG_MAIN)
        main.grid(row=2, column=0, sticky="nsew", padx=12, pady=(10, 18))
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        # 왼쪽: 카메라 + 결과 이미지 (좌우 분할)
        viewer = tk.Frame(main, bg=BG_MAIN)
        viewer.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        viewer.columnconfigure(0, weight=1, uniform="viewer")
        viewer.columnconfigure(1, weight=1, uniform="viewer")
        viewer.rowconfigure(0, weight=1)

        camera_box = tk.LabelFrame(
            viewer, text="실시간 카메라 / 입력 이미지",
            font=("맑은 고딕", 10, "bold"), fg=NAVY, bg=WHITE,
            bd=1, relief="solid", labelanchor="n"
        )
        camera_box.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        camera_box.columnconfigure(0, weight=1)
        camera_box.rowconfigure(0, weight=1)
        self.camera_label = tk.Label(
            camera_box,
            text="카메라 시작 또는 이미지 선택",
            bg="#111111",
            fg="white",
            anchor="center",
            font=("맑은 고딕", 14, "bold"),
        )
        self.camera_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        result_image_box = tk.LabelFrame(
            viewer, text="판정 결과 이미지",
            font=("맑은 고딕", 10, "bold"), fg=NAVY, bg=WHITE,
            bd=1, relief="solid", labelanchor="n"
        )
        result_image_box.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        result_image_box.columnconfigure(0, weight=1)
        result_image_box.rowconfigure(0, weight=1)
        self.result_canvas = tk.Canvas(
            result_image_box,
            bg="#111111",
            highlightthickness=0,
            cursor="crosshair",
        )
        self.result_canvas.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.result_canvas.bind("<Button-1>", self.on_result_canvas_click)
        self.result_canvas.bind("<Double-Button-1>", self.on_result_canvas_click)

        # ── 오른쪽: 스크롤 가능한 정보 패널 ───────────────────
        side_shell = tk.Frame(main, bg=WHITE, width=390, highlightthickness=1, highlightbackground=BORDER)
        side_shell.grid(row=0, column=1, sticky="ns")
        side_shell.grid_propagate(False)
        side_shell.configure(width=390)
        side_shell.rowconfigure(0, weight=1)
        side_shell.columnconfigure(0, weight=1)

        self.side_canvas = tk.Canvas(
            side_shell,
            bg=WHITE,
            highlightthickness=0,
            width=370,
        )
        self.side_scrollbar = ttk.Scrollbar(
            side_shell, orient="vertical",
            command=self.side_canvas.yview)
        self.side_canvas.configure(yscrollcommand=self.side_scrollbar.set)
        self.side_canvas.grid(row=0, column=0, sticky="nsew")
        self.side_scrollbar.grid(row=0, column=1, sticky="ns")

        self.right_panel = tk.Frame(self.side_canvas, bg=WHITE)
        self.side_window = self.side_canvas.create_window((0, 0), window=self.right_panel, anchor="nw")

        def _update_scroll_region(event=None):
            self.side_canvas.configure(scrollregion=self.side_canvas.bbox("all"))

        def _sync_inner_width(event=None):
            self.side_canvas.itemconfigure(self.side_window, width=event.width)
            self.side_canvas.configure(scrollregion=self.side_canvas.bbox("all"))

        self.right_panel.bind("<Configure>", _update_scroll_region)
        self.side_canvas.bind("<Configure>", _sync_inner_width)

        def _on_mousewheel(event):
            try:
                delta = int(-1 * (event.delta / 120))
            except Exception:
                delta = 0
            if delta != 0:
                self.side_canvas.yview_scroll(delta, "units")

        self.side_canvas.bind("<Enter>", lambda e: self.bind_all("<MouseWheel>", _on_mousewheel))
        self.side_canvas.bind("<Leave>", lambda e: self.unbind_all("<MouseWheel>"))

        self._build_right_panel()

        # ── 하단 로그 제거 버전 ────────────────────────────────
        # 화면에서는 로그 패널을 표시하지 않는다.
        # 단, 기존 log() 함수가 self.log_text에 계속 접근하므로
        # 보이지 않는 Text 위젯만 만들어 기능 호환을 유지한다.
        self.log_text = tk.Text(self, height=1)
        self.log_text.grid_remove()

    # ────────────────────────────────────────────────────────
    # 우측 패널 (sorting_view 스타일)
    # ────────────────────────────────────────────────────────
    def _build_right_panel(self):
        p = self.right_panel
        for c in range(4):
            p.columnconfigure(c, weight=1)

        row = 0

        # ── 제목 ─────────────────────────────────────────────
        self._lab(p, "PCB QUALITY INSPECTION", fg=COLOR_TITLE,
                  bg=WHITE, font=FONT_BIG_TITLE).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(5, 2))
        row += 1

        tk.Frame(p, height=1, bg=COLOR_DIVIDER).grid(
            row=row, column=0, columnspan=4, sticky="ew")
        row += 1

        # ── 모드 정보 ────────────────────────────────────────
        self.mode_label = self._lab(p, "MODE AI+RULE | CONF 0.05",
                                    bg=WHITE, font=FONT_LABEL)
        self.mode_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self.file_label = self._lab(p, "FILE  -", fg=COLOR_TEXT_MID,
                                    bg=WHITE, font=FONT_LABEL)
        self.file_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self.elapsed_label = self._lab(p, "TIME  -", fg=COLOR_TEXT_LIGHT,
                                       bg=WHITE, font=FONT_LABEL)
        self.elapsed_label.grid(row=row, column=0, columnspan=4, sticky="ew",
                                padx=6, pady=(0, 5))
        row += 1

        # ── 시스템 상태 LED ──────────────────────────────────
        led_box = tk.Frame(p, bg=WHITE)
        led_box.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        for c in range(8):
            led_box.columnconfigure(c, weight=1)

        self.sys_leds = {}
        self.sys_leds["camera"] = self._led_panel(led_box, "CAMERA", 0, 0)
        self.sys_leds["model"] = self._led_panel(led_box, "MODEL", 0, 2)
        self.sys_leds["motion"] = self._led_panel(led_box, "MOTION", 0, 4)
        self.sys_leds["rule"] = self._led_panel(led_box, "RULE", 0, 6)
        row += 1

        # ── STATUS 박스 ──────────────────────────────────────
        status = tk.Frame(p, bg=COLOR_BG_STATUS,
                          highlightbackground=COLOR_BORDER_STATUS,
                          highlightthickness=1)
        status.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        status.columnconfigure(1, weight=1)
        self._lab(status, "STATUS", fg=COLOR_TEXT_MID, bg=COLOR_BG_STATUS,
                  font=FONT_LABEL_MID).grid(row=0, column=0, sticky="w",
                                            padx=(8, 18), pady=8)
        self.status_label = self._lab(status, "READY", bg=COLOR_BG_STATUS,
                                      font=FONT_LABEL_BOLD)
        self.status_label.grid(row=0, column=1, sticky="w", pady=5)
        row += 1

        # ── FINAL RESULT 박스 ────────────────────────────────
        self.final_box = tk.Frame(p, bg=COLOR_BG_WHITE, highlightthickness=2,
                                  highlightbackground=FINAL_READY_BLACK)
        self.final_box.grid(row=row, column=0, columnspan=4, sticky="ew",
                            padx=6, pady=(0, 5))
        self.final_box.configure(height=110)
        self.final_box.grid_propagate(False)

        self._lab(self.final_box, "FINAL RESULT", fg=COLOR_TEXT_LIGHT,
                  bg=COLOR_BG_WHITE, font=FONT_LABEL).place(x=10, y=7)
        self.final_label = self._lab(self.final_box, "READY",
                                     fg=FINAL_READY_BLACK, bg=COLOR_BG_WHITE,
                                     font=FONT_FINAL_RESULT)
        self.final_label.place(x=10, y=30)
        self.final_detail_label = self._lab(self.final_box, "",
                                            fg=COLOR_TEXT_MID, bg=COLOR_BG_WHITE,
                                            font=FONT_LABEL)
        self.final_detail_label.place(x=10, y=78)
        row += 1

        # ── 결함 분포 (클래스별 카운트) ──────────────────────
        self._lab(p, "DEFECTION", fg=COLOR_TITLE,
                  bg=WHITE, font=FONT_SECTION).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(3, 0))
        row += 1

        class_grid = tk.Frame(p, bg=WHITE)
        class_grid.grid(row=row, column=0, columnspan=4, sticky="ew",
                        padx=6, pady=(2, 5))
        # 2x2 배치 - 2개 컬럼만 사용
        class_grid.columnconfigure(0, weight=1)
        class_grid.columnconfigure(1, weight=1)

        # 2x2 그리드 위치 매핑
        # 0: (0,0)  1: (0,1)
        # 2: (1,0)  3: (1,1)
        positions = {
            0: (0, 0),
            1: (0, 1),
            2: (1, 0),
            3: (1, 1),
        }

        for cid in [0, 1, 2, 3]:
            r, c = positions[cid]
            cell = tk.Frame(class_grid, bg=WHITE)
            cell.grid(row=r, column=c, sticky="ew", padx=4, pady=2)

            dot = tk.Canvas(cell, width=14, height=14, bg=WHITE,
                            highlightthickness=0)
            dot.pack(side="left", padx=(0, 5))
            oid = dot.create_oval(2, 2, 12, 12,
                                  fill=CLASS_COLORS_HEX[cid],
                                  outline="#d0d0d0")
            self.class_leds[cid] = (dot, oid)

            name_label = self._lab(cell, get_class_name_kr(cid),
                                   fg=COLOR_TEXT_DARK, bg=WHITE,
                                   font=FONT_LABEL_BOLD)
            name_label.pack(side="left")

            count_label = self._lab(cell, "  0",
                                    fg=COLOR_TEXT_MID, bg=WHITE,
                                    font=FONT_LABEL_BOLD)
            count_label.pack(side="right", padx=(0, 6))
            self.class_count_labels[cid] = count_label

        row += 1

        tk.Frame(p, height=1, bg=COLOR_BORDER_STATUS).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 3))
        row += 1

        # ── 검사 실행 ────────────────────────────────────────
        self._lab(p, "INSPECTION CONTROL", fg=COLOR_TEXT_DARK,
                  bg=WHITE, font=FONT_SECTION).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        btn_frame = tk.Frame(p, bg=WHITE)
        btn_frame.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 5))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        self._btn(btn_frame, "RULE ONLY", COLOR_BTN_BLUE,
                  lambda: self.run_inspection("rule_only", force_camera_capture=True), 0, 0)
        self._btn(btn_frame, "AI ONLY", COLOR_BTN_BLUE,
                  lambda: self.run_inspection("ai_only", force_camera_capture=True), 0, 1)
        self._btn(btn_frame, "RULE → AI 판정", COLOR_BTN_GREEN,
                  lambda: self.run_inspection("rule_ai", force_camera_capture=True), 1, 0, colspan=2)
        self._btn(btn_frame, "결과 폴더 열기", COLOR_BTN_ORANGE,
                  lambda: open_folder(RESULTS_DIR), 2, 0, colspan=2)
        row += 1

        tk.Frame(p, height=1, bg=COLOR_BORDER_STATUS).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 3))
        row += 1

        # ── 판정 설정 ────────────────────────────────────────
        self._lab(p, "SETTINGS", fg=COLOR_TITLE, bg=WHITE,
                  font=FONT_SECTION).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        setting_frame = tk.Frame(p, bg=WHITE)
        setting_frame.grid(row=row, column=0, columnspan=4, sticky="ew",
                           padx=6, pady=(2, 5))
        setting_frame.columnconfigure(1, weight=1)
        setting_frame.columnconfigure(3, weight=1)

        self._lab(setting_frame, "CONF", fg=COLOR_TEXT_MID,
                  bg=WHITE, font=FONT_LABEL).grid(
            row=0, column=0, sticky="w", padx=(0, 4))
        tk.Entry(setting_frame, textvariable=self.conf_var, width=8,
                 font=FONT_LABEL, bg=COLOR_BG_WHITE, relief="solid", bd=1).grid(
            row=0, column=1, sticky="w", padx=(0, 12))

        self._lab(setting_frame, "PAD", fg=COLOR_TEXT_MID,
                  bg=WHITE, font=FONT_LABEL).grid(
            row=0, column=2, sticky="w", padx=(0, 4))
        tk.Entry(setting_frame, textvariable=self.pad_var, width=8,
                 font=FONT_LABEL, bg=COLOR_BG_WHITE, relief="solid", bd=1).grid(
            row=0, column=3, sticky="w")

        self._btn(setting_frame, "CD 도구 열기", COLOR_BTN_BLUE,
                  self.open_cd_tool, 1, 0, colspan=4)
        row += 1

        tk.Frame(p, height=1, bg=COLOR_BORDER_STATUS).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 3))
        row += 1

        # ── STAGE 컨트롤 ─────────────────────────────────────
        self._lab(p, "STAGE CONTROL", fg=COLOR_TITLE,
                  bg=WHITE, font=FONT_SECTION).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        stage_frame = tk.Frame(p, bg=WHITE)
        stage_frame.grid(row=row, column=0, columnspan=4, sticky="ew",
                         padx=6, pady=(2, 5))
        for c in range(4):
            stage_frame.columnconfigure(c, weight=1)

        self._btn(stage_frame, "Connect Arduino", COLOR_BTN_GREEN,
                  self.connect_motion, 0, 0, colspan=4)

        self._lab(stage_frame, "STEP(mm)", fg=COLOR_TEXT_MID,
                  bg=WHITE, font=FONT_LABEL).grid(
            row=1, column=0, sticky="w", padx=2)
        tk.Entry(stage_frame, textvariable=self.motion_step_var, width=6,
                 font=FONT_LABEL, bg=COLOR_BG_WHITE, relief="solid", bd=1).grid(
            row=1, column=1, sticky="ew", padx=2)
        self._btn(stage_frame, "Apply", COLOR_BTN_BLUE,
                  self.apply_motion_step, 1, 2, colspan=2)

        self._btn(stage_frame, "Q1", COLOR_BTN_BLUE,
                  lambda: self.move_quadrant_button("1q"), 2, 0)
        self._btn(stage_frame, "Q2", COLOR_BTN_BLUE,
                  lambda: self.move_quadrant_button("2q"), 2, 1)
        self._btn(stage_frame, "Q3", COLOR_BTN_BLUE,
                  lambda: self.move_quadrant_button("3q"), 2, 2)
        self._btn(stage_frame, "Q4", COLOR_BTN_BLUE,
                  lambda: self.move_quadrant_button("4q"), 2, 3)

        self._btn(stage_frame, "Set Origin", COLOR_BTN_ORANGE,
                  self.motion_set_origin, 3, 0, colspan=2)
        self._btn(stage_frame, "Home", COLOR_BTN_GREEN,
                  self.motion_go_origin, 3, 2, colspan=2)

        self._btn(stage_frame, "Restart Camera", COLOR_BTN_RED,
                  self.restart_camera, 4, 0, colspan=4)

        self._lab(stage_frame, "Keyboard: W/A/S/D move",
                  fg=COLOR_TEXT_LIGHT, bg=WHITE,
                  font=FONT_LABEL).grid(
            row=5, column=0, columnspan=4, sticky="ew", pady=(3, 0))
        row += 1

        tk.Frame(p, height=1, bg=COLOR_BORDER_STATUS).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 3))
        row += 1

        # ── 검출 목록 ────────────────────────────────────────
        self._lab(p, "DETECTION LIST", fg=COLOR_TITLE,
                  bg=WHITE, font=FONT_SECTION).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        list_frame = tk.Frame(p, bg=WHITE)
        list_frame.grid(row=row, column=0, columnspan=4, sticky="ew",
                        padx=6, pady=(2, 5))
        list_frame.columnconfigure(0, weight=1)
        self.result_list = tk.Listbox(
            list_frame, height=8, font=FONT_LABEL,
            bg=COLOR_BG_WHITE, fg=COLOR_TEXT_DARK,
            selectbackground=COLOR_BTN_BLUE, selectforeground="white",
            relief="solid", bd=1, highlightthickness=0)
        self.result_list.grid(row=0, column=0, sticky="ew")
        self.result_list.bind("<<ListboxSelect>>", self.on_result_select)

    def _led_panel(self, parent, name, row, col):
        """우측 패널 시스템 상태 LED (배경이 COLOR_BG_PANEL)"""
        dot = tk.Canvas(parent, width=13, height=13, bg=WHITE,
                        highlightthickness=0)
        dot.grid(row=row, column=col, sticky="w", padx=(0, 4), pady=2)
        oid = dot.create_oval(2, 2, 11, 11, fill=COLOR_NG, outline="#d0d0d0")

        txt = self._lab(parent, name, fg=COLOR_TEXT_DARK,
                        bg=WHITE, font=FONT_LABEL)
        txt.grid(row=row, column=col + 1, sticky="w", padx=(0, 12), pady=2)
        return dot, oid

    # ────────────────────────────────────────────────────────
    # 키 바인딩 (기존 그대로)
    # ────────────────────────────────────────────────────────
    def _bind_keys(self):
        self.bind_all("<KeyPress-u>", self.toggle_undistort_mode)
        self.bind_all("<KeyPress-U>", self.toggle_undistort_mode)
        self.bind_all("<KeyPress-z>", lambda e: self.motion_set_origin())
        self.bind_all("<KeyPress-Z>", lambda e: self.motion_set_origin())
        self.bind_all("<KeyPress-h>", lambda e: self.motion_go_origin())
        self.bind_all("<KeyPress-H>", lambda e: self.motion_go_origin())
        self.bind_all("<KeyPress-y>", lambda e: self.start_quadrant_input())
        self.bind_all("<KeyPress-Y>", lambda e: self.start_quadrant_input())
        self.bind_all("<KeyPress-1>", lambda e: self.handle_quadrant_key("1"))
        self.bind_all("<KeyPress-2>", lambda e: self.handle_quadrant_key("2"))
        self.bind_all("<KeyPress-3>", lambda e: self.handle_quadrant_key("3"))
        self.bind_all("<KeyPress-4>", lambda e: self.handle_quadrant_key("4"))
        self.bind_all("<KeyPress-q>", lambda e: self.handle_quadrant_key("q"))
        self.bind_all("<KeyPress-Q>", lambda e: self.handle_quadrant_key("q"))
        self.bind_all("<Return>", lambda e: self.handle_quadrant_key("ENTER"))
        self.bind_all("<Escape>", lambda e: self.handle_quadrant_key("ESC"))
        self.bind_all("<BackSpace>", lambda e: self.handle_quadrant_key("BACK"))
        # 장비 좌표계 보정: 실제 이동이 반대로 되어 있어 키 입력을 반대 방향으로 매핑
        # W -> down, S -> up, A -> right, D -> left
        self.bind_all("<KeyPress-w>", lambda e: self.motion_move("s"))
        self.bind_all("<KeyPress-a>", lambda e: self.motion_move("d"))
        self.bind_all("<KeyPress-s>", lambda e: self.handle_quadrant_key_or_move("w"))
        self.bind_all("<KeyPress-d>", lambda e: self.motion_move("a"))
        self.bind_all("<KeyPress-W>", lambda e: self.motion_move("s"))
        self.bind_all("<KeyPress-A>", lambda e: self.motion_move("d"))
        self.bind_all("<KeyPress-S>", lambda e: self.handle_quadrant_key_or_move("w"))
        self.bind_all("<KeyPress-D>", lambda e: self.motion_move("a"))

    # ────────────────────────────────────────────────────────
    # 결과 표시 헬퍼 (한글화 + 색상)
    # ────────────────────────────────────────────────────────
    def _format_elapsed_for_final(self):
        """FINAL RESULT 큰 글자 옆에 표시할 검사 시간 문자열."""
        try:
            if self.last_elapsed_sec is None:
                return ""
            return f"  |  {float(self.last_elapsed_sec):.2f}s"
        except Exception:
            return ""

    def _set_final_result(self, defect_count, class_counts=None):
        """
        FINAL RESULT 박스 업데이트.

        표시 방식:
        - NG/PASS 대신 '검사완료 : X'
        - 세부 결함 개수는 아래 detail에 표시
        """
        try:
            defect_count = int(defect_count)
        except Exception:
            defect_count = 0

        elapsed_text = self._format_elapsed_for_final()

        if defect_count == 0:
            self.final_label.configure(text=f"검사완료 : 0{elapsed_text}", fg=FINAL_RESULT_GREEN)
            self.final_box.configure(highlightbackground=FINAL_RESULT_GREEN)
            self.final_detail_label.configure(text="no defect")
        else:
            self.final_label.configure(text=f"검사완료 : {defect_count}{elapsed_text}", fg=FINAL_RESULT_GREEN)
            self.final_box.configure(highlightbackground=FINAL_RESULT_GREEN)

            if class_counts:
                parts = []
                for cid in [0, 1, 2, 3]:
                    cnt = class_counts.get(cid, 0)
                    if cnt > 0:
                        parts.append(f"{get_class_name_kr(cid)} {cnt}")
                self.final_detail_label.configure(text=" / ".join(parts) if parts else "")
            else:
                self.final_detail_label.configure(text="")

        if class_counts:
            for cid in [0, 1, 2, 3]:
                cnt = class_counts.get(cid, 0)
                self.class_count_labels[cid].configure(text=f"  {cnt}")
        else:
            for cid in [0, 1, 2, 3]:
                self.class_count_labels[cid].configure(text="  0")

    def _reset_final_result(self):
        self.last_elapsed_sec = None
        # READY 상태는 항상 검정색으로 고정
        self.final_label.configure(text="READY", fg=FINAL_READY_BLACK)
        self.final_box.configure(highlightbackground=FINAL_READY_BLACK)
        self.final_detail_label.configure(text="")
        for cid in [0, 1, 2, 3]:
            self.class_count_labels[cid].configure(text="  0")

    # ────────────────────────────────────────────────────────
    # 기존 기능 (로직 그대로 유지)
    # ────────────────────────────────────────────────────────
    def leave_view(self):
        for key in ["u", "U", "w", "a", "s", "d", "W", "A", "S", "D",
                    "z", "Z", "h", "H", "y", "Y",
                    "1", "2", "3", "4", "q", "Q"]:
            self.unbind_all(f"<KeyPress-{key}>")
        self.unbind_all("<Return>")
        self.unbind_all("<Escape>")
        self.unbind_all("<BackSpace>")
        self.stop_motion()
        self.stop_camera()
        self.app.show_home()

    def log(self, msg):
        """
        내부 로그 기록.
        현재 UI에서는 하단 로그 패널을 표시하지 않지만,
        기존 파이프라인 호환을 위해 숨김 Text 위젯에는 기록한다.
        """
        try:
            print(msg)
        except Exception:
            pass

        try:
            self.log_text.insert("end", str(msg) + "\n")
            self.log_text.see("end")
        except Exception:
            pass

    def _append_log(self, msg):
        self.log_text.insert("end", str(msg).rstrip() + "\n")
        self.log_text.see("end")

    def log_external_status(self):
        self.log("=" * 70)
        self.log("[SYSTEM] 외부 경로 점검")
        for name, ok in check_external_paths().items():
            self.log(f"[SYSTEM] {name}: {'OK' if ok else 'MISSING'}")
            if name == "model" and "model" in self.sys_leds:
                self._set_led(self.sys_leds["model"], "ok" if ok else "ng")
            if name == "rule" and "rule" in self.sys_leds:
                self._set_led(self.sys_leds["rule"], "ok" if ok else "ng")

    def select_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                       ("All", "*.*")])
        if path:
            self.selected_path = Path(path)
            self.path_var.set(str(self.selected_path))
            self.file_label.configure(text=f"FILE  {self.selected_path.name}")
            self.show_image(self.selected_path)
            self.clear_result_only()
            self.log(f"[SELECT] {self.selected_path}")

    def select_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.selected_path = Path(path)
            self.path_var.set(str(self.selected_path))
            first = self.find_first_image(self.selected_path)
            if first:
                self.show_image(first)
                self.file_label.configure(text=f"FILE  {first.name}")
            self.clear_result_only()
            self.log(f"[SELECT FOLDER] {self.selected_path}")

    def find_first_image(self, folder):
        for item in sorted(Path(folder).rglob("*")):
            if item.is_file() and is_image(item):
                return item
        return None

    def show_image(self, path):
        img = read_image(Path(path))
        if img is None:
            self.log(f"[WARN] 이미지 표시 실패: {path}")
            return
        self.show_camera_frame(img)

    def show_camera_frame(self, img):
        self.update_idletasks()
        max_w = max(420, self.camera_label.winfo_width() - 20)
        max_h = max(420, self.camera_label.winfo_height() - 20)
        self.camera_photo = frame_to_photo(img, max_w, max_h)
        self.camera_label.configure(image=self.camera_photo, text="")

    def show_result_image(self, path):
        img = read_image(Path(path))
        if img is None:
            return

        self.result_original_bgr = img.copy()
        self.result_display_bgr = img.copy()
        self.result_detections = []

        # YOLO result image만 표시된 경우에도 클릭 확대가 되도록
        # 마지막 결과의 labels/*.txt에서 bbox를 복원한다.
        try:
            if self.last_result is not None:
                restored = self.read_label_fallback_detections(self.last_result, img)
                if restored:
                    self.result_detections = restored
                    self.result_display_bgr = draw_detections_on_image(img, restored)
        except Exception as exc:
            self.log(f"[UI] result image bbox 복원 실패: {exc}")

        self.draw_result_canvas(self.result_display_bgr, detections=self.result_detections)

    def draw_result_canvas(self, img_bgr, detections=None):
        if img_bgr is None:
            self.result_canvas.delete("all")
            return

        detections = detections or []
        self.update_idletasks()
        canvas_w = max(420, self.result_canvas.winfo_width() - 8)
        canvas_h = max(420, self.result_canvas.winfo_height() - 8)

        photo, scale, nw, nh = frame_to_photo_with_meta(img_bgr, canvas_w, canvas_h)

        self.result_canvas.delete("all")
        self.result_canvas_photo = photo
        self.result_canvas_scale = scale

        ox = max(0, int((self.result_canvas.winfo_width() - nw) / 2))
        oy = max(0, int((self.result_canvas.winfo_height() - nh) / 2))
        self.result_canvas_offset = (ox, oy)

        self.result_canvas_image_id = self.result_canvas.create_image(
            ox, oy, anchor="nw", image=self.result_canvas_photo)

    def normalize_detections(self, raw_detections, image_shape=None):
        if not raw_detections:
            return []

        h, w = (None, None)
        if image_shape is not None:
            h, w = image_shape[:2]

        results = []
        for det in raw_detections:
            if det is None:
                continue

            class_id = None
            class_name = None
            conf = None
            bbox = None

            try:
                if isinstance(det, dict):
                    class_id = det.get("class_id", det.get("cls", det.get("class")))
                    class_name = det.get("class_name", det.get("name"))
                    conf = det.get("conf", det.get("confidence"))
                    bbox = det.get("bbox", det.get("xyxy", det.get("box")))

                    if bbox is None and "yolo" in det:
                        yolo = det["yolo"]
                        if w and h and len(yolo) >= 4:
                            bbox = yolo_to_xyxy(*yolo[:4], w, h)

                elif isinstance(det, (list, tuple)) and len(det) >= 4:
                    if len(det) >= 6:
                        bbox = det[:4]
                        conf = det[4]
                        class_id = det[5]
                    else:
                        bbox = det[:4]

                if bbox is not None and w and h:
                    bbox = clamp_box_xyxy(bbox, w, h)
                if bbox is None:
                    continue

                try:
                    cid = int(class_id) if class_id is not None else 0
                except Exception:
                    cid = 0

                if class_name is None:
                    class_name = CLASS_NAMES.get(cid, f"class{cid}")

                try:
                    conf_val = float(conf) if conf is not None else None
                except Exception:
                    conf_val = None

                results.append({
                    "class_id": cid,
                    "class_name": class_name,
                    "conf": conf_val,
                    "bbox": bbox,
                })
            except Exception:
                continue

        return results

    def read_label_fallback_detections(self, result, image_bgr):
        """
        YOLOv8 labels/*.txt에서 bbox를 복원한다.

        이전 버전에서는 result.ai_dir만 찾아서, pipeline에서 ai_result_dir 또는
        display_images만 넘겨주는 경우 클릭 확대용 bbox가 비어 있었다.
        그래서 ai_dir / ai_result_dir / display_images parent / result_paths parent를
        모두 탐색한다.
        """
        detections = []

        if image_bgr is None:
            return detections

        h, w = image_bgr.shape[:2]

        # 가능한 AI 결과 폴더 후보 수집
        ai_dirs = []

        for attr in [
            "ai_dir",
            "ai_result_dir",
            "ai_output_dir",
            "output_dir",
            "result_dir",
            "save_dir",
        ]:
            try:
                value = getattr(result, attr, None)
                if value:
                    p = Path(value)
                    if p.exists():
                        ai_dirs.append(p)
            except Exception:
                pass

        # display_images의 부모 폴더도 후보로 추가
        for attr in ["display_images", "ai_images", "result_images"]:
            try:
                values = getattr(result, attr, []) or []
                for v in values:
                    p = Path(v)
                    if p.exists():
                        ai_dirs.append(p.parent)
            except Exception:
                pass

        # 현재 UI에 등록된 result_paths의 부모 폴더도 후보로 추가
        try:
            for v in getattr(self, "result_paths", []) or []:
                p = Path(v)
                if p.exists():
                    ai_dirs.append(p.parent)
        except Exception:
            pass

        # 중복 제거
        unique_dirs = []
        seen = set()
        for d in ai_dirs:
            try:
                d = Path(d)
                key = str(d.resolve())
                if key not in seen:
                    seen.add(key)
                    unique_dirs.append(d)
            except Exception:
                pass

        # source stem 후보
        source_stems = []
        try:
            source_path = getattr(result, "source_path", None)
            if source_path:
                source_stems.append(Path(source_path).stem)
        except Exception:
            pass

        try:
            selected_path = getattr(self, "selected_path", None)
            if selected_path:
                source_stems.append(Path(selected_path).stem)
        except Exception:
            pass

        # labels/*.txt 탐색
        label_files = []

        for d in unique_dirs:
            candidates = []

            # 일반 YOLO 구조: ai_xxx/labels/*.txt
            if (d / "labels").exists():
                candidates.append(d / "labels")

            # 혹시 d 자체가 labels 폴더인 경우
            if d.name.lower() == "labels":
                candidates.append(d)

            for label_dir in candidates:
                # source stem과 같은 txt 우선
                for stem in source_stems:
                    label_files.extend(label_dir.glob(stem + "*.txt"))

                # 없으면 전체 txt
                if not label_files:
                    label_files.extend(label_dir.glob("*.txt"))

        # 중복 제거
        final_label_files = []
        seen = set()
        for f in label_files:
            try:
                key = str(Path(f).resolve())
                if key not in seen and Path(f).exists():
                    seen.add(key)
                    final_label_files.append(Path(f))
            except Exception:
                pass

        for txt_path in final_label_files:
            try:
                lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except Exception:
                continue

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                try:
                    cls = int(float(parts[0]))
                    cx, cy, bw, bh = map(float, parts[1:5])
                    conf = float(parts[5]) if len(parts) >= 6 else None
                    bbox = yolo_to_xyxy(cx, cy, bw, bh, w, h)

                    if bbox is None:
                        continue

                    detections.append({
                        "class_id": cls,
                        "class_name": CLASS_NAMES.get(cls, str(cls)),
                        "conf": conf,
                        "bbox": bbox,
                        "raw": str(txt_path),
                    })
                except Exception:
                    continue

        if detections:
            self.log(f"[UI] label fallback bbox 복원: {len(detections)}개")
        else:
            self.log("[UI] label fallback bbox 복원 실패: labels txt를 찾지 못했거나 비어 있음")

        return detections

    def show_full_result_with_boxes(self, image_path, detections):
        img = read_image(Path(image_path))
        if img is None:
            return False

        detections = self.normalize_detections(detections, image_shape=img.shape)
        self.result_original_bgr = img.copy()
        self.result_detections = detections
        self.result_display_bgr = draw_detections_on_image(img, detections)

        self.draw_result_canvas(self.result_display_bgr, detections=detections)
        return True

    def on_result_canvas_click(self, event):
        """
        결과 이미지에서 결함 bbox를 클릭하면 확대창을 띄운다.

        만약 화면에는 YOLO 라벨이 그려져 있는데 self.result_detections가 비어 있으면
        last_result의 labels/*.txt를 다시 읽어서 bbox를 복원한 뒤 확대한다.
        """
        # result_detections가 비어 있으면 마지막 결과에서 labels를 다시 읽어 복원
        if (not self.result_detections) and self.result_original_bgr is not None and self.last_result is not None:
            try:
                restored = self.read_label_fallback_detections(self.last_result, self.result_original_bgr)
                if restored:
                    self.result_detections = restored
                    self.result_display_bgr = draw_detections_on_image(self.result_original_bgr, restored)
                    self.draw_result_canvas(self.result_display_bgr, detections=restored)
            except Exception as exc:
                self.log(f"[UI] bbox 복원 실패: {exc}")

        if not self.result_detections or self.result_original_bgr is None:
            self.log("[UI] 확대할 AI 검출 bbox가 없습니다.")
            return

        ox, oy = self.result_canvas_offset
        scale = max(float(self.result_canvas_scale), 1e-9)

        x = int((event.x - ox) / scale)
        y = int((event.y - oy) / scale)

        h, w = self.result_original_bgr.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return

        clicked = None

        # 1) bbox 내부 클릭
        for det in self.result_detections:
            box = clamp_box_xyxy(det.get("bbox"), w, h)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            if x1 <= x <= x2 and y1 <= y <= y2:
                clicked = det
                break

        # 2) 작은 bbox는 주변 클릭도 허용
        if clicked is None:
            best = None
            best_dist = 10 ** 9
            click_radius = max(60.0, 120.0 / scale)

            for det in self.result_detections:
                box = clamp_box_xyxy(det.get("bbox"), w, h)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5

                if dist < best_dist:
                    best_dist = dist
                    best = det

            if best is not None and best_dist <= click_radius:
                clicked = best

        if clicked is not None:
            self.show_defect_popup(clicked)
        else:
            self.log("[UI] 클릭 위치 근처에 결함 bbox가 없습니다.")

    def show_defect_popup(self, det):
        """
        클릭한 결함 bbox 주변을 정사각형 팝업으로 확대 표시한다.

        핵심 수정:
        - 팝업 이미지를 무조건 정사각형으로 표시
        - 크기는 판정 결과 이미지 UI와 비슷한 620 x 620 고정
        - 가로로 길게 늘어나는 팝업 금지
        - bbox, class label, confidence 표시 유지
        """
        if self.result_original_bgr is None:
            return

        h, w = self.result_original_bgr.shape[:2]
        box = clamp_box_xyxy(det.get("bbox"), w, h)
        if box is None:
            return

        x1, y1, x2, y2 = box
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # bbox 중심 기준 정사각형 crop 생성
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # 결함 주변을 포함하는 정사각형 영역.
        # 너무 넓게 잡으면 결함이 작아지고, 너무 좁으면 주변 문맥이 안 보이므로 중간값.
        side = int(max(bw, bh) * 8.0)
        side = max(side, 260)
        side = min(side, min(w, h))

        sx1 = cx - side // 2
        sy1 = cy - side // 2
        sx2 = sx1 + side
        sy2 = sy1 + side

        # 이미지 경계 보정
        if sx1 < 0:
            sx2 -= sx1
            sx1 = 0
        if sy1 < 0:
            sy2 -= sy1
            sy1 = 0
        if sx2 > w:
            sx1 -= (sx2 - w)
            sx2 = w
        if sy2 > h:
            sy1 -= (sy2 - h)
            sy2 = h

        sx1 = max(0, sx1)
        sy1 = max(0, sy1)
        sx2 = min(w, sx2)
        sy2 = min(h, sy2)

        # 경계 보정 후에도 정사각형이 깨질 수 있으므로 최종 square로 다시 맞춤
        crop_w = sx2 - sx1
        crop_h = sy2 - sy1
        side2 = min(crop_w, crop_h)
        sx2 = sx1 + side2
        sy2 = sy1 + side2

        crop = self.result_original_bgr[sy1:sy2, sx1:sx2].copy()
        if crop.size == 0:
            return

        bx1 = x1 - sx1
        by1 = y1 - sy1
        bx2 = x2 - sx1
        by2 = y2 - sy1

        try:
            cid = int(det.get("class_id"))
        except Exception:
            cid = -1

        # OpenCV BGR 색상
        class_box_colors = {
            0: (30, 30, 255),      # line_break: red
            1: (220, 60, 220),     # bridge: purple
            2: (255, 210, 40),     # pinhole: sky/cyan
            3: (0, 230, 255),      # deformation: yellow
        }

        class_label_colors = {
            0: (80, 80, 255),
            1: (235, 120, 235),
            2: (255, 235, 80),
            3: (80, 245, 255),
        }

        box_color = class_box_colors.get(cid, (0, 165, 255))
        label_bg = class_label_colors.get(cid, box_color)

        cls_name = get_class_name_kr(det.get("class_id", -1))
        conf = det.get("conf", None)

        if conf is not None:
            try:
                popup_label = f"{cls_name} {float(conf):.2f}"
            except Exception:
                popup_label = f"{cls_name}"
        else:
            popup_label = f"{cls_name}"

        # bbox 표시
        cv2.rectangle(crop, (bx1, by1), (bx2, by2), box_color, 4)

        # popup label 표시
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.75
        text_thickness = 2
        pad2 = 8

        (tw, th), baseline = cv2.getTextSize(popup_label, font, font_scale, text_thickness)

        tx = bx1
        ty = by1 - 10
        if ty - th - baseline < 0:
            ty = by1 + th + baseline + 10

        crop_h, crop_w = crop.shape[:2]

        if tx + tw + pad2 * 2 >= crop_w:
            tx = max(0, crop_w - tw - pad2 * 2 - 2)

        if ty + baseline + 4 >= crop_h:
            ty = max(th + baseline + 4, crop_h - baseline - 6)

        bg_x1 = max(0, tx)
        bg_y1 = max(0, ty - th - baseline - 5)
        bg_x2 = min(crop_w - 1, tx + tw + pad2 * 2)
        bg_y2 = min(crop_h - 1, ty + baseline + 5)

        overlay = crop.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), label_bg, -1)
        crop = cv2.addWeighted(overlay, 0.88, crop, 0.12, 0)

        cv2.putText(
            crop,
            popup_label,
            (tx + pad2, ty),
            font,
            font_scale,
            (15, 15, 15),
            text_thickness,
            cv2.LINE_AA,
        )

        # 무조건 정사각형 UI 크기로 resize
        POPUP_SIZE = 620
        crop_square = cv2.resize(crop, (POPUP_SIZE, POPUP_SIZE), interpolation=cv2.INTER_AREA)

        popup = tk.Toplevel(self)
        popup.title(f"Defect Detail - {popup_label}")
        popup.resizable(False, False)

        frame = tk.Frame(popup, bg="white", padx=6, pady=6)
        frame.pack(fill="both", expand=True)

        # ImageTk 직접 사용해서 620 x 620 고정
        rgb = cv2.cvtColor(crop_square, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(pil_img)

        img_label = tk.Label(frame, image=photo, bg="white")
        img_label.image = photo
        img_label.pack()

        info_text = f"결함: {cls_name}"
        if conf is not None:
            try:
                info_text += f" | conf: {float(conf):.2f}"
            except Exception:
                pass
        info_text += f" | bbox: ({x1}, {y1}, {x2}, {y2}) | size: {bw}x{bh}px"

        tk.Label(
            frame,
            text=info_text,
            bg="white",
            fg="#222222",
            font=("맑은 고딕", 9, "bold"),
            anchor="center"
        ).pack(fill="x", pady=(5, 3))

        tk.Button(frame, text="닫기", command=popup.destroy).pack(fill="x")

        popup.update_idletasks()
        try:
            sw = popup.winfo_screenwidth()
            sh = popup.winfo_screenheight()
            ww = popup.winfo_width()
            wh = popup.winfo_height()
            x = max(0, int((sw - ww) / 2))
            y = max(0, int((sh - wh) / 2))
            popup.geometry(f"+{x}+{y}")
        except Exception:
            pass

    # ────────────────────────────────────────────────────────
    # 검사 실행 (기존 로직)
    # ────────────────────────────────────────────────────────
    def run_inspection(self, mode, force_camera_capture=None):
        """
        검사 실행.

        핵심 수정:
        - 기존에는 selected_path가 이미 있으면 계속 그 이미지를 다시 판정했다.
          그래서 Q3 촬영 후 스테이지를 다른 사분면으로 이동해도,
          AI ONLY / RULE ONLY 버튼을 누르면 이전 Q3 이미지가 다시 들어갈 수 있었다.
        - 이제 우측 판정 버튼은 force_camera_capture=True로 호출되며,
          카메라가 켜져 있으면 항상 현재 프레임을 새로 촬영해서 판정한다.
        - 초기화 버튼을 누르지 않아도 사분면 이동 후 바로 새 판정 가능.
        """
        if self.running:
            self.log("[BUSY] 검사 중입니다. 잠시 후 다시 시도하세요.")
            return

        # force_camera_capture가 None이면 기존 호환을 위해 자동 판단
        # 카메라가 켜져 있고 프레임이 있으면 새 프레임을 우선 사용한다.
        if force_camera_capture is None:
            force_camera_capture = bool(self.camera is not None and self.current_camera_frame is not None)

        # 카메라 기반 판정 버튼일 때는 항상 현재 프레임을 새로 저장해서 selected_path 갱신
        if force_camera_capture and self.camera is not None and self.current_camera_frame is not None:
            captured = self._capture_current_frame_to_selected_path()
            if not captured:
                messagebox.showwarning("촬영 실패", "현재 카메라 프레임을 저장하지 못했습니다.")
                return

        # 선택된 이미지/폴더가 없으면 현재 카메라 프레임을 자동 촬영해서 사용한다.
        if self.selected_path is None:
            captured = self._capture_current_frame_to_selected_path()
            if not captured:
                messagebox.showwarning("선택 필요", "이미지/폴더를 선택하거나 카메라를 먼저 시작하세요.")
                return

        try:
            selected_path = Path(self.selected_path)
            if not selected_path.exists():
                captured = self._capture_current_frame_to_selected_path()
                if not captured:
                    messagebox.showwarning("입력 없음", "선택된 이미지가 없고 자동 촬영도 실패했습니다.")
                    return
        except Exception:
            messagebox.showwarning("입력 오류", "검사 입력 경로가 올바르지 않습니다.")
            return

        try:
            conf = float(self.conf_var.get())
        except Exception:
            conf = 0.05
        try:
            pad = int(self.pad_var.get())
        except Exception:
            pad = 4

        # 새 판정 시작 전 이전 결과만 초기화.
        # selected_path는 유지해야 방금 촬영한 이미지가 검사 입력으로 들어간다.
        self.clear_result_only()

        self.mode_label.configure(text=f"MODE {mode.upper()} | CONF {conf:.2f}")
        self.last_elapsed_sec = None
        self.running = True
        self.status_var.set("검사 실행 중")
        self.status_label.configure(text="RUNNING")
        self.final_label.configure(text="LOADING", fg=COLOR_WARN)
        self.final_box.configure(highlightbackground=COLOR_WARN)
        self.final_detail_label.configure(text="검사 진행 중...")

        self.log(f"[RUN] input image = {self.selected_path}")

        t = threading.Thread(target=self._inspection_worker,
                             args=(mode, conf, pad), daemon=True)
        t.start()

    def _inspection_worker(self, mode, conf, pad):
        try:
            # inspect_image() ??? ??? ?? ?? ??
            # ?? ??? log_fn? ??, ?? ??? log_func? ?.
            # ?? ??? pad? ??, ?? ??? pad? ? ??.
            import inspect as _pyinspect

            sig = _pyinspect.signature(inspect_image)
            params = sig.parameters

            kwargs = {
                "mode": mode,
                "conf": conf,
            }

            if "pad" in params:
                kwargs["pad"] = pad

            if "log_fn" in params:
                kwargs["log_fn"] = self.log
            elif "log_func" in params:
                kwargs["log_func"] = self.log
            elif "logger" in params:
                kwargs["logger"] = self.log

            self.log(f"[RUN] inspect_image args = {list(kwargs.keys())}")

            result = inspect_image(self.selected_path, **kwargs)
            self.after(0, lambda: self.apply_result(result))

        except Exception as exc:
            self.log(f"[ERROR] ?? ??: {exc}")
            self.after(0, lambda: self._on_inspection_error(str(exc)))
        finally:
            self.running = False

    def _on_inspection_error(self, msg):
        self.status_var.set("오류")
        self.status_label.configure(text="ERROR")
        self.final_label.configure(text="ERROR", fg=COLOR_NG)
        self.final_box.configure(highlightbackground=COLOR_NG)
        self.final_detail_label.configure(text=msg[:60])

    def count_defects_from_result(self, result):
        """결함 개수 및 클래스별 카운트 추출"""
        import re

        defect_count = 0
        class_counts = {0: 0, 1: 0, 2: 0, 3: 0}

        # 1. detections 리스트에서 직접 카운트
        for name in ["detections", "ai_detections", "boxes", "defects"]:
            v = getattr(result, name, None)
            if isinstance(v, (list, tuple)) and v:
                defect_count = len(v)
                for det in v:
                    try:
                        if isinstance(det, dict):
                            cid = int(det.get("class_id", det.get("cls", 0)))
                        elif isinstance(det, (list, tuple)) and len(det) >= 6:
                            cid = int(det[5])
                        else:
                            cid = 0
                        if cid in class_counts:
                            class_counts[cid] += 1
                    except Exception:
                        pass
                return defect_count, class_counts

        # 2. 숫자 속성에서 카운트
        for name in ["defect_count", "ai_count", "detection_count", "num_defects"]:
            v = getattr(result, name, None)
            if isinstance(v, int):
                defect_count = max(0, v)
                break
            if isinstance(v, float):
                defect_count = max(0, int(v))
                break

        # 3. summary 문자열에서 추출
        if defect_count == 0:
            try:
                summary = str(getattr(result, "summary", ""))
                m = re.search(r"검출\s*(\d+)\s*건|결함\s*(\d+)\s*건", summary)
                if m:
                    defect_count = int(m.group(1) or m.group(2))
            except Exception:
                pass

        return defect_count, class_counts

    def apply_result(self, result):
        """검사 결과 적용 - sorting_view 스타일"""
        self.last_result = result
        self.status_var.set("검사 완료")
        self.status_label.configure(text="DONE")

        # 처리 시간
        try:
            self.last_elapsed_sec = float(result.elapsed_sec)
            self.elapsed_label.configure(
                text=f"TIME  {self.last_elapsed_sec:.2f}s")
        except Exception:
            self.last_elapsed_sec = None

        # 결과 이미지 처리
        self.result_paths = list(getattr(result, "display_images", []))
        self.result_items = []
        self.result_list.delete(0, "end")

        source_path = (Path(result.source_path)
                       if getattr(result, "source_path", None) is not None
                       else None)
        source_img = (read_image(source_path)
                      if source_path is not None and source_path.is_file()
                      else None)

        raw_detections = getattr(result, "ai_detections", [])
        detections = self.normalize_detections(
            raw_detections,
            image_shape=source_img.shape if source_img is not None else None)

        if source_img is not None and not detections:
            detections = self.read_label_fallback_detections(result, source_img)

        # 결함 카운트 + FINAL RESULT 업데이트
        defect_count, class_counts = self.count_defects_from_result(result)

        # detections에서도 클래스별로 다시 세기
        if detections:
            class_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            for det in detections:
                cid = det.get("class_id", 0)
                if cid in class_counts:
                    class_counts[cid] += 1
            defect_count = sum(class_counts.values())

        self._set_final_result(defect_count, class_counts)

        # AI detection이 있으면 전체 이미지 + bbox 표시
        if source_img is not None and detections:
            self.show_full_result_with_boxes(source_path, detections)

            for i, det in enumerate(self.result_detections, start=1):
                box = det.get("bbox", [0, 0, 0, 0])
                x1, y1, x2, y2 = map(int, box)
                cid = det.get("class_id", -1)
                cls_name = get_class_name_kr(cid)
                conf = det.get("conf", None)

                if conf is None:
                    item_text = f"{i:02d}. {cls_name} | {x2 - x1}x{y2 - y1}px"
                else:
                    item_text = f"{i:02d}. {cls_name} {float(conf):.2f} | {x2 - x1}x{y2 - y1}px"

                self.result_items.append({"type": "det", "det": det})
                self.result_list.insert("end", item_text)

                # 클래스별 색상 표시
                try:
                    color = CLASS_COLORS_HEX.get(int(cid), COLOR_TEXT_DARK)
                    self.result_list.itemconfig(i - 1, foreground=color)
                except Exception:
                    pass

            self.log(f"[UI] 검출 {len(self.result_detections)}건 표시")
            return

        # AI detection이 없으면 결과 이미지 목록 표시
        for path in self.result_paths:
            self.result_items.append({"type": "path", "path": path})
            self.result_list.insert("end", path.name)

        if self.result_paths:
            self.show_result_image(self.result_paths[0])
        elif source_path is not None and source_path.exists() and source_path.is_file():
            self.show_result_image(source_path)

    def on_result_select(self, event=None):
        sel = self.result_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if not (0 <= idx < len(self.result_items)):
            return
        item = self.result_items[idx]

        if item.get("type") == "det":
            self.show_defect_popup(item["det"])
            return
        if item.get("type") == "path":
            self.show_result_image(item["path"])
            return

    def clear(self):
        self.selected_path = None
        self.path_var.set("선택된 이미지 없음")
        self.file_label.configure(text="FILE  -")
        self.elapsed_label.configure(text="TIME  -")
        self.camera_label.configure(image="", text="카메라 시작 또는 이미지 선택")
        self.camera_photo = None
        self.clear_result_only()
        self.status_var.set("READY")
        self.status_label.configure(text="READY")
        self._reset_final_result()

    def clear_result_only(self):
        self.result_paths.clear()
        self.result_items.clear()
        self.result_list.delete(0, "end")
        self.result_canvas.delete("all")
        self.result_original_bgr = None
        self.result_display_bgr = None
        self.result_detections = []
        self._reset_final_result()

    # ────────────────────────────────────────────────────────
    # 카메라 (기존 그대로)
    # ────────────────────────────────────────────────────────
    def start_camera(self):
        if self.camera is None:
            self.camera = CameraCapture(1)
        if not self.camera.start():
            messagebox.showerror("카메라 오류", "카메라를 열 수 없습니다.")
            self._set_led(self.sys_leds["camera"], "ng")
            return
        self.camera_loop_on = True
        self.status_var.set("카메라 미리보기 중")
        self.status_label.configure(text="CAMERA ON")
        self._set_led(self.sys_leds["camera"], "ok")
        self.update_camera_frame()
        mode = "ON" if self.camera.undistort_enabled else "OFF"
        calib = "OK" if self.camera.calibration_available else "MISSING"
        self.log(f"[CAMERA] 시작 / 왜곡보정={mode} / 보정={calib}")

    def update_camera_frame(self):
        if not self.camera_loop_on or self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok:
            self.last_frame = frame
            self.current_camera_frame = frame
            self.show_camera_frame(frame)
        self.after(40, self.update_camera_frame)

    def stop_camera(self):
        self.camera_loop_on = False
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
        self._set_led(self.sys_leds["camera"], "off")

    def restart_camera(self):
        self.stop_camera()
        self.after(300, self.start_camera)

    def toggle_undistort_mode(self, event=None):
        if self.camera is None:
            self.camera = CameraCapture(0)
        enabled = self.camera.toggle_undistort()
        mode = "ON" if enabled else "OFF"
        if enabled and not self.camera.calibration_available:
            self.status_label.configure(text="CALIB MISSING")
            self.log("[CAMERA] 보정 파일 없음")
            return
        self.log(f"[CAMERA] 왜곡보정 {mode}")

    def capture_and_inspect(self):
        """
        촬영 및 판정 버튼 동작.

        중요:
        - UI에서 직접 capture_시간.png로 저장하지 않는다.
        - 반드시 self.camera.save_frame()을 호출한다.
        - 그래야 camera_capture.py의
          preview 1024×768 → capture 3264×2448 → crop 2048×2048 저장
          흐름을 그대로 탄다.
        """
        if self.camera is None:
            messagebox.showwarning("카메라 필요", "카메라를 먼저 시작하세요.")
            return

        if self.current_camera_frame is None:
            messagebox.showwarning("카메라 필요", "카메라 프레임이 없습니다.")
            return

        try:
            save_path = self.camera.save_frame(self.current_camera_frame)
        except Exception as exc:
            messagebox.showerror("촬영 실패", str(exc))
            self.log(f"[CAMERA][ERROR] 촬영 실패: {exc}")
            return

        self.selected_path = Path(save_path)
        self.path_var.set(str(save_path))

        try:
            self.file_label.configure(text=f"FILE  {Path(save_path).name}")
        except Exception:
            pass

        self.log(f"[CAMERA] 촬영 이미지 저장: {save_path}")

        # 왼쪽 입력 화면도 실제 판정에 들어간 inspection crop으로 갱신
        try:
            self.show_image(save_path)
        except Exception:
            pass

        self.run_inspection("rule_ai", force_camera_capture=False)

    def _capture_current_frame_to_selected_path(self):
        """
        RULE ONLY / AI ONLY / RULE → AI 버튼을 바로 눌렀을 때도
        현재 카메라 프레임을 camera_capture.py의 save_frame()으로 저장하여
        selected_path로 지정한다.

        즉, 모든 판정 입력은 capture_inspection_*.png를 사용한다.
        """
        if self.camera is None:
            return False

        if self.current_camera_frame is None:
            return False

        try:
            save_path = self.camera.save_frame(self.current_camera_frame)
        except Exception as exc:
            messagebox.showerror("촬영 실패", str(exc))
            self.log(f"[CAMERA][ERROR] 자동 촬영 실패: {exc}")
            return False

        self.selected_path = Path(save_path)
        self.path_var.set(str(save_path))

        try:
            self.file_label.configure(text=f"FILE  {Path(save_path).name}")
        except Exception:
            pass

        self.log(f"[CAMERA] 자동 촬영 이미지 저장: {save_path}")

        try:
            self.show_image(save_path)
        except Exception:
            pass

        return True

    # ────────────────────────────────────────────────────────
    # 모션 컨트롤 (기존 그대로)
    # ────────────────────────────────────────────────────────
    def connect_motion(self):
        if self.motion is None:
            self.motion = MotionController(log_func=self.log)
        if self.motion.connect():
            self.log("[MOTION] 연결 성공")
            self._set_led(self.sys_leds["motion"], "ok")
        else:
            self.log("[MOTION] 연결 실패")
            self._set_led(self.sys_leds["motion"], "ng")

    def stop_motion(self):
        if self.motion is not None:
            try:
                self.motion.close()
            except Exception:
                pass
        self._set_led(self.sys_leds["motion"], "off")

    def apply_motion_step(self):
        try:
            step = float(self.motion_step_var.get())
            if self.motion is not None and self.motion.connected:
                self.motion.set_step(step)
                self.log(f"[MOTION] step = {step}")
        except Exception as exc:
            self.log(f"[MOTION] step 설정 실패: {exc}")

    def motion_move(self, key):
        """
        키 바인딩 단계에서 이미 반대 방향으로 들어오므로
        여기서는 전달받은 key를 그대로 motion.jog()에 전달한다.
        """
        if self.motion is None or not self.motion.connected:
            return

        jog_key = str(key).lower()

        try:
            self.motion.jog(jog_key)
            self.log(f"[MOTION] jog {jog_key}")
        except Exception as exc:
            self.log(f"[MOTION] move 실패: {exc}")

    def motion_set_origin(self):
        if self.motion is None or not self.motion.connected:
            self.connect_motion()
        if self.motion is not None and self.motion.connected:
            self.motion.set_origin()
            self.status_label.configure(text="ORIGIN SET")
            self.log("[MOTION] origin set")

    def motion_go_origin(self):
        if self.motion is None or not self.motion.connected:
            self.connect_motion()
        if self.motion is not None and self.motion.connected:
            self.motion.go_origin()
            self.status_label.configure(text="HOME")
            self.log("[MOTION] moved to origin")

    def move_quadrant_button(self, cmd):
        if self.motion is None or not self.motion.connected:
            self.connect_motion()
        if self.motion is None or not self.motion.connected:
            return
        try:
            tx, ty, q, mode, label = self.motion.move_to_quadrant(cmd)
            self.status_label.configure(text=f"Q{q}")
            self.log(f"[MOTION] {label}: X={tx:.2f}, Y={ty:.2f}")
        except Exception as exc:
            self.log(f"[MOTION] quadrant 이동 실패: {exc}")

    def start_quadrant_input(self):
        if self.motion is None or not self.motion.connected:
            self.connect_motion()
        self.quadrant_input_mode = True
        self.quadrant_input_buffer = ""
        self.status_label.configure(text="QUAD INPUT")
        self.log("[MOTION] quadrant input: 1q/2q/3q/4q then Enter")

    def handle_quadrant_key_or_move(self, key):
        if self.quadrant_input_mode:
            self.handle_quadrant_key(key)
        else:
            self.motion_move(key)

    def handle_quadrant_key(self, key):
        if not self.quadrant_input_mode:
            return

        if key == "ESC":
            self.quadrant_input_mode = False
            self.quadrant_input_buffer = ""
            self.status_label.configure(text="READY")
            return

        if key == "BACK":
            self.quadrant_input_buffer = self.quadrant_input_buffer[:-1]
            return

        if key == "ENTER":
            cmd = self.quadrant_input_buffer.strip()
            self.quadrant_input_mode = False
            self.quadrant_input_buffer = ""

            if not cmd:
                return

            if self.motion is None or not self.motion.connected:
                self.connect_motion()
            if self.motion is None or not self.motion.connected:
                return

            try:
                tx, ty, q, mode, label = self.motion.move_to_quadrant(cmd)
                self.status_label.configure(text=f"Q{q}")
                self.log(f"[MOTION] {label}: X={tx:.2f}, Y={ty:.2f}")
            except Exception as exc:
                self.log(f"[MOTION] quadrant 이동 실패: {exc}")
            return

        self.quadrant_input_buffer += key

    # ────────────────────────────────────────────────────────
    # CD 도구
    # ────────────────────────────────────────────────────────
    def open_cd_tool(self):
        try:
            root = Path(__file__).resolve().parents[1]
            script = root / "external" / "cd_tool" / "cd.py"
            py = root / ".venv" / "Scripts" / "python.exe"

            self.log(f"[CD] script    = {script}")
            self.log(f"[CD] script exist = {script.exists()}")
            self.log(f"[CD] venv py   = {py}")
            self.log(f"[CD] venv exist = {py.exists()}")

            if not script.exists():
                messagebox.showerror("CD 도구 오류",
                                     f"CD 도구 파일을 찾지 못했습니다.\n\n{script}")
                return

            if not py.exists():
                py = Path(sys.executable)
                self.log(f"[CD] fallback py = {py}")

            self.log(f"[CD] open: {script}")
            self.log(f"[CD] cwd: {script.parent}")

            # ★ CD 도구는 OpenCV 창을 사용하므로 PIPE 절대 쓰면 안 됨!
            # CREATE_NEW_CONSOLE만 사용해서 별도 콘솔에서 실행
            # cwd는 cd.py가 있는 폴더로 (cd_calibration.json 등 상대경로 파일 때문)
            flags = 0
            try:
                flags = subprocess.CREATE_NEW_CONSOLE
            except Exception:
                flags = 0

            proc = subprocess.Popen(
                [str(py), str(script)],
                cwd=str(script.parent),   # ★ cd_tool 폴더로 cwd 변경
                creationflags=flags,
            )

            self.log(f"[CD] subprocess PID = {proc.pid}")

            # 1.5초 후 살아있는지 체크 (PIPE 없으니 stdout 못 읽음)
            def check_alive():
                try:
                    ret = proc.poll()
                    if ret is None:
                        self.log(f"[CD] ✅ CD 도구 실행 중 (PID {proc.pid})")
                        self.log("[CD] OpenCV 창이 안 뜨면:")
                        self.log("[CD]   1) 별도 cmd 창에서 에러 메시지 확인")
                        self.log("[CD]   2) 작업관리자에서 python.exe 강제 종료 후 재시도")
                    else:
                        self.log(f"[CD] ❌ CD 도구가 즉시 종료됨 (exit {ret})")
                        self.log("[CD] 별도 콘솔 창에 뜬 에러 메시지를 확인하세요")
                except Exception as ex:
                    self.log(f"[CD] check 오류: {ex}")

            self.after(1500, check_alive)

        except Exception as exc:
            messagebox.showerror("CD 도구 오류", str(exc))
            self.log(f"[CD][ERROR] {exc}")
            import traceback
            self.log(traceback.format_exc())
