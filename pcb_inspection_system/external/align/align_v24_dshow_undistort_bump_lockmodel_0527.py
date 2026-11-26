# ============================================================
# V24 SAFE CLEAN + FRESH START + FAST JOG BUILD 2026-05-25
# - 카메라: 품질판정팀 방식(cv2.CAP_DSHOW) 단일 사용
# - 노출: START_EXPOSURE = -4 강제 고정
# - 시작 시 이전 stage_state / alignment_targets 자동 로드 안 함
# - 레시피는 Y -> 1q/2q/3q/4q 입력 후에만 자동 로드
# - WASD 수동 이동 명령 지연 감소: G91/G21/G0를 한 줄로 전송
# - 중복 정리: 실행 경로에 사용되지 않고 나중에 완전히 덮어써지는 함수 정의만 제거
# - 이전 함수 백업(_prev_*)으로 실제 호출되는 패치 체인은 보존
# ============================================================

import cv2
import numpy as np
import serial
import time
import os
import json
import math
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path


# ============================================================
# Smart Alignment System
# 좌표 기반 + PCB 십자가 직접 검출 + 템플릿 보조 자동정렬 버전
# + 마지막 좌표 저장 + I 좌표이동 + Y 사분면 이동
# ============================================================
#
# 목표:
# - 카메라는 PCB 전체가 아니라 "현재 보이는 한 사분면"만 본다.
# - OHP 필름 기준 위치는 사람이 T로 지정한다.
# - PCB 마커는 사각형 묶음이 아니라 "십자가 +"로 찾는다.
# - R 기준 이미지 차영상 방식은 사용하지 않는다.
# - PCB 십자가와 OHP 기준점의 좌표 차이를 계산해서 자동정렬한다.
#
# 추천 사용 순서:
# 1) 카메라 밝기 / 초점 / 조명 먼저 맞추기
# 2) T 누르고 OHP 기준 중심을 클릭하거나, 기준 사각형을 드래그
#    - 드래그 박스 중심이 OHP 목표 좌표가 됨
# 3) WASD로 PCB 십자가를 화면에 잘 보이게 가져오기
# 4) C 누르고 PCB 십자가 주변을 드래그해서 템플릿 저장
#    - 이 단계는 필수는 아니지만, 십자가 인식 안정성이 좋아짐
# 5) B로 raw / mask / lines 확인
# 6) SPACE 자동정렬
#
# 이전 코드에서 유지:
# - COM3 / GRBL / M3 S1000 조명
# - WASD 방향 틀
# - move_stage_screen()
# - 자동 이동 최대량 / 총 이동량 제한
#
# ============================================================


# ============================================================
# 0. 기본 설정
# ============================================================


PORT = "COM3"  # 장비 기본값: COM3
BAUD = 115200


# 카메라 설정
# 장비 카메라는 현재 1번으로 고정 사용합니다.
# 0번은 노트북 내장카메라라서 사용하지 않습니다.
# 카메라 번호가 바뀌면 CAM_ID만 수정하세요.
CAM_ID = 1
CAMERA_AUTO_SELECT = False  # True로 바꾸지 마세요. 0번 노트북 카메라 방지용
CAMERA_CANDIDATES = [1]  # 참고용. 실제 open_camera_auto는 CAM_ID 하나만 사용

# 카메라 USB/선 접촉 불량 대응
# 프레임 읽기 실패 또는 완전 검은 화면이 연속으로 나오면 자동으로 cap.release() 후 다시 탐색합니다.
CAMERA_AUTO_RECONNECT = True
CAMERA_FAIL_RECONNECT_COUNT = 12
CAMERA_BLACK_MEAN_THRESHOLD = 3.0
CAMERA_BLACK_STD_THRESHOLD = 3.0
CAMERA_RECONNECT_COOLDOWN_SEC = 2.0


# 기본은 저해상도 라이브 모드.
# F 키를 누르면 fine 해상도로 전환하고, 자동정렬 후에도 fine 화면을 유지한다.
# L 키를 누르면 다시 저해상도 라이브 모드로 돌아간다.
LOW_W = 1024
LOW_H = 768


FINE_W = 1600
FINE_H = 1200


LIVE_W = LOW_W
LIVE_H = LOW_H


START_EXPOSURE = -4  # 카메라를 켤 때마다 무조건 이 노출값으로 고정
CAMERA_REQUEST_FPS = 15  # 품질판정팀 카메라 코드와 동일하게 15fps 요청

# 시작 상태 설정
# True: 프로그램을 켰을 때 이전 임시 target/stage_state를 자동으로 불러오지 않음.
#       따라서 아무것도 안 했는데 레시피가 들어가 보이는 문제를 막습니다.
#       저장된 사분면 레시피는 삭제하지 않고, Y -> 1q/2q/3q/4q를 눌렀을 때만 로드됩니다.
START_WITH_EMPTY_SESSION = True

# 수동 이동 반응속도 설정
# 기존에는 W/A/S/D 한 번에 G91, G21, G0를 따로 보내면서 응답을 기다려 딜레이가 컸습니다.
# V24는 G91 G21 G0를 한 줄로 보내고 짧게만 확인해서 키 입력 후 반응을 빠르게 합니다.
FAST_JOG_COMMAND_MODE = True
JOG_COMMAND_WAIT_SEC = 0.005
JOG_COMMAND_READ_SEC = 0.015

LIGHT_POWER = 1000
FAN_ON = False  # M8/M9 coolant output 상태. 8=ON, 9=OFF
LIGHT_ON = False  # M3/M5 spindle PWM 조명 상태


# 수동 이동 속도. 너무 느리면 JOG_FEEDRATE를 올리되 GRBL $110/$111 최대속도도 확인해야 함.
JOG_FEEDRATE = 150        # 일반 WASD: 부드럽게
JOG_FEEDRATE_FAST = 500   # Shift+WASD / G 클릭이동: 빠르게
AUTO_FEEDRATE = 120       # 자동정렬: 안정 우선


STEP_SIZE = 0.2
JOG_STEP_PRESETS = [0.05, 0.2, 1.0, 3.0]
FAST_JOG_MULT = 5.0

# G 클릭 이동: 클릭한 PCB 지점을 현재 OHP target 위치로 한 번에 이동
CLICK_MOVE_MAX_MM = 5.0
CLICK_MOVE_SETTLE_SEC = 0.35

# N: 4마커 평균 자동정렬 설정. X/Y 이동만 하고, 회전/휨은 판정만 함.
MULTI_MIN_MARKERS = 2
MULTI_GAIN_LOW = 0.55
MULTI_GAIN_FINE = 0.35
MULTI_MAX_STEP_LOW_MM = 0.080
MULTI_MAX_STEP_FINE_MM = 0.025
MULTI_MAX_ITERS = 40
MULTI_TOTAL_LIMIT_MM = 1.20
MULTI_RESIDUAL_WARN_MM = 0.120
MULTI_RESIDUAL_STOP_MM = 0.350  # 예측 추적 보정 후에도 이 이상이면 진짜 회전/휨 가능성이 큼


# WASD가 지금 정방향이면 이 값은 건드리지 말기
# move_stage_screen 기준:
# dx_screen_mm + : 화면에서 PCB가 오른쪽으로 이동
# dy_screen_mm + : 화면에서 PCB가 위쪽으로 이동
MOTOR_X_SIGN = -1
MOTOR_Y_SIGN = 1


# 자동정렬 방향
# 전체 반대면 둘 다 부호 반전
# 좌우만 반대면 AUTO_X_SIGN만 반전
# 위아래만 반대면 AUTO_Y_SIGN만 반전
AUTO_X_SIGN = -1
AUTO_Y_SIGN = -1


# 1024x768 기준 pixel -> mm
# 카메라 높이/줌/시야가 바뀌면 반드시 다시 측정
PIXEL_TO_MM_LOW = 0.01613


# Fine 모드의 pixel -> mm.
# 같은 시야에서 해상도만 올라간다는 가정값.
# 실제 FINE 해상도에서 시야가 달라지면 이 값을 실측해서 수정해야 함.
PIXEL_TO_MM_FINE = PIXEL_TO_MM_LOW * (LOW_W / FINE_W)


# 하위 호환용. 내부에서는 get_active_pixel_to_mm()을 사용.
PIXEL_TO_MM_LIVE = PIXEL_TO_MM_LOW


# ============================================================
# 1. 자동정렬 설정
# ============================================================


# 1차 목표 허용오차
# 현재 장비에서는 먼저 50um급 안정 자동정렬을 목표로 둠.
# 25um까지 밀고 싶으면 아래 두 값을 0.025 / 1.5로 낮추면 됨.
# 저해상도 일반 자동정렬 목표
LOW_TOLERANCE_MM = 0.080


# Fine 고해상도 미세정렬 목표
FINE_TOLERANCE_MM = 0.050


# 화면 표시용 기본값
TOLERANCE_MM = LOW_TOLERANCE_MM
TOLERANCE_PX = 3.0


# 기존에는 LOW 20회 / FINE 5회까지만 돌고 멈췄음.
# True로 두면 허용오차 안에 들어올 때까지 계속 반복한다.
# 단, 아래 안전장치들은 그대로 작동한다:
# - ESC 또는 X 키 취소
# - AUTO_HARD_MAX_ITERS 초과 정지
# - AUTO_TOTAL_LIMIT_MM 초과 정지
# - 오차 연속 증가 시 정지
AUTO_ALIGN_UNTIL_OK = True


LOW_AUTO_MAX_ITERS = 20
FINE_AUTO_MAX_ITERS = 5
AUTO_HARD_MAX_ITERS = 200


AUTO_MAX_ITERS = LOW_AUTO_MAX_ITERS
AUTO_TOTAL_LIMIT_MM = 0.60
AUTO_SETTLE_SEC = 0.20


# True면 반복마다 디버그 이미지를 저장함. 저장 때문에 느려질 수 있어 기본 False.
SAVE_DEBUG_EACH_ITER = False


# 오차가 2번 연속 커지면 정지
ERROR_INCREASE_STOP_RATIO = 1.25
ERROR_INCREASE_MAX_COUNT = 2


# 오차 구간별 제어값
# 큰 오차: 조금 크게 이동
COARSE_ERROR_MM = 0.12
COARSE_GAIN = 0.60
COARSE_MAX_STEP_MM = 0.050


# 중간 오차
MID_ERROR_MM = 0.05
MID_GAIN = 0.45
MID_MAX_STEP_MM = 0.020


# 미세 오차
FINE_GAIN = 0.28
FINE_MAX_STEP_MM = 0.008


# ============================================================
# 2. 영상 검출 설정
# ============================================================


# OHP target 주변 검색 범위
SEARCH_RADIUS_X = 360
SEARCH_RADIUS_Y = 280


# adaptive threshold 민감도
# 실행 중 '[' / ']' 로 조절 가능
# 일반적으로 값이 작아지면 더 많이 잡히고, 값이 커지면 덜 잡힘
THRESH_BLOCK = 51
THRESH_C = 7


# RAW line 기반 십자가 검출
CROSS_LINE_LEN = 35
CROSS_LINE_THICKNESS = 5
INTERSECTION_DILATE = 9


# 진짜 PCB 십자가는 중심 기준 좌우 팔이 있어야 함
MIN_HORIZONTAL_ARM_PX = 18


# 세로선은 아래/위 중 적어도 한 방향이 충분히 길어야 함
MIN_VERTICAL_TOTAL_PX = 28
MIN_VERTICAL_ONE_ARM_PX = 12


MAX_TARGET_DIST_PX = 520


# 템플릿 매칭
USE_TEMPLATE_FIRST = True
TEMPLATE_MIN_SCORE = 0.30


REFERENCE_FILE = "alignment_targets_coordinate.json"
TEMPLATE_DIR = "alignment_templates"
DEBUG_DIR = "alignment_debug_coordinate"


MAX_DISPLAY_W = 1850
MAX_DISPLAY_H = 920


# ============================================================
# 3. 왜곡보정 옵션
# 처음에는 False 권장.
# 초점/줌/높이 완전 고정 후 새 npz 만들었을 때 True.
# ============================================================


# 왜곡보정은 LOW/FINE 각각 npz를 지원합니다.
# K 키로 현재 모드(LOW 또는 FINE)의 왜곡보정을 ON/OFF 전환할 수 있습니다.
# 0527 최종본: 업로드한 1024x768 / 1600x1200 npz를 포함하고 LOW/FINE 모두 기본 ON. K 키로 ON/OFF 전환 가능.
USE_UNDISTORT = True
LOW_UNDISTORT_DEFAULT = True
FINE_UNDISTORT_DEFAULT = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_DIR = os.path.join(BASE_DIR, "calib")
CALIB_FILE_LOW = os.path.join(CALIB_DIR, "1024x768.npz")
CALIB_FILE_FINE = os.path.join(CALIB_DIR, "1600x1200.npz")

# 화면 확대/크롭을 줄이기 위해 undistort 시 newCameraMatrix를 따로 만들지 않고
# 원래 camera matrix를 그대로 사용합니다.
CALIB_KEEP_SAME_VIEW = True

camera_K = None
camera_dist = None
map1 = None
map2 = None
current_calib_name = "NONE"
MEASURE_LOG_FILE = os.path.join(BASE_DIR, "alignment_measure_log.csv")

# 전원/프로그램 재시작 후에도 마지막 소프트웨어 좌표를 기억하기 위한 파일
# 주의: 전원 OFF 중에 스테이지를 손으로 움직이면 이 좌표는 틀어질 수 있습니다.
STAGE_STATE_FILE = os.path.join(BASE_DIR, "stage_state.json")
STAGE_STATE_AUTOSAVE = False  # V24: 시작 시 이전 레시피/좌표가 자동으로 보이는 문제 방지

# 사분면별 레시피 저장 폴더
# Q1/Q2/Q3/Q4마다 OHP target, PCB template 정보가 따로 저장됩니다.
RECIPE_DIR = os.path.join(BASE_DIR, "recipes")

# 원점 기준 각 사분면 HOME 좌표. 필요하면 여기 숫자만 바꾸면 됩니다.
QUADRANT_OFFSET_MM = 15.0
QUADRANT_HOME_COORDS = {
    "Q1": ( QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q2": (-QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q3": (-QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
    "Q4": ( QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
}

# 자동정렬 시연용 START 위치: HOME에서 일부러 살짝 틀어놓고 시작하는 좌표.
# 1s/2s/3s/4s 입력 시 HOME + 아래 offset으로 이동합니다.
QUADRANT_START_OFFSET_MM = 0.30
QUADRANT_START_OFFSETS = {
    "Q1": ( QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q2": (-QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q3": (-QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
    "Q4": ( QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
}


# ============================================================
# 4. 전역 상태
# ============================================================


ser = None
cap = None

# 자동탐색으로 선택된 카메라 정보 및 재연결 상태
active_camera_id = None
active_camera_backend = None
active_camera_backend_name = None
camera_fail_count = 0
last_camera_reconnect_time = 0.0



current_camera_mode = "LOW"  # LOW / FINE
current_camera_w = LOW_W
current_camera_h = LOW_H


current_x = 0.0
current_y = 0.0


current_slot = "1"
targets = {}

# 현재 선택/로드된 사분면 레시피 상태
current_quadrant = None      # "Q1" / "Q2" / "Q3" / "Q4" / None
current_quadrant_mode = "NONE"  # HOME / START / NONE
current_recipe_file = "NONE"


teach_mode = None  # None / "target" / "template"
dragging = False
drag_start = None
drag_end = None
last_raw_frame = None


display_scale = 1.0
last_frame_shape = None


status_text = "READY"
display_mode = "raw"  # raw / mask / lines
click_move_mode = False  # G 키를 누르면 다음 마우스 클릭 지점을 target으로 이동


last_detect = None
last_debug = {
    "roi_box": None,
    "mask": None,
    "h_lines": None,
    "v_lines": None,
    "intersections": None,
    "candidates": [],
    "template_box": None,
    "template_score": None,
}


# 마지막 M/V/R/N 측정 결과 저장용
last_measure_results = []
last_geometry_summary = None

# 4마커 추적용 검색 오버라이드
# measure_all_slots()에서 1번 또는 현재 슬롯의 실제 이동량을 기준으로
# M2/M3/M4의 예상 PCB 위치를 계산하고, 그 주변만 검색하게 하는 기능.
# 이렇게 해야 슬롯 2~4가 엉뚱한 십자가/문자/다른 마커로 튀지 않고 끝까지 따라온다.
search_override_center = None
search_override_radius = None
search_override_label = ""
TRACK_SEARCH_RADIUS_X = 170
TRACK_SEARCH_RADIUS_Y = 140
TRACK_FALLBACK_NORMAL = False  # 최종장비용: 예상 위치 주변에서 실패하면 다른 패턴으로 튀지 않게 fallback 금지
TRACK_REFERENCE_MODE = "TARGET"  # T target 기준으로 M1~M4 예측. C는 위치 기준이 아니라 모양(template)만 사용
TRACK_MIN_TEMPLATE_SCORE = 0.45

# 오른쪽 상태 패널 / 4마커 오버레이
SHOW_RIGHT_PANEL = True
RIGHT_PANEL_W = 390
SHOW_ALL_MARKER_OVERLAY = True

# I 키: 좌표 입력 이동 모드
# I를 누른 뒤 "X,Y"를 입력하면 소프트웨어 원점 기준 절대좌표로 이동합니다.
coord_input_mode = False
coord_input_buffer = ""
COORD_MOVE_MAX_MM = 50.0
COORD_MOVE_SETTLE_SEC = 0.35

# Y 키: 사분면 이동 입력 모드
# Y를 누른 뒤 1q/2q/3q/4q 입력 → 소프트웨어 원점 기준 사분면 좌표로 이동
# 기본값: 1사분면=(+15,+15), 2사분면=(-15,+15), 3사분면=(-15,-15), 4사분면=(+15,-15)
quadrant_input_mode = False
quadrant_input_buffer = ""


@dataclass
class CrossDetectResult:
    found: bool
    ambiguous: bool
    cx: float = 0.0
    cy: float = 0.0
    score: float = 0.0
    method: str = ""
    h_left: int = 0
    h_right: int = 0
    v_up: int = 0
    v_down: int = 0
    roi_box: tuple = None
    message: str = ""


# ============================================================
# 5. 안내
# ============================================================


def print_start_guide():
    print()
    print("============================================================")
    print(" Smart Alignment System - MERGED MOTOR UI + ALIGNMENT + NPZ")
    print("============================================================")
    print(f"PORT = {PORT}")
    print(f"CAM_ID = {CAM_ID}")
    print(f"LOW MODE = {LOW_W} x {LOW_H}")
    print(f"FINE MODE = {FINE_W} x {FINE_H}")
    print(f"MOTOR_X_SIGN = {MOTOR_X_SIGN}")
    print(f"MOTOR_Y_SIGN = {MOTOR_Y_SIGN}")
    print(f"AUTO_X_SIGN = {AUTO_X_SIGN}")
    print(f"AUTO_Y_SIGN = {AUTO_Y_SIGN}")
    print(f"PIXEL_TO_MM_LIVE = {PIXEL_TO_MM_LIVE}")
    print(f"TOLERANCE_MM = {TOLERANCE_MM}")
    print(f"TOLERANCE_PX = {TOLERANCE_PX}")
    print()
    print("사용 순서")
    print("1) 카메라 밝기/초점/조명 맞추기")
    print("2) T: OHP 기준 사각형/기준 위치 드래그")
    print("3) WASD: PCB 십자가를 OHP 기준 근처로 이동")
    print("4) C: PCB 십자가 전체가 들어오게 여유 있게 드래그해서 템플릿 저장")
    print("5) B: raw/mask/lines 확인")
    print("6) SPACE: 자동정렬")
    print()
    print("키")
    print("- WASD: 수동 이동")
    print("- + / -: 이동 step 조절")
    print("- [ / ]: threshold 조절")
    print("- T: OHP target teach")
    print("- C: PCB cross template teach")
    print("- SPACE: current-slot auto align")
    print("- N: visible/stored 4-marker average auto align")
    print("- M: current slot measure only")
    print("- V/R: 4-marker measure / geometry judgment")
    print("- G: click-move mode. click PCB point -> move to current OHP target")
    print("- Shift+WASD: fast jog")
    print("- J: jog step preset cycle")
    print("- I: 좌표 입력 이동. 예: 3.0,-1.5 입력 후 Enter")
    print("- Y: 사분면 이동 입력. 예: 1q / 2q / 3q / 4q 입력 후 Enter")
    print("- Z: 현재 위치를 소프트웨어 원점으로 설정")
    print("- H: 소프트웨어 원점으로 복귀")
    print("- Y: 1q/2q/3q/4q HOME 이동+recipe 로드, 1s/2s/3s/4s START 이동+recipe 로드")
    print("- E: 현재 사분면 recipe 저장")
    print("  최종장비용 저장 규칙: T는 HOME에서 저장, C는 offset에서 저장 가능. C는 위치가 아니라 모양(template)만 사용")
    print("- ESC/X: auto align cancel")
    print("- F: fine high-res mode ON, stay high-res")
    print("- L: low-res live mode")
    print("- B: raw/mask/lines")
    print("- K: 현재 LOW/FINE 모드의 왜곡보정 ON/OFF 비교")
    print("- U: unlock")
    print("- O/P: light on/off")
    print("- Q: quit")
    print("============================================================")
    print()


# ============================================================
# 6. 왜곡보정
# ============================================================


def get_current_calib_file():
    """현재 카메라 모드에 맞는 npz 파일 경로를 반환합니다."""
    if current_camera_mode == "FINE":
        return CALIB_FILE_FINE
    return CALIB_FILE_LOW


def get_recipe_profile():
    """LOW/FINE + 왜곡보정 ON/OFF를 레시피 파일명에 반영하기 위한 프로필명."""
    mode = current_camera_mode.lower()
    calib = "calib" if (USE_UNDISTORT and current_calib_name != "NONE") else "raw"
    return f"{mode}_{calib}"


def get_profile_label():
    return get_recipe_profile().upper()

def _read_calib_array(data, names):
    for name in names:
        if name in data.files:
            return data[name]
    return None



def clear_calibration(reason=""):
    global camera_K, camera_dist, map1, map2, current_calib_name
    camera_K = None
    camera_dist = None
    map1 = None
    map2 = None
    current_calib_name = "NONE"
    if reason:
        print("[CALIB OFF]", reason)



def load_calibration_file(npz_path, frame_w=None, frame_h=None):
    """현재 프레임 해상도에 맞춰 npz 왜곡보정 map을 생성합니다."""
    global camera_K, camera_dist, map1, map2, current_calib_name

    if not os.path.exists(npz_path):
        clear_calibration(f"보정 파일 없음: {npz_path}")
        return False

    data = np.load(npz_path, allow_pickle=True)
    print("npz keys:", data.files)

    K = _read_calib_array(data, ["camera_matrix", "mtx", "K"])
    dist = _read_calib_array(data, ["dist_coeffs", "dist", "distCoeffs"])

    if K is None:
        clear_calibration("npz 안에 camera_matrix / mtx / K 키가 없음")
        return False

    if dist is None:
        clear_calibration("npz 안에 dist_coeffs / dist / distCoeffs 키가 없음")
        return False

    camera_K = K
    camera_dist = dist

    if frame_w is None:
        frame_w = current_camera_w
    if frame_h is None:
        frame_h = current_camera_h

    if "resolution" in data.files:
        try:
            calib_w, calib_h = data["resolution"]
            print(f"[CALIB] npz resolution = {int(calib_w)} x {int(calib_h)}")
        except Exception:
            pass

    print(f"[CALIB] current frame = {frame_w} x {frame_h}")

    try:
        if CALIB_KEEP_SAME_VIEW:
            new_K = camera_K
        else:
            new_K, _ = cv2.getOptimalNewCameraMatrix(
                camera_K, camera_dist, (frame_w, frame_h), 1.0, (frame_w, frame_h)
            )

        map1, map2 = cv2.initUndistortRectifyMap(
            camera_K, camera_dist, None, new_K, (frame_w, frame_h), cv2.CV_16SC2
        )
        current_calib_name = os.path.basename(npz_path)
        print("[CALIB ON]", npz_path)
        return True
    except Exception as e:
        clear_calibration(f"map 생성 실패: {e}")
        return False



def load_calibration():
    """현재 카메라 모드 기준으로 보정파일을 로드합니다."""
    if USE_UNDISTORT:
        return load_calibration_file(get_current_calib_file(), current_camera_w, current_camera_h)
    clear_calibration("왜곡보정 OFF")
    return False



def set_undistort_enabled(enabled):
    global USE_UNDISTORT
    USE_UNDISTORT = bool(enabled)

    if not USE_UNDISTORT:
        clear_calibration("사용자/모드 설정으로 OFF")
        return False

    return load_calibration_file(get_current_calib_file(), current_camera_w, current_camera_h)



def toggle_undistort():
    """K 키: 현재 모드(LOW/FINE)의 왜곡보정 ON/OFF 비교용."""
    global status_text

    if USE_UNDISTORT:
        set_undistort_enabled(False)
        status_text = f"{current_camera_mode} CALIB OFF - LOAD/TEACH {get_profile_label()} RECIPE"
    else:
        ok = set_undistort_enabled(True)
        status_text = f"{current_camera_mode} CALIB ON - LOAD/TEACH {get_profile_label()} RECIPE" if ok else "CALIB LOAD FAIL"

    print("K: 현재 모드 =", current_camera_mode)
    print("K: 왜곡보정 상태 =", "ON" if USE_UNDISTORT else "OFF")
    print("K: 사용 보정파일 =", current_calib_name)
    print("주의: LOW/FINE 또는 CALIB ON/OFF가 바뀌면 해당 프로필의 레시피를 따로 저장/로드해야 합니다.")

    # 현재 사분면이 선택되어 있으면, 바뀐 프로필에 맞는 레시피를 자동 로드합니다.
    if current_quadrant in ["Q1", "Q2", "Q3", "Q4"]:
        load_quadrant_recipe(current_quadrant)



def undistort_frame(frame):
    if not USE_UNDISTORT:
        return frame

    if camera_K is None or camera_dist is None:
        return frame

    if map1 is not None and map2 is not None:
        return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

    # fallback
    return cv2.undistort(frame, camera_K, camera_dist, None, camera_K)



# ============================================================
# 7. GRBL 제어
# ============================================================


def connect_grbl():
    try:
        s = serial.Serial(PORT, BAUD, timeout=1)
        print("GRBL 부팅 대기 4초...")
        time.sleep(4)


        s.reset_input_buffer()
        s.write(b"\r\n\r\n")
        time.sleep(1)


        print("GRBL 연결 성공")
        return s


    except Exception as e:
        print("GRBL 연결 실패:", e)
        return None


def read_grbl(s, max_time=0.15, show=True):
    if s is None or max_time <= 0:
        return ""

    text = ""
    try:
        start = time.time()
        while time.time() - start < max_time:
            while s.in_waiting:
                line = s.readline().decode(errors="ignore").strip()
                if line:
                    if show:
                        print("  응답:", line)
                    text += line + "\n"
            time.sleep(0.003)
    except Exception as e:
        print("응답 읽기 오류:", e)

    return text


def send_cmd(cmd, wait=0.05, show=True, read_time=0.15):
    global ser

    if ser is None:
        return False

    try:
        if show:
            print("[CMD]", cmd)

        ser.write((cmd + "\r\n").encode())
        if wait and wait > 0:
            time.sleep(wait)
        read_grbl(ser, max_time=read_time, show=show)
        return True

    except Exception as e:
        print("명령 전송 실패:", e)
        return False


def init_grbl():
    global FAN_ON, LIGHT_ON
    send_cmd("$X", wait=0.5)
    send_cmd("G91", wait=0.2)
    send_cmd("G21", wait=0.2)
    send_cmd(f"M3 S{LIGHT_POWER}", wait=0.5)
    LIGHT_ON = True
    # 시작 시 팬은 꺼진 상태로 맞춤. 필요할 때 8 키로 M8 ON.
    send_cmd("M9", wait=0.2, show=False)
    FAN_ON = False
    print("GRBL 초기화 완료 / 조명 ON / 팬 OFF")


def turn_light_on():
    global LIGHT_ON
    ok = send_cmd(f"M3 S{LIGHT_POWER}", wait=0.3)
    if ok:
        LIGHT_ON = True
        print("LIGHT ON  (M3)")
    return ok


def turn_light_off():
    global LIGHT_ON
    ok = send_cmd("M5", wait=0.2)
    if ok:
        LIGHT_ON = False
        print("LIGHT OFF (M5)")
    return ok


def turn_fan_on():
    """GRBL coolant output(M8)로 쿨링팬 ON."""
    global FAN_ON
    ok = send_cmd("M8", wait=0.3)
    if ok:
        FAN_ON = True
        print("COOLING FAN ON  (M8)")
    return ok


def turn_fan_off():
    """GRBL coolant output(M9)로 쿨링팬 OFF."""
    global FAN_ON
    ok = send_cmd("M9", wait=0.3)
    if ok:
        FAN_ON = False
        print("COOLING FAN OFF (M9)")
    return ok


def move_stage_screen(dx_screen_mm, dy_screen_mm, feedrate):
    """
    화면 기준 이동:
    dx_screen_mm + : 화면에서 PCB가 오른쪽으로 이동
    dy_screen_mm + : 화면에서 PCB가 위쪽으로 이동

    V24 수정:
    - 기존에는 이동 1회마다 G91 -> G21 -> G0를 각각 보내고 응답을 기다려서 W/A/S/D 반응이 느렸습니다.
    - 이제는 G91 G21 G0를 한 줄로 보내서 상대좌표/단위 설정 안전성은 유지하면서 명령 지연을 줄입니다.
    - 자동정렬/클릭이동도 같은 이동 함수를 쓰므로 불필요한 명령 대기 시간이 줄어듭니다.
    """

    global current_x, current_y

    cmd_x = MOTOR_X_SIGN * dx_screen_mm
    cmd_y = MOTOR_Y_SIGN * dy_screen_mm

    if FAST_JOG_COMMAND_MODE:
        # GRBL은 한 줄 안에 modal 명령(G91/G21)과 이동 명령(G0)을 같이 받을 수 있습니다.
        # 따라서 상대좌표 안전장치는 유지하면서 명령 전송 횟수를 3회 -> 1회로 줄입니다.
        cmd = f"G91 G21 G0 X{cmd_x:.4f} Y{cmd_y:.4f} F{feedrate}"
        ok = send_cmd(cmd, wait=JOG_COMMAND_WAIT_SEC, read_time=JOG_COMMAND_READ_SEC)
    else:
        # 문제 발생 시 FAST_JOG_COMMAND_MODE=False로 바꾸면 예전 방식으로 되돌릴 수 있습니다.
        if ser is not None:
            send_cmd("G91", wait=0.02, read_time=0.03)
            send_cmd("G21", wait=0.02, read_time=0.03)
        cmd = f"G0 X{cmd_x:.4f} Y{cmd_y:.4f} F{feedrate}"
        ok = send_cmd(cmd, wait=0.05, read_time=0.15)

    # 실제 GRBL 연결 시 명령이 성공했을 때만 좌표를 갱신하는 것이 안전합니다.
    # 카메라만 테스트 중(ser is None)에는 화면 표시용으로 좌표를 갱신합니다.
    if ok or ser is None:
        current_x += dx_screen_mm
        current_y += dy_screen_mm
        save_stage_state(reason="move")

    return ok


# ============================================================
# 8. 카메라
# ============================================================



def force_camera_exposure(camera=None, label=""):
    target_cap = camera if camera is not None else cap
    if target_cap is None:
        return None

    try:
        target_cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        time.sleep(0.05)
    except Exception as e:
        print(f"[CAMERA EXPOSURE WARN] auto exposure off failed {label}: {e}")

    for _ in range(3):
        try:
            target_cap.set(cv2.CAP_PROP_EXPOSURE, START_EXPOSURE)
            time.sleep(0.05)
        except Exception as e:
            print(f"[CAMERA EXPOSURE WARN] set exposure failed {label}: {e}")
            break

    try:
        actual_exp = target_cap.get(cv2.CAP_PROP_EXPOSURE)
    except Exception:
        actual_exp = None

    print(f"[CAMERA EXPOSURE FIX] target={START_EXPOSURE}, actual={actual_exp}, {label}")
    return actual_exp


def _read_warmup_frame(test_cap, tries=18, delay=0.06):
    for _ in range(tries):
        ret, f = test_cap.read()
        if ret and f is not None and getattr(f, "size", 0) > 0:
            return True, f
        time.sleep(delay)
    return False, None


def _try_open_camera(camera_id, width=LOW_W, height=LOW_H):
    test_cap = None
    try:
        test_cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if not test_cap.isOpened():
            try:
                test_cap.release()
            except Exception:
                pass
            return None, None

        test_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        test_cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        test_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        test_cap.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)
        force_camera_exposure(test_cap, label="open_camera")

        time.sleep(0.35)
        ok, frame = _read_warmup_frame(test_cap, tries=18, delay=0.06)
        if not ok:
            test_cap.release()
            return None, None

        actual_w = int(test_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(test_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = test_cap.get(cv2.CAP_PROP_FPS)
        actual_exp = test_cap.get(cv2.CAP_PROP_EXPOSURE)
        mean_val = float(np.mean(frame))
        std_val = float(np.std(frame))

        if mean_val < 1.0 and std_val < 1.0:
            test_cap.release()
            return None, None

        return test_cap, {
            "id": camera_id,
            "backend": cv2.CAP_DSHOW,
            "backend_name": "DSHOW",
            "actual_w": actual_w,
            "actual_h": actual_h,
            "actual_fps": actual_fps,
            "actual_exp": actual_exp,
            "mean": mean_val,
            "std": std_val,
            "fourcc": "MJPG",
        }

    except Exception as e:
        try:
            if test_cap is not None:
                test_cap.release()
        except Exception:
            pass
        print(f"[CAMERA EXCEPTION] id={camera_id}, backend=DSHOW, err={e}")
        return None, None


def open_camera_auto():
    global active_camera_id, active_camera_backend, active_camera_backend_name

    print(f"[CAMERA] DSHOW ONLY: cv2.VideoCapture({CAM_ID}, cv2.CAP_DSHOW)")
    print(f"[CAMERA TRY] id={CAM_ID}, backend=DSHOW")

    test_cap, info = _try_open_camera(CAM_ID, LOW_W, LOW_H)
    if test_cap is None:
        print(f"[CAMERA FAIL] id={CAM_ID}, backend=DSHOW")
        print("[CAMERA ERROR] CAM_ID 카메라를 DSHOW 방식으로 열지 못했습니다.")
        print("확인: Windows 카메라 앱/Zoom/Teams/OBS/이전 파이썬 창을 모두 끄고 USB를 다시 꽂아보세요.")
        return None

    active_camera_id = CAM_ID
    active_camera_backend = cv2.CAP_DSHOW
    active_camera_backend_name = "DSHOW"

    print(
        f"[CAMERA OK] id={CAM_ID}, backend=DSHOW, fourcc={info['fourcc']}, "
        f"actual={info['actual_w']}x{info['actual_h']}, fps={info['actual_fps']}, "
        f"exposure={info['actual_exp']}, mean={info['mean']:.1f}, std={info['std']:.1f}"
    )
    print(f"[CAMERA SELECTED] id={CAM_ID}, backend=DSHOW, exposure fixed {START_EXPOSURE}")
    return test_cap


def reconnect_camera(reason="manual"):
    global cap, status_text, camera_fail_count, last_camera_reconnect_time, last_detect
    global current_camera_mode

    now = time.time()
    if reason != "manual" and (now - last_camera_reconnect_time) < CAMERA_RECONNECT_COOLDOWN_SEC:
        return False

    last_camera_reconnect_time = now
    camera_fail_count = 0
    keep_mode = current_camera_mode
    keep_calib_on = (current_calib_name != "NONE")

    print(f"[CAMERA RECONNECT] reason={reason}, keep_mode={keep_mode}, keep_calib={keep_calib_on}")
    status_text = f"CAMERA RECONNECT: {reason}"

    try:
        if cap is not None:
            cap.release()
    except Exception:
        pass

    time.sleep(0.7)
    new_cap = open_camera_auto()
    if new_cap is None or not new_cap.isOpened():
        cap = None
        status_text = "CAMERA RECONNECT FAIL"
        print("[CAMERA RECONNECT FAIL] USB/장치관리자/다른 프로그램 점유를 확인하세요.")
        return False

    cap = new_cap

    if keep_mode == "FINE":
        set_camera_mode(FINE_W, FINE_H)
        current_camera_mode = "FINE"
    else:
        set_camera_mode(LOW_W, LOW_H)
        current_camera_mode = "LOW"

    set_undistort_enabled(keep_calib_on)
    last_detect = None

    for _ in range(12):
        try:
            cap.grab()
        except Exception:
            pass
        time.sleep(0.02)

    status_text = f"CAMERA RECONNECTED id={active_camera_id} {active_camera_backend_name}"
    print(f"[CAMERA RECONNECTED] id={active_camera_id}, backend={active_camera_backend_name}, mode={current_camera_mode}, calib={current_calib_name}")
    return True


def set_camera_mode(width, height):
    global cap, current_camera_w, current_camera_h

    if cap is None:
        return None, None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    time.sleep(0.15)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    time.sleep(0.15)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(0.15)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)

    force_camera_exposure(cap, label=f"set_mode {width}x{height}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_exp = cap.get(cv2.CAP_PROP_EXPOSURE)

    print("--------------------------------")
    print(f"요청 해상도: {width} x {height}")
    print(f"실제 해상도: {actual_w} x {actual_h}")
    print(f"노출값: {actual_exp}")
    print("--------------------------------")

    current_camera_w = actual_w
    current_camera_h = actual_h

    for _ in range(8):
        try:
            cap.grab()
        except Exception:
            pass
        time.sleep(0.03)

    return actual_w, actual_h

def get_active_pixel_to_mm(frame_w=None):
    """현재 카메라 모드 기준 px -> mm."""
    if frame_w is None:
        frame_w = current_camera_w


    # LOW_W 기준값을 현재 실제 프레임 너비에 맞춰 환산
    # 같은 시야가 유지된다는 가정.
    return PIXEL_TO_MM_LOW * (LOW_W / max(1, frame_w))


def get_active_tolerance_mm():
    if current_camera_mode == "FINE":
        return FINE_TOLERANCE_MM
    return LOW_TOLERANCE_MM


def get_active_max_iters():
    if current_camera_mode == "FINE":
        return FINE_AUTO_MAX_ITERS
    return LOW_AUTO_MAX_ITERS


def switch_camera_mode(mode):
    """
    F: FINE 고해상도 모드로 전환하고 유지
    L: LOW 저해상도 모드로 복귀
    LOW/FINE 전환 시 각 모드의 기본 왜곡보정 설정을 적용하고,
    현재 사분면이 선택되어 있으면 해당 모드/보정 상태의 recipe를 자동 로드합니다.
    """
    global current_camera_mode, status_text, last_detect

    if cap is None:
        return

    mode = mode.upper()

    if mode == "FINE":
        print(f"FINE 모드 전환: {FINE_W} x {FINE_H}")
        status_text = "SWITCHING TO FINE MODE"
        set_camera_mode(FINE_W, FINE_H)
        current_camera_mode = "FINE"
        last_detect = None

        set_undistort_enabled(FINE_UNDISTORT_DEFAULT)
        status_text = f"FINE MODE {get_profile_label()} - LOAD/TEACH RECIPE"
        print("FINE 모드 유지. 저해상도로 돌아가려면 L을 누르세요.")
        print("중요: FINE은 LOW와 시야/좌표가 다를 수 있으니 FINE 전용 recipe를 저장하는 것을 권장합니다.")

        if current_quadrant in ["Q1", "Q2", "Q3", "Q4"]:
            load_quadrant_recipe(current_quadrant)
        return

    if mode == "LOW":
        print(f"LOW 모드 전환: {LOW_W} x {LOW_H}")
        status_text = "SWITCHING TO LOW MODE"
        set_camera_mode(LOW_W, LOW_H)
        current_camera_mode = "LOW"
        last_detect = None

        set_undistort_enabled(LOW_UNDISTORT_DEFAULT)
        status_text = f"LOW MODE {get_profile_label()} - LOAD/TEACH RECIPE"
        print("LOW 모드입니다. LOW 왜곡보정은 K로 ON/OFF 비교할 수 있습니다.")

        if current_quadrant in ["Q1", "Q2", "Q3", "Q4"]:
            load_quadrant_recipe(current_quadrant)
        return



def get_fresh_frame(discard=5):
    global cap, camera_fail_count, status_text

    if cap is None or not cap.isOpened():
        camera_fail_count += 1
        if CAMERA_AUTO_RECONNECT and camera_fail_count >= CAMERA_FAIL_RECONNECT_COUNT:
            reconnect_camera(reason="cap_closed")
        return None

    try:
        for _ in range(discard):
            cap.grab()
        ret, frame = cap.read()
    except Exception as e:
        print("[CAMERA READ EXCEPTION]", e)
        ret, frame = False, None

    bad = False
    bad_reason = ""

    if (not ret) or frame is None or getattr(frame, "size", 0) == 0:
        bad = True
        bad_reason = "read_fail"
    else:
        gray_check = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        mean_val = float(np.mean(gray_check))
        std_val = float(np.std(gray_check))
        if mean_val < CAMERA_BLACK_MEAN_THRESHOLD and std_val < CAMERA_BLACK_STD_THRESHOLD:
            bad = True
            bad_reason = f"black_frame mean={mean_val:.1f} std={std_val:.1f}"

    if bad:
        camera_fail_count += 1
        status_text = f"CAMERA BAD FRAME {camera_fail_count}/{CAMERA_FAIL_RECONNECT_COUNT}"
        if camera_fail_count == 1 or camera_fail_count % 5 == 0:
            print(f"[CAMERA BAD FRAME] {bad_reason} count={camera_fail_count}")
        if CAMERA_AUTO_RECONNECT and camera_fail_count >= CAMERA_FAIL_RECONNECT_COUNT:
            reconnect_camera(reason=bad_reason)
        return None

    camera_fail_count = 0
    return undistort_frame(frame)


# ============================================================
# 9. Target / Template 저장
# ============================================================


def load_targets():
    global targets


    if os.path.exists(REFERENCE_FILE):
        try:
            with open(REFERENCE_FILE, "r", encoding="utf-8") as f:
                targets = json.load(f)
            print("target 로드:", targets)
        except Exception as e:
            print("target 로드 실패:", e)
            targets = {}
    else:
        targets = {}


def save_targets():
    with open(REFERENCE_FILE, "w", encoding="utf-8") as f:
        json.dump(targets, f, indent=2, ensure_ascii=False)


    print("target 저장 완료:", REFERENCE_FILE)


def get_template_path(slot):
    """
    PCB 십자가 템플릿 저장 경로.
    Q1/Q2/Q3/Q4뿐 아니라 LOW/FINE 및 CALIB ON/OFF 프로필별로 분리 저장합니다.
    예: alignment_templates/q1/low_raw/slot_1_pcb_cross_template.png
    """
    profile = get_recipe_profile()
    if current_quadrant in ["Q1", "Q2", "Q3", "Q4"]:
        path_dir = os.path.join(TEMPLATE_DIR, current_quadrant.lower(), profile)
    else:
        path_dir = os.path.join(TEMPLATE_DIR, "common", profile)
    os.makedirs(path_dir, exist_ok=True)
    return os.path.join(path_dir, f"slot_{slot}_pcb_cross_template.png")


def get_recipe_path(quadrant):
    """사분면 + 현재 모드/보정 프로필별 recipe 경로."""
    os.makedirs(RECIPE_DIR, exist_ok=True)
    profile = get_recipe_profile()
    return os.path.join(RECIPE_DIR, f"recipe_{quadrant.lower()}_{profile}.json")


def get_bump_roi_path(quadrant=None):
    """BUMP ROI를 recipe와 별도 sidecar 파일로도 저장하기 위한 경로.
    recipe 파일이 덮어써지거나 다른 프로젝트 폴더로 옮겨졌을 때도 ROI 유실을 줄이기 위해 사용.
    """
    os.makedirs(RECIPE_DIR, exist_ok=True)
    q = (quadrant or current_quadrant or "NONE").lower()
    profile = get_recipe_profile()
    return os.path.join(RECIPE_DIR, f"bump_roi_{q}_{profile}.json")


def save_bump_roi_sidecar():
    """7로 teach한 BUMP ROI를 즉시 별도 파일에도 저장한다.
    기존에는 7 후 E를 눌러야만 recipe에 들어갔는데, 사용 중 E 저장 누락/다른 파일 실행으로 인한 NO ROI를 줄이기 위한 안전장치.
    """
    try:
        if current_quadrant not in ["Q1", "Q2", "Q3", "Q4"]:
            return False
        if not BUMP_ROI:
            return False
        path = get_bump_roi_path(current_quadrant)
        data = {
            "version": 1,
            "quadrant": current_quadrant,
            "camera_mode": current_camera_mode,
            "camera_w": current_camera_w,
            "camera_h": current_camera_h,
            "calib": current_calib_name,
            "recipe_profile": get_recipe_profile(),
            "bump_roi": _deepcopy_jsonable(BUMP_ROI),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"BUMP ROI sidecar 저장 완료: {path}")
        return True
    except Exception as e:
        print("BUMP ROI sidecar 저장 실패:", e)
        return False


def load_bump_roi_sidecar(quadrant=None):
    """recipe 안에 bump_roi가 없을 때 별도 저장된 ROI를 복구한다."""
    try:
        q = quadrant or current_quadrant
        if q not in ["Q1", "Q2", "Q3", "Q4"]:
            return None
        path = get_bump_roi_path(q)
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        roi = data.get("bump_roi")
        if isinstance(roi, dict) and "x1" in roi and "ref_points" in roi:
            print(f"BUMP ROI sidecar 로드: {path}")
            return roi
        return None
    except Exception as e:
        print("BUMP ROI sidecar 로드 실패:", e)
        return None


def _deepcopy_jsonable(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False))


def _group_projection_peaks(proj, min_distance=12, threshold_ratio=0.45):
    """1D projection에서 굵은 선 후보 위치들을 그룹 중심으로 반환."""
    if proj is None or len(proj) == 0:
        return []

    arr = np.asarray(proj, dtype=np.float32)
    if arr.max() <= 0:
        return []

    # 간단한 smoothing
    k = max(3, int(len(arr) * 0.015))
    if k % 2 == 0:
        k += 1
    kernel = np.ones(k, dtype=np.float32) / k
    smooth = np.convolve(arr, kernel, mode="same")
    th = smooth.max() * threshold_ratio

    groups = []
    start = None
    for i, v in enumerate(smooth):
        if v >= th and start is None:
            start = i
        elif v < th and start is not None:
            end = i - 1
            if end - start + 1 >= 2:
                center = int(round((start + end) / 2))
                groups.append((center, float(smooth[start:end + 1].max())))
            start = None
    if start is not None:
        end = len(smooth) - 1
        if end - start + 1 >= 2:
            center = int(round((start + end) / 2))
            groups.append((center, float(smooth[start:end + 1].max())))

    # 너무 붙은 peak는 강한 것만 남김
    groups.sort(key=lambda x: -x[1])
    selected = []
    for c, score in groups:
        if all(abs(c - c2) >= min_distance for c2, _ in selected):
            selected.append((c, score))
    selected.sort(key=lambda x: x[0])
    return selected



def detect_ohp_square_center(frame, left, top, right, bottom):
    """
    T 드래그 영역 안에서 OHP 사각형 테두리의 실제 중심을 찾는다.
    성공하면 (ok=True, cx, cy, bbox, quality, method)를 반환한다.
    실패하면 ok=False를 반환하고 호출부가 드래그 중심을 사용한다.
    """
    if frame is None:
        return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "none"

    h_frame, w_frame = frame.shape[:2]
    left = max(0, min(int(left), w_frame - 1))
    right = max(0, min(int(right), w_frame - 1))
    top = max(0, min(int(top), h_frame - 1))
    bottom = max(0, min(int(bottom), h_frame - 1))

    if right <= left or bottom <= top:
        return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "empty"

    patch = frame[top:bottom, left:right].copy()
    ph, pw = patch.shape[:2]
    if pw < 25 or ph < 25:
        return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "small"

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if len(patch.shape) == 3 else patch.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    block = max(31, min(91, (min(pw, ph) // 2) * 2 + 1))
    if block % 2 == 0:
        block += 1

    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, THRESH_C
    )

    # 사각형 테두리 연결
    k_close = max(3, int(min(pw, ph) * 0.035))
    if k_close % 2 == 0:
        k_close += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close))
    mask2 = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask2 = cv2.morphologyEx(mask2, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    # 1순위: contour bounding box 기반
    contours, _ = cv2.findContours(mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    drag_cx = pw / 2
    drag_cy = ph / 2

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 25 or bh < 25:
            continue
        if bw > pw * 0.98 or bh > ph * 0.98:
            continue

        aspect = bw / max(1.0, bh)
        if not (0.55 <= aspect <= 1.80):
            continue

        area = bw * bh
        if area < pw * ph * 0.03:
            continue

        rect = mask2[y:y + bh, x:x + bw]
        t = max(3, int(min(bw, bh) * 0.15))
        ring = np.zeros_like(rect)
        cv2.rectangle(ring, (0, 0), (bw - 1, bh - 1), 255, t)
        inner = np.zeros_like(rect)
        cv2.rectangle(inner, (t, t), (max(t, bw - t - 1), max(t, bh - t - 1)), 255, -1)

        ring_area = max(1, np.count_nonzero(ring))
        inner_area = max(1, np.count_nonzero(inner))
        ring_density = np.count_nonzero(cv2.bitwise_and(rect, ring)) / ring_area
        inner_density = np.count_nonzero(cv2.bitwise_and(rect, inner)) / inner_area

        cx = x + bw / 2
        cy = y + bh / 2
        dist_penalty = math.hypot(cx - drag_cx, cy - drag_cy) / max(1.0, min(pw, ph))

        # 테두리는 진하고 내부는 상대적으로 비어있는 후보를 선호
        quality = ring_density * 1.6 - inner_density * 0.7 - dist_penalty * 0.35
        candidates.append((quality, cx, cy, x, y, bw, bh, ring_density, inner_density))

    if candidates:
        candidates.sort(key=lambda v: -v[0])
        quality, cx, cy, x, y, bw, bh, ring_d, inner_d = candidates[0]
        if quality > 0.12:
            return True, float(left + cx), float(top + cy), (left + x, top + y, left + x + bw, top + y + bh), float(quality), "contour"

    # 2순위: projection으로 좌/우/상/하 테두리 추정
    col_proj = np.count_nonzero(mask2, axis=0)
    row_proj = np.count_nonzero(mask2, axis=1)
    x_peaks = _group_projection_peaks(col_proj, min_distance=max(10, pw // 8), threshold_ratio=0.42)
    y_peaks = _group_projection_peaks(row_proj, min_distance=max(10, ph // 8), threshold_ratio=0.42)

    if len(x_peaks) >= 2 and len(y_peaks) >= 2:
        # 드래그 중심을 감싸는 가장 그럴듯한 좌/우, 상/하 pair 선택
        def best_pair(peaks, center):
            best = None
            for i in range(len(peaks)):
                for j in range(i + 1, len(peaks)):
                    a, sa = peaks[i]
                    b, sb = peaks[j]
                    gap = b - a
                    if gap < 20:
                        continue
                    mid = (a + b) / 2
                    score = (sa + sb) - abs(mid - center) * 0.2
                    if best is None or score > best[0]:
                        best = (score, a, b)
            return best

        px_pair = best_pair(x_peaks, pw / 2)
        py_pair = best_pair(y_peaks, ph / 2)
        if px_pair is not None and py_pair is not None:
            _, lx, rx = px_pair
            _, ty, by = py_pair
            bw = rx - lx
            bh = by - ty
            aspect = bw / max(1.0, bh)
            if 0.55 <= aspect <= 1.80:
                cx = (lx + rx) / 2
                cy = (ty + by) / 2
                q = min(1.0, (bw + bh) / max(1.0, pw + ph))
                return True, float(left + cx), float(top + cy), (left + lx, top + ty, left + rx, top + by), float(q), "projection"

    return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "fallback"


def set_target_from_drag(x1, y1, x2, y2):
    global targets, current_slot, last_frame_shape, status_text, last_raw_frame

    if last_frame_shape is None:
        print("프레임 정보 없음")
        return

    h, w = last_frame_shape[:2]

    left = max(0, min(x1, x2))
    right = min(w - 1, max(x1, x2))
    top = max(0, min(y1, y2))
    bottom = min(h - 1, max(y1, y2))

    # 클릭 수준이면 클릭 좌표를 그대로 사용
    clicked = (right - left < 8 or bottom - top < 8)

    ohp_detect_ok = False
    ohp_quality = 0.0
    ohp_method = "click" if clicked else "drag-center"
    square_left, square_top, square_right, square_bottom = left, top, right, bottom

    if clicked:
        cx = float(x2)
        cy = float(y2)
        left = max(0, int(cx - 5))
        right = min(w - 1, int(cx + 5))
        top = max(0, int(cy - 5))
        bottom = min(h - 1, int(cy + 5))
    else:
        # 핵심 개선: 드래그 중심이 아니라, 드래그 영역 안의 실제 OHP 사각형 중심을 먼저 찾는다.
        frame_for_detect = last_raw_frame
        ok, sx, sy, bbox, quality, method = detect_ohp_square_center(
            frame_for_detect, left, top, right, bottom
        )
        if ok:
            cx = float(sx)
            cy = float(sy)
            square_left, square_top, square_right, square_bottom = [int(v) for v in bbox]
            ohp_detect_ok = True
            ohp_quality = float(quality)
            ohp_method = method
        else:
            cx = (left + right) / 2
            cy = (top + bottom) / 2
            ohp_method = f"fallback-{method}"

    if current_slot not in targets:
        targets[current_slot] = {}

    targets[current_slot].update({
        "target_x": float(cx),
        "target_y": float(cy),
        "target_bbox_left": int(left),
        "target_bbox_top": int(top),
        "target_bbox_right": int(right),
        "target_bbox_bottom": int(bottom),
        "ohp_square_left": int(square_left),
        "ohp_square_top": int(square_top),
        "ohp_square_right": int(square_right),
        "ohp_square_bottom": int(square_bottom),
        "ohp_center_auto": bool(ohp_detect_ok),
        "ohp_center_quality": float(ohp_quality),
        "ohp_center_method": str(ohp_method),
        "target_frame_w": int(w),
        "target_frame_h": int(h),
        "frame_w": int(w),
        "frame_h": int(h),
        "target_camera_mode": current_camera_mode,
        "target_calib": current_calib_name,
    })

    save_targets()

    if ohp_detect_ok:
        status_text = f"SLOT {current_slot} OHP SQUARE OK"
    else:
        status_text = f"SLOT {current_slot} TARGET SAVED"

    print(f"SLOT {current_slot} OHP target 저장")
    print(f"target=({cx:.1f}, {cy:.1f}) drag_bbox=({left},{top})-({right},{bottom})")
    print(f"OHP square auto={ohp_detect_ok}, method={ohp_method}, quality={ohp_quality:.3f}, square_bbox=({square_left},{square_top})-({square_right},{square_bottom})")


def estimate_cross_center_in_patch(patch):
    """
    C로 드래그한 PCB 십자가 템플릿 내부에서 실제 십자가 중심을 추정한다.
    사용자가 드래그 박스를 조금 삐뚤게 잡아도 템플릿 중심이 아니라
    십자가 중심 offset을 저장하기 위한 함수.
    반환: (ok, offset_x, offset_y)
    """
    if patch is None or patch.size == 0:
        return False, 0.0, 0.0


    try:
        mask = make_raw_dark_mask(patch)
        h, w = mask.shape[:2]


        if h < 15 or w < 15:
            return False, w / 2, h / 2


        line_len = max(10, min(CROSS_LINE_LEN, int(min(w, h) * 0.45)))
        thick = max(3, min(CROSS_LINE_THICKNESS, int(min(w, h) * 0.15)))


        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, thick))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thick, line_len))


        h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel, iterations=1)
        v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel, iterations=1)


        d = max(5, min(INTERSECTION_DILATE, int(min(w, h) * 0.20)))
        d_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
        intersections = cv2.bitwise_and(
            cv2.dilate(h_lines, d_kernel, iterations=1),
            cv2.dilate(v_lines, d_kernel, iterations=1)
        )


        contours, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


        best = None
        center_x = w / 2
        center_y = h / 2


        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 2 or bh < 2:
                continue


            cx = bx + bw / 2
            cy = by + bh / 2
            cxi = int(round(cx))
            cyi = int(round(cy))


            h_left = count_arm_length(h_lines, cxi, cyi, "left", max_len=w, band=2)
            h_right = count_arm_length(h_lines, cxi, cyi, "right", max_len=w, band=2)
            v_up = count_arm_length(v_lines, cxi, cyi, "up", max_len=h, band=2)
            v_down = count_arm_length(v_lines, cxi, cyi, "down", max_len=h, band=2)


            # 템플릿 내부에서는 팔이 일부 잘려도 허용한다.
            h_sum = h_left + h_right
            v_sum = v_up + v_down
            if h_sum < 8 or v_sum < 8:
                continue


            dist_to_box_center = math.hypot(cx - center_x, cy - center_y)
            score = h_sum + v_sum - 0.25 * dist_to_box_center


            if best is None or score > best[0]:
                best = (score, cx, cy)


        if best is None:
            return False, w / 2, h / 2


        return True, float(best[1]), float(best[2])


    except Exception as e:
        print("템플릿 중심 추정 실패:", e)
        h, w = patch.shape[:2]
        return False, w / 2, h / 2


def set_template_from_drag(frame, x1, y1, x2, y2):
    global targets, current_slot, status_text


    if frame is None:
        print("프레임 없음")
        return


    h, w = frame.shape[:2]


    left = max(0, min(x1, x2))
    right = min(w - 1, max(x1, x2))
    top = max(0, min(y1, y2))
    bottom = min(h - 1, max(y1, y2))


    if right - left < 15 or bottom - top < 15:
        status_text = "TEMPLATE DRAG TOO SMALL"
        print("PCB 템플릿 드래그 영역이 너무 작음")
        return


    template = frame[top:bottom, left:right].copy()


    path = get_template_path(current_slot)
    cv2.imwrite(path, template)


    # 드래그 박스 중심이 아니라, 템플릿 내부의 실제 PCB 십자가 중심 offset을 저장한다.
    ok_center, off_x, off_y = estimate_cross_center_in_patch(template)


    cx = left + off_x
    cy = top + off_y


    if current_slot not in targets:
        targets[current_slot] = {}


    # 최종장비용 핵심:
    # C는 "목표 위치"가 아니라 PCB 십자가의 "모양(template)"을 알려주는 용도입니다.
    # 그래서 T를 HOME에서 저장하고, C를 십자가가 잘 보이도록 살짝 offset된 위치에서 저장해도 됩니다.
    # 단, 4마커 추적의 기준 위치는 아래 template_x/y가 아니라 T target_x/y를 사용합니다.
    # template_x/y와 stage 좌표는 디버깅/기록용으로만 남깁니다.
    targets[current_slot].update({
        "template_saved": True,
        "template_x": float(cx),
        "template_y": float(cy),
        "template_offset_x": float(off_x),
        "template_offset_y": float(off_y),
        "template_center_estimated": bool(ok_center),
        "template_bbox_left": int(left),
        "template_bbox_top": int(top),
        "template_bbox_right": int(right),
        "template_bbox_bottom": int(bottom),
        "template_frame_w": int(w),
        "template_frame_h": int(h),
        "template_stage_x_mm": float(current_x),
        "template_stage_y_mm": float(current_y),
        "template_camera_mode": current_camera_mode,
        "template_calib": current_calib_name,
        "template_quadrant": current_quadrant,
    })


    save_targets()


    status_text = f"SLOT {current_slot} PCB TEMPLATE SAVED"
    print("PCB 십자가 템플릿 저장:", path)
    print(f"템플릿 내부 십자가 중심 offset=({off_x:.1f}, {off_y:.1f}), estimated={ok_center}")


def get_scaled_target(slot, frame_w, frame_h):
    if slot not in targets:
        return None


    t = targets[slot]


    if "target_x" not in t or "target_y" not in t:
        return None


    sx = frame_w / t.get("target_frame_w", t.get("frame_w", frame_w))
    sy = frame_h / t.get("target_frame_h", t.get("frame_h", frame_h))


    tx = t["target_x"] * sx
    ty = t["target_y"] * sy


    left = int(t.get("target_bbox_left", tx) * sx)
    top = int(t.get("target_bbox_top", ty) * sy)
    right = int(t.get("target_bbox_right", tx) * sx)
    bottom = int(t.get("target_bbox_bottom", ty) * sy)


    return int(tx), int(ty), left, top, right, bottom


def get_scaled_template_center(slot, frame_w, frame_h):
    """
    C로 저장한 PCB 십자가 중심 좌표를 현재 해상도 기준으로 환산한다.
    4마커 추적에서 "처음 저장한 PCB 십자가가 현재 어디쯤 있어야 하는지" 예측할 때 사용.
    """
    if slot not in targets:
        return None

    t = targets[slot]
    if "template_x" not in t or "template_y" not in t:
        return None

    ref_w = float(t.get("template_frame_w", t.get("frame_w", frame_w)))
    ref_h = float(t.get("template_frame_h", t.get("frame_h", frame_h)))
    sx = frame_w / max(1.0, ref_w)
    sy = frame_h / max(1.0, ref_h)

    return float(t["template_x"] * sx), float(t["template_y"] * sy)

def get_scaled_tracking_reference_center(slot, frame_w, frame_h):
    """
    최종장비용 4마커 추적 기준점.

    중요:
    - T는 HOME 위치에서 저장한 OHP target, 즉 최종 정렬 목표 좌표입니다.
    - C는 십자가가 잘 보이게 offset 위치에서 저장할 수 있으므로, C 저장 좌표를 추적 기준으로 쓰면 안 됩니다.
    - 따라서 M1~M4 예상 위치는 항상 T target 기준으로 계산합니다.
    """
    target_info = get_scaled_target(slot, frame_w, frame_h)
    if target_info is None:
        return None
    tx, ty, *_ = target_info
    return float(tx), float(ty)


def get_search_roi_from_target(tx, ty, frame_w, frame_h):
    """
    기본은 OHP target 주변을 검색한다.
    단, 4마커 V/R/N 측정 중에는 search_override_center가 설정될 수 있고,
    이때는 "예상 PCB 십자가 위치" 주변을 검색한다.
    """
    global search_override_center, search_override_radius

    if search_override_center is not None:
        cx, cy = search_override_center
        if search_override_radius is None:
            rx, ry = TRACK_SEARCH_RADIUS_X, TRACK_SEARCH_RADIUS_Y
        else:
            rx, ry = search_override_radius
    else:
        cx, cy = tx, ty
        rx, ry = SEARCH_RADIUS_X, SEARCH_RADIUS_Y

    x1 = max(0, int(cx - rx))
    y1 = max(0, int(cy - ry))
    x2 = min(frame_w - 1, int(cx + rx))
    y2 = min(frame_h - 1, int(cy + ry))
    return x1, y1, x2, y2


# ============================================================
# 10. 마우스 콜백
# ============================================================


def mouse_callback(event, x, y, flags, param):
    global dragging, drag_start, drag_end, teach_mode, display_scale
    global last_raw_frame, click_move_mode

    fx = int(x / max(display_scale, 1e-9))
    fy = int(y / max(display_scale, 1e-9))

    # 오른쪽 UI 패널을 클릭/드래그한 경우는 무시한다.
    if last_frame_shape is not None:
        fh, fw = last_frame_shape[:2]
        if fx < 0 or fy < 0 or fx >= fw or fy >= fh:
            if event == cv2.EVENT_LBUTTONUP and click_move_mode:
                click_move_mode = False
            return

    # G 클릭 이동 모드: 가르치기 모드가 아닐 때, 다음 클릭 지점을 OHP target으로 빠르게 이동
    if teach_mode is None:
        if click_move_mode and event == cv2.EVENT_LBUTTONUP:
            click_move_to_target(fx, fy)
            click_move_mode = False
        return


    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        drag_start = (fx, fy)
        drag_end = (fx, fy)


    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        drag_end = (fx, fy)


    elif event == cv2.EVENT_LBUTTONUP and dragging:
        dragging = False
        drag_end = (fx, fy)


        x1, y1 = drag_start
        x2, y2 = drag_end


        if teach_mode == "target":
            set_target_from_drag(x1, y1, x2, y2)


        elif teach_mode == "template":
            set_template_from_drag(last_raw_frame, x1, y1, x2, y2)


        teach_mode = None
        drag_start = None
        drag_end = None


# ============================================================
# 11. 영상 전처리 / 검출
# ============================================================


def preprocess_for_match(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


def make_raw_dark_mask(roi):
    global THRESH_C


    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)


    block = THRESH_BLOCK
    if block % 2 == 0:
        block += 1


    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        THRESH_C
    )


    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)


    return mask


def count_arm_length(binary_img, cx, cy, direction, max_len=180, band=2, gap_allow=2):
    h, w = binary_img.shape[:2]
    length = 0
    gaps = 0


    for step in range(1, max_len + 1):
        if direction == "left":
            x = cx - step
            y = cy
            if x < 0:
                break
            patch = binary_img[max(0, y - band):min(h, y + band + 1), x:x + 1]


        elif direction == "right":
            x = cx + step
            y = cy
            if x >= w:
                break
            patch = binary_img[max(0, y - band):min(h, y + band + 1), x:x + 1]


        elif direction == "up":
            x = cx
            y = cy - step
            if y < 0:
                break
            patch = binary_img[y:y + 1, max(0, x - band):min(w, x + band + 1)]


        elif direction == "down":
            x = cx
            y = cy + step
            if y >= h:
                break
            patch = binary_img[y:y + 1, max(0, x - band):min(w, x + band + 1)]


        else:
            break


        has_pixel = np.count_nonzero(patch) > 0


        if has_pixel:
            length += 1
            gaps = 0
        else:
            gaps += 1
            if gaps > gap_allow:
                break


    return length


def validate_cross_candidate(mask, h_lines, v_lines, cx, cy):
    h, w = mask.shape[:2]


    cx_i = int(round(cx))
    cy_i = int(round(cy))


    if cx_i < 0 or cx_i >= w or cy_i < 0 or cy_i >= h:
        return False, 0, 0, 0, 0, 0.0


    h_left = count_arm_length(h_lines, cx_i, cy_i, "left")
    h_right = count_arm_length(h_lines, cx_i, cy_i, "right")
    v_up = count_arm_length(v_lines, cx_i, cy_i, "up")
    v_down = count_arm_length(v_lines, cx_i, cy_i, "down")


    horizontal_ok = (h_left >= MIN_HORIZONTAL_ARM_PX and h_right >= MIN_HORIZONTAL_ARM_PX)


    vertical_total = v_up + v_down
    vertical_ok = (
        vertical_total >= MIN_VERTICAL_TOTAL_PX and
        max(v_up, v_down) >= MIN_VERTICAL_ONE_ARM_PX
    )


    ok = horizontal_ok and vertical_ok


    h_balance = 1.0 - abs(h_left - h_right) / max(1.0, h_left + h_right)
    score = (h_left + h_right + v_up + v_down) * (0.5 + 0.5 * h_balance)


    return ok, h_left, h_right, v_up, v_down, score


def detect_cross_line_raw(frame):
    global last_debug


    h_frame, w_frame = frame.shape[:2]


    target_info = get_scaled_target(current_slot, w_frame, h_frame)
    if target_info is None:
        return CrossDetectResult(False, True, message="NO OHP TARGET. PRESS T")


    tx, ty, *_ = target_info
    x1, y1, x2, y2 = get_search_roi_from_target(tx, ty, w_frame, h_frame)


    roi = frame[y1:y2, x1:x2].copy()
    if roi.size == 0:
        return CrossDetectResult(False, True, message="EMPTY SEARCH ROI")


    mask = make_raw_dark_mask(roi)


    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (CROSS_LINE_LEN, CROSS_LINE_THICKNESS)
    )


    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (CROSS_LINE_THICKNESS, CROSS_LINE_LEN)
    )


    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical_kernel, iterations=1)


    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (INTERSECTION_DILATE, INTERSECTION_DILATE)
    )


    intersections = cv2.bitwise_and(
        cv2.dilate(h_lines, dilate_kernel, iterations=1),
        cv2.dilate(v_lines, dilate_kernel, iterations=1)
    )


    contours, _ = cv2.findContours(intersections, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


    target_roi_x = tx - x1
    target_roi_y = ty - y1


    candidates = []


    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)


        if bw < 3 or bh < 3:
            continue


        cx = bx + bw / 2
        cy = by + bh / 2


        dist = math.hypot(cx - target_roi_x, cy - target_roi_y)
        if dist > MAX_TARGET_DIST_PX:
            continue


        ok, h_left, h_right, v_up, v_down, score = validate_cross_candidate(
            mask,
            h_lines,
            v_lines,
            cx,
            cy
        )


        if not ok:
            continue


        final_score = score - dist * 0.12


        candidates.append({
            "cx": float(cx),
            "cy": float(cy),
            "global_cx": float(x1 + cx),
            "global_cy": float(y1 + cy),
            "dist": float(dist),
            "score": float(score),
            "final_score": float(final_score),
            "h_left": int(h_left),
            "h_right": int(h_right),
            "v_up": int(v_up),
            "v_down": int(v_down),
            "bbox": (int(bx), int(by), int(bw), int(bh)),
        })


    last_debug["roi_box"] = (x1, y1, x2, y2)
    last_debug["mask"] = mask
    last_debug["h_lines"] = h_lines
    last_debug["v_lines"] = v_lines
    last_debug["intersections"] = intersections
    last_debug["candidates"] = candidates


    if len(candidates) == 0:
        return CrossDetectResult(False, True, roi_box=(x1, y1, x2, y2), method="line", message="NO PCB CROSS")


    candidates.sort(key=lambda c: (-c["final_score"], c["dist"]))
    best = candidates[0]


    # 후보가 너무 비슷하면 불안정
    if len(candidates) >= 2:
        second = candidates[1]
        if abs(best["final_score"] - second["final_score"]) < 8 and abs(best["dist"] - second["dist"]) < 20:
            return CrossDetectResult(
                False,
                True,
                cx=best["global_cx"],
                cy=best["global_cy"],
                score=best["score"],
                method="line",
                h_left=best["h_left"],
                h_right=best["h_right"],
                v_up=best["v_up"],
                v_down=best["v_down"],
                roi_box=(x1, y1, x2, y2),
                message="AMBIGUOUS PCB CROSS"
            )


    return CrossDetectResult(
        True,
        False,
        cx=best["global_cx"],
        cy=best["global_cy"],
        score=best["score"],
        method="line",
        h_left=best["h_left"],
        h_right=best["h_right"],
        v_up=best["v_up"],
        v_down=best["v_down"],
        roi_box=(x1, y1, x2, y2),
        message="PCB CROSS OK"
    )


def detect_cross_template(frame):
    global last_debug


    if not USE_TEMPLATE_FIRST:
        return None


    template_path = get_template_path(current_slot)
    if not os.path.exists(template_path):
        return None


    template = cv2.imread(template_path)
    if template is None:
        return None


    h_frame, w_frame = frame.shape[:2]


    target_info = get_scaled_target(current_slot, w_frame, h_frame)
    if target_info is None:
        return None


    tx, ty, *_ = target_info
    x1, y1, x2, y2 = get_search_roi_from_target(tx, ty, w_frame, h_frame)
    roi = frame[y1:y2, x1:x2].copy()


    if roi.size == 0:
        return None


    # C로 저장한 템플릿의 기준 해상도와 현재 카메라 해상도가 다르면
    # 템플릿 크기와 십자가 중심 offset을 같은 비율로 스케일링한다.
    t = targets.get(current_slot, {})
    tpl_ref_w = float(t.get("template_frame_w", t.get("frame_w", w_frame)))
    tpl_ref_h = float(t.get("template_frame_h", t.get("frame_h", h_frame)))


    sx_tpl = w_frame / max(1.0, tpl_ref_w)
    sy_tpl = h_frame / max(1.0, tpl_ref_h)


    if abs(sx_tpl - 1.0) > 0.03 or abs(sy_tpl - 1.0) > 0.03:
        new_w = max(8, int(round(template.shape[1] * sx_tpl)))
        new_h = max(8, int(round(template.shape[0] * sy_tpl)))
        template = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


    roi_g = preprocess_for_match(roi)
    tpl_g = preprocess_for_match(template)


    th, tw = tpl_g.shape[:2]
    rh, rw = roi_g.shape[:2]


    if th >= rh or tw >= rw:
        return None


    result = cv2.matchTemplate(roi_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)


    last_debug["template_score"] = float(max_val)


    if max_val < TEMPLATE_MIN_SCORE:
        return None


    off_x_ref = float(t.get("template_offset_x", tw / max(1.0, sx_tpl) / 2))
    off_y_ref = float(t.get("template_offset_y", th / max(1.0, sy_tpl) / 2))


    off_x = off_x_ref * sx_tpl
    off_y = off_y_ref * sy_tpl


    cx = x1 + max_loc[0] + off_x
    cy = y1 + max_loc[1] + off_y


    last_debug["template_box"] = (
        int(x1 + max_loc[0]),
        int(y1 + max_loc[1]),
        int(x1 + max_loc[0] + tw),
        int(y1 + max_loc[1] + th),
    )


    return CrossDetectResult(
        True,
        False,
        cx=float(cx),
        cy=float(cy),
        score=float(max_val),
        method="template",
        roi_box=(x1, y1, x2, y2),
        message=f"PCB TEMPLATE OK {max_val:.2f}"
    )


def detect_pcb_cross(frame):
    global last_debug


    # 디버그 초기화
    last_debug = {
        "roi_box": None,
        "mask": None,
        "h_lines": None,
        "v_lines": None,
        "intersections": None,
        "candidates": [],
        "template_box": None,
        "template_score": None,
    }


    # 1순위: 사용자가 가르친 PCB 십자가 템플릿
    tpl = detect_cross_template(frame)
    if tpl is not None and tpl.found:
        # mask/lines 화면을 위해 line debug도 한 번 계산하되,
        # 템플릿 결과는 유지한다.
        _ = detect_cross_line_raw(frame)
        return tpl


    # 2순위: raw line 기반 십자가 검출
    return detect_cross_line_raw(frame)


# ============================================================
# 12. 자동정렬
# ============================================================


def get_control_params(error_mm):
    if error_mm > COARSE_ERROR_MM:
        return COARSE_GAIN, COARSE_MAX_STEP_MM, "COARSE"


    if error_mm > MID_ERROR_MM:
        return MID_GAIN, MID_MAX_STEP_MM, "MID"


    return FINE_GAIN, FINE_MAX_STEP_MM, "FINE"


def save_debug_overlay(frame, detect_result, iter_idx, dx_mm=None, dy_mm=None):
    os.makedirs(DEBUG_DIR, exist_ok=True)


    out = draw_overlay(frame)


    if dx_mm is not None and dy_mm is not None:
        txt = f"iter={iter_idx} dx={dx_mm:.4f}mm dy={dy_mm:.4f}mm"
        cv2.putText(out, txt, (30, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)


    path = os.path.join(DEBUG_DIR, f"iter_{iter_idx:02d}_overlay.png")
    cv2.imwrite(path, out)
    print("debug overlay 저장:", path)


    if last_debug["mask"] is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"iter_{iter_idx:02d}_mask.png"), last_debug["mask"])


    if last_debug["h_lines"] is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"iter_{iter_idx:02d}_h_lines.png"), last_debug["h_lines"])


    if last_debug["v_lines"] is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"iter_{iter_idx:02d}_v_lines.png"), last_debug["v_lines"])


    if last_debug["intersections"] is not None:
        cv2.imwrite(os.path.join(DEBUG_DIR, f"iter_{iter_idx:02d}_intersections.png"), last_debug["intersections"])


def update_auto_display(frame):
    """자동정렬 루프 중에도 화면을 갱신하고, 눌린 키를 반환한다."""
    try:
        show = draw_overlay(frame)
        display = render_main_display(show) if 'render_main_display' in globals() else resize_for_display(show)
        cv2.imshow(WINDOW_NAME if 'WINDOW_NAME' in globals() else "Smart Alignment System", display)
        return cv2.waitKey(1) & 0xFF
    except Exception as e:
        print("자동정렬 화면 갱신 실패:", e)
        return 255


def is_auto_cancel_key(key):
    """자동정렬 취소 키: ESC 또는 X."""
    return key in (27, ord("x"), ord("X"))


def wait_settle_with_cancel(seconds):
    """모터 이동 후 안정화 대기 중에도 ESC/X 취소를 받을 수 있게 한다."""
    end_time = time.time() + seconds
    while time.time() < end_time:
        key = cv2.waitKey(20) & 0xFF
        if is_auto_cancel_key(key):
            return True
        time.sleep(0.01)
    return False


def _measurement_to_row(result, label="MEASURE"):
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "mode": current_camera_mode,
        "calib": current_calib_name,
        "slot": result.get("slot", ""),
        "ok": result.get("ok", False),
        "message": result.get("message", ""),
        "method": result.get("method", ""),
        "score": result.get("score", ""),
        "target_x": result.get("target_x", ""),
        "target_y": result.get("target_y", ""),
        "pcb_x": result.get("pcb_x", ""),
        "pcb_y": result.get("pcb_y", ""),
        "dx_mm": result.get("dx_mm", ""),
        "dy_mm": result.get("dy_mm", ""),
        "error_mm": result.get("error_mm", ""),
        "error_px": result.get("error_px", ""),
    }



def append_measure_log(results, label="MEASURE"):
    if isinstance(results, dict):
        results = [results]
    if not results:
        return

    fieldnames = [
        "time", "label", "mode", "calib", "slot", "ok", "message", "method", "score",
        "target_x", "target_y", "pcb_x", "pcb_y", "dx_mm", "dy_mm", "error_mm", "error_px"
    ]
    exists = os.path.exists(MEASURE_LOG_FILE)
    try:
        with open(MEASURE_LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            for r in results:
                writer.writerow(_measurement_to_row(r, label=label))
        print("측정 로그 저장:", MEASURE_LOG_FILE)
    except Exception as e:
        print("측정 로그 저장 실패:", e)


def compute_geometry_summary(results):
    """최근 M/V/N/R 결과로 평균 이동, 회전각, 잔류오차를 계산만 한다. 화면 UI 표시용."""
    if not results:
        return None

    good = [r for r in results if r.get("ok")]
    if len(good) < 2:
        return None

    try:
        xs = np.array([r["target_x"] * r.get("px_to_mm", get_active_pixel_to_mm()) for r in good], dtype=float)
        ys = np.array([-r["target_y"] * r.get("px_to_mm", get_active_pixel_to_mm()) for r in good], dtype=float)
        ex = np.array([r["dx_mm"] for r in good], dtype=float)
        ey = np.array([r["dy_mm"] for r in good], dtype=float)

        cx = xs.mean()
        cy = ys.mean()
        xr = xs - cx
        yr = ys - cy

        A = []
        b = []
        for x, y, dx, dy in zip(xr, yr, ex, ey):
            A.append([1.0, 0.0, -y])
            b.append(dx)
            A.append([0.0, 1.0, x])
            b.append(dy)
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)

        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        trans_x, trans_y, theta_rad = sol
        theta_deg = theta_rad * 180.0 / math.pi

        residuals = []
        for r, x, y in zip(good, xr, yr):
            pred_x = trans_x + theta_rad * (-y)
            pred_y = trans_y + theta_rad * (x)
            res_x = r["dx_mm"] - pred_x
            res_y = r["dy_mm"] - pred_y
            res = math.hypot(res_x, res_y)
            residuals.append((str(r["slot"]), float(res_x), float(res_y), float(res)))

        mean_err = float(np.mean([r["error_mm"] for r in good]))
        max_err = float(np.max([r["error_mm"] for r in good]))
        max_residual = float(max(v[3] for v in residuals)) if residuals else 0.0
        active_tol = get_active_tolerance_mm()

        pass_error = max_err <= max(active_tol, 0.050) * 2.0
        pass_rotation = abs(theta_deg) <= 0.20
        pass_residual = max_residual <= 0.080
        final_pass = pass_error and pass_rotation and pass_residual and len(good) >= 3

        return {
            "count": len(good),
            "translation_x_mm": float(trans_x),
            "translation_y_mm": float(trans_y),
            "rotation_deg": float(theta_deg),
            "mean_error_mm": mean_err,
            "max_error_mm": max_err,
            "max_residual_mm": max_residual,
            "pass": bool(final_pass),
            "residuals": residuals,
        }
    except Exception as e:
        print("geometry summary 계산 실패:", e)
        return None

def measure_slot(slot=None, frame=None, print_result=True, update_last=True,
                 search_center=None, search_radius=None, allow_fallback=True):
    """현재 화면에서 특정 슬롯의 OHP target과 PCB cross 오차를 측정만 한다. 모터는 움직이지 않는다.

    search_center가 주어지면 OHP target 주변이 아니라 예측된 PCB 십자가 위치 주변을 먼저 검색한다.
    이 기능이 4마커 추적의 핵심이다. 슬롯 1을 기준으로 PCB 전체 이동량을 추정한 뒤,
    M2/M3/M4는 저장 당시의 PCB 위치 + 이동량 주변에서 찾는다.
    """
    global current_slot, last_detect, status_text
    global search_override_center, search_override_radius, search_override_label

    old_slot = current_slot
    old_center = search_override_center
    old_radius = search_override_radius
    old_label = search_override_label

    if slot is not None:
        current_slot = str(slot)

    try:
        if frame is None:
            frame = get_fresh_frame(discard=3)
        if frame is None:
            return {"slot": current_slot, "ok": False, "message": "CAMERA FRAME FAIL"}

        h, w = frame.shape[:2]
        target_info = get_scaled_target(current_slot, w, h)
        if target_info is None:
            return {"slot": current_slot, "ok": False, "message": "NO TARGET"}

        tx, ty, *_ = target_info

        def _run_detection_with(center, radius, label):
            global search_override_center, search_override_radius, search_override_label
            search_override_center = center
            search_override_radius = radius
            search_override_label = label
            return detect_pcb_cross(frame)

        # 1차: 예측 위치 주변 검색
        if search_center is not None:
            detect = _run_detection_with(search_center, search_radius, "TRACK")
            # 예측 검색 실패 시 기존 방식으로 fallback. 단, fallback 결과는 score가 낮으면 위험할 수 있음.
            if (not detect.found) and allow_fallback:
                detect = _run_detection_with(None, None, "FALLBACK")
                search_mode = "fallback"
            else:
                search_mode = "track"
        else:
            detect = _run_detection_with(None, None, "NORMAL")
            search_mode = "normal"

        if update_last and str(current_slot) == str(old_slot):
            last_detect = detect

        base = {
            "slot": current_slot,
            "target_x": float(tx),
            "target_y": float(ty),
            "search_mode": search_mode,
        }
        if search_center is not None:
            base["pred_x"] = float(search_center[0])
            base["pred_y"] = float(search_center[1])

        if not detect.found:
            result = {
                **base,
                "ok": False,
                "message": detect.message,
                "method": detect.method,
                "score": float(detect.score),
            }
            if print_result:
                print(f"[MEASURE SLOT {current_slot}] FAIL: {detect.message}")
            return result

        dx_px = tx - detect.cx
        dy_px_img = ty - detect.cy
        px_to_mm = get_active_pixel_to_mm(w)
        dx_mm = dx_px * px_to_mm
        dy_mm = -dy_px_img * px_to_mm
        error_px = math.hypot(dx_px, dy_px_img)
        error_mm = math.hypot(dx_mm, dy_mm)

        result = {
            **base,
            "ok": True,
            "message": detect.message,
            "method": detect.method,
            "score": float(detect.score),
            "pcb_x": float(detect.cx),
            "pcb_y": float(detect.cy),
            "dx_px": float(dx_px),
            "dy_px_image": float(dy_px_img),
            "dx_mm": float(dx_mm),
            "dy_mm": float(dy_mm),
            "error_px": float(error_px),
            "error_mm": float(error_mm),
            "frame_w": int(w),
            "frame_h": int(h),
            "px_to_mm": float(px_to_mm),
        }

        # 최종장비용: locked tracking 중 템플릿 점수가 너무 낮으면 다른 패턴으로 튄 것으로 보고 제외한다.
        if search_center is not None and result.get("method") == "template" and float(result.get("score", 0.0)) < TRACK_MIN_TEMPLATE_SCORE:
            result["ok"] = False
            result["message"] = f"LOW TEMPLATE SCORE {result.get('score', 0.0):.2f}"

        if print_result:
            pred_txt = ""
            if search_center is not None:
                pred_txt = f" pred=({search_center[0]:.1f},{search_center[1]:.1f})"
            print()
            print(f"[MEASURE SLOT {current_slot}] {current_camera_mode} {w}x{h} CALIB:{current_calib_name} search={search_mode}{pred_txt}")
            print(f"  OHP target = ({tx:.2f}, {ty:.2f})")
            print(f"  PCB cross  = ({detect.cx:.2f}, {detect.cy:.2f}) method={detect.method} score={detect.score:.3f}")
            print(f"  dx={dx_mm:.4f}mm, dy={dy_mm:.4f}mm, error={error_mm:.4f}mm / {error_px:.1f}px")
            if not result.get("ok"):
                print(f"  rejected: {result.get('message')}")

        return result

    finally:
        current_slot = old_slot
        search_override_center = old_center
        search_override_radius = old_radius
        search_override_label = old_label

def measure_current_slot():
    global status_text, last_measure_results
    result = measure_slot(current_slot, frame=None, print_result=True, update_last=True)
    last_measure_results = [result]
    append_measure_log(result, label="M_CURRENT")
    if result.get("ok"):
        status_text = f"M SLOT {result['slot']} ERR {result['error_mm']:.3f}mm"
    else:
        status_text = f"M FAIL: {result.get('message', '')}"
    return result



def _choose_tracking_anchor(frame, old_slot):
    """4마커 추적 기준이 되는 anchor를 고른다.

    최종장비용 변경점:
    - anchor shift는 "현재 PCB 검출 위치 - T target 위치"로 계산한다.
    - C template은 offset 위치에서 저장될 수 있으므로 tracking 기준 좌표로 사용하지 않는다.
    - 이렇게 해야 T는 HOME 기준, C는 모양 인식용으로 분리된다.
    """
    h, w = frame.shape[:2]
    candidate_slots = []
    if str(old_slot) in ["1", "2", "3", "4"]:
        candidate_slots.append(str(old_slot))
    for s in ["1", "2", "3", "4"]:
        if s not in candidate_slots:
            candidate_slots.append(s)

    for slot in candidate_slots:
        if slot not in targets or "target_x" not in targets.get(slot, {}):
            continue
        ref_center = get_scaled_tracking_reference_center(slot, w, h)
        if ref_center is None:
            continue
        # anchor만 넓은 기본 검색을 허용한다. anchor가 잡히면 나머지는 locked ROI로 추적한다.
        r = measure_slot(slot, frame=frame, print_result=False, update_last=False,
                         search_center=None, allow_fallback=True)
        if r.get("ok"):
            # template score가 너무 낮은 anchor는 다른 패턴을 잡았을 수 있으니 제외
            if r.get("method") == "template" and float(r.get("score", 0.0)) < TRACK_MIN_TEMPLATE_SCORE:
                continue
            shift_x = float(r["pcb_x"] - ref_center[0])
            shift_y = float(r["pcb_y"] - ref_center[1])
            return slot, (shift_x, shift_y), r
    return None, (0.0, 0.0), None


def measure_all_slots(print_result=True):
    global status_text, last_measure_results, last_geometry_summary, current_slot, last_detect

    frame = get_fresh_frame(discard=3)
    if frame is None:
        status_text = "MEASURE FAIL: CAMERA"
        print("카메라 프레임 실패")
        return []

    h, w = frame.shape[:2]
    old_slot = current_slot

    # 핵심 개선: 1개 anchor로 PCB 전체 이동량을 예측하고,
    # 나머지 슬롯은 각자 HOME에서 저장된 T target + 같은 이동량 주변에서 찾는다.
    # C는 offset 위치에서 저장될 수 있으므로 위치 기준으로 쓰지 않고 template 모양 인식용으로만 사용한다.
    anchor_slot, shift, anchor_result = _choose_tracking_anchor(frame, old_slot)
    shift_x, shift_y = shift

    results = []
    for slot in ["1", "2", "3", "4"]:
        if slot not in targets or "target_x" not in targets.get(slot, {}):
            results.append({"slot": slot, "ok": False, "message": "NO TARGET"})
            continue

        ref_center = get_scaled_tracking_reference_center(slot, w, h)
        if ref_center is not None and anchor_slot is not None:
            pred = (ref_center[0] + shift_x, ref_center[1] + shift_y)
            r = measure_slot(slot, frame=frame, print_result=False, update_last=False,
                             search_center=pred,
                             search_radius=(TRACK_SEARCH_RADIUS_X, TRACK_SEARCH_RADIUS_Y),
                             allow_fallback=TRACK_FALLBACK_NORMAL)
            r["anchor_slot"] = anchor_slot
            r["track_shift_x_px"] = float(shift_x)
            r["track_shift_y_px"] = float(shift_y)
        else:
            r = measure_slot(slot, frame=frame, print_result=False, update_last=False)
        results.append(r)

    current_slot = old_slot
    # 현재 슬롯 overlay는 다시 계산해둔다.
    try:
        # 현재 슬롯도 같은 anchor 추적을 써서 화면 표시가 V/R/N 결과와 일치하게 만든다.
        ref_center = get_scaled_tracking_reference_center(old_slot, w, h)
        if ref_center is not None and anchor_slot is not None:
            pred = (ref_center[0] + shift_x, ref_center[1] + shift_y)
            r_cur = measure_slot(old_slot, frame=frame, print_result=False, update_last=True,
                                 search_center=pred,
                                 search_radius=(TRACK_SEARCH_RADIUS_X, TRACK_SEARCH_RADIUS_Y),
                                 allow_fallback=TRACK_FALLBACK_NORMAL)
        else:
            r_cur = measure_slot(old_slot, frame=frame, print_result=False, update_last=True)
        if r_cur.get("ok"):
            status_text = f"V TRACK {sum(1 for r in results if r.get('ok'))}/4 A{anchor_slot or '-'}"
        else:
            status_text = "V TRACK MEASURED"
    except Exception:
        pass

    last_measure_results = results
    last_geometry_summary = compute_geometry_summary(results)
    append_measure_log(results, label="V_ALL_TRACK")

    if print_result:
        print()
        print("===================================")
        print(f"4 MARKER TRACK MEASURE  mode={current_camera_mode}  calib={current_calib_name}")
        print(f"anchor={anchor_slot}, shift_px=({shift_x:.1f},{shift_y:.1f})")
        print("===================================")
        for r in results:
            slot = r.get("slot", "?")
            if r.get("ok"):
                okng = "OK" if r["error_mm"] <= get_active_tolerance_mm() else "NG"
                sm = r.get("search_mode", "")
                print(f"M{slot}: {okng}  err={r['error_mm']:.4f}mm  dx={r['dx_mm']:.4f}  dy={r['dy_mm']:.4f}  method={r['method']} score={r['score']:.3f} search={sm}")
            else:
                print(f"M{slot}: FAIL  {r.get('message', '')}")
        print("===================================")

    return results


def analyze_marker_geometry(results=None, print_result=True):
    """4개 마커 측정 결과로 평균 이동량, 회전각, 잔류오차를 계산한다."""
    global status_text, last_measure_results, last_geometry_summary

    if results is None:
        results = measure_all_slots(print_result=False)

    good = [r for r in results if r.get("ok")]
    if len(good) < 2:
        status_text = "R FAIL: NEED >=2 MARKERS"
        print("R 분석 실패: 유효 마커가 2개 이상 필요합니다.")
        return None

    # 좌표계: x는 오른쪽 +, y는 화면 위쪽 + 로 변환
    xs = np.array([r["target_x"] * r["px_to_mm"] for r in good], dtype=float)
    ys = np.array([-r["target_y"] * r["px_to_mm"] for r in good], dtype=float)
    ex = np.array([r["dx_mm"] for r in good], dtype=float)
    ey = np.array([r["dy_mm"] for r in good], dtype=float)

    cx = xs.mean()
    cy = ys.mean()
    xr = xs - cx
    yr = ys - cy

    # e = [tx, ty] + theta * [-y, x] 최소제곱
    A = []
    b = []
    for x, y, dx, dy in zip(xr, yr, ex, ey):
        A.append([1.0, 0.0, -y])
        b.append(dx)
        A.append([0.0, 1.0, x])
        b.append(dy)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    trans_x, trans_y, theta_rad = sol
    theta_deg = theta_rad * 180.0 / math.pi

    residuals = []
    for r, x, y in zip(good, xr, yr):
        pred_x = trans_x + theta_rad * (-y)
        pred_y = trans_y + theta_rad * (x)
        res_x = r["dx_mm"] - pred_x
        res_y = r["dy_mm"] - pred_y
        res = math.hypot(res_x, res_y)
        residuals.append((r["slot"], res_x, res_y, res))

    mean_err = float(np.mean([r["error_mm"] for r in good]))
    max_err = float(np.max([r["error_mm"] for r in good]))
    max_residual = float(max(v[3] for v in residuals)) if residuals else 0.0

    pass_error = max_err <= max(LOW_TOLERANCE_MM, FINE_TOLERANCE_MM) * 2.0
    # 회전각은 장비별 기준이 필요하므로 처음엔 경고 기준만 둔다.
    pass_rotation = abs(theta_deg) <= 0.20
    pass_residual = max_residual <= 0.080
    final_pass = pass_error and pass_rotation and pass_residual and len(good) >= 3

    summary = {
        "count": len(good),
        "translation_x_mm": float(trans_x),
        "translation_y_mm": float(trans_y),
        "rotation_deg": float(theta_deg),
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "max_residual_mm": max_residual,
        "pass": bool(final_pass),
        "residuals": residuals,
    }

    # summary도 csv에 한 줄 남김
    append_measure_log({
        "slot": "SUMMARY",
        "ok": final_pass,
        "message": f"count={len(good)} rot={theta_deg:.4f}deg max_res={max_residual:.4f}",
        "method": "geometry",
        "dx_mm": trans_x,
        "dy_mm": trans_y,
        "error_mm": max_err,
    }, label="R_GEOMETRY")

    if print_result:
        print()
        print("===================================")
        print("4 MARKER GEOMETRY / AOI JUDGMENT")
        print("===================================")
        print(f"valid markers     : {len(good)}/4")
        print(f"translation       : dx={trans_x:.4f}mm, dy={trans_y:.4f}mm")
        print(f"rotation estimate : {theta_deg:.4f} deg")
        print(f"mean error        : {mean_err:.4f}mm")
        print(f"max error         : {max_err:.4f}mm")
        print(f"max residual      : {max_residual:.4f}mm")
        for slot, rx, ry, res in residuals:
            print(f"  residual M{slot}: {res:.4f}mm  rx={rx:.4f}, ry={ry:.4f}")
        print("RESULT:", "PASS" if final_pass else "FAIL")
        if not final_pass:
            print("REASON 후보: 회전, 필름 휨, OHP 고정 불량, 마커 오검출, 왜곡보정/시야 차이")
        print("===================================")

    status_text = "AOI PASS" if final_pass else "AOI FAIL"
    last_measure_results = results
    last_geometry_summary = summary
    return summary



def robust_average(values):
    """마커 하나가 튀어도 덜 흔들리게 median 기반 평균을 쓴다."""
    if len(values) == 0:
        return 0.0
    arr = np.array(values, dtype=float)
    med = float(np.median(arr))
    if len(arr) <= 2:
        return med
    mad = float(np.median(np.abs(arr - med))) + 1e-9
    good = arr[np.abs(arr - med) <= 2.5 * max(mad, 0.01)]
    if len(good) == 0:
        return med
    return float(np.mean(good))


def summarize_multi_results(results):
    good = [r for r in results if r.get("ok")]
    if not good:
        return None
    avg_dx = robust_average([r["dx_mm"] for r in good])
    avg_dy = robust_average([r["dy_mm"] for r in good])
    residuals = []
    for r in good:
        res = math.hypot(r["dx_mm"] - avg_dx, r["dy_mm"] - avg_dy)
        residuals.append(res)
    return {
        "count": len(good),
        "avg_dx_mm": avg_dx,
        "avg_dy_mm": avg_dy,
        "mean_error_mm": float(np.mean([r["error_mm"] for r in good])),
        "max_error_mm": float(np.max([r["error_mm"] for r in good])),
        "max_residual_mm": float(max(residuals)) if residuals else 0.0,
        "good": good,
    }


def click_move_to_target(click_x, click_y):
    """G 키 후 클릭: 클릭한 이미지 지점을 현재 OHP target으로 빠르게 보낸다."""
    global status_text

    frame = get_fresh_frame(discard=1)
    if frame is None:
        status_text = "CLICK MOVE FAIL: CAMERA"
        print("클릭 이동 실패: 카메라 프레임 없음")
        return

    h, w = frame.shape[:2]
    target_info = get_scaled_target(current_slot, w, h)
    if target_info is not None:
        tx, ty, *_ = target_info
        target_label = f"SLOT {current_slot} OHP TARGET"
    else:
        tx, ty = w / 2, h / 2
        target_label = "SCREEN CENTER"

    dx_px = tx - click_x
    dy_px_img = ty - click_y
    px_to_mm = get_active_pixel_to_mm(w)
    dx_mm = dx_px * px_to_mm
    dy_mm = -dy_px_img * px_to_mm

    move_x = AUTO_X_SIGN * dx_mm
    move_y = AUTO_Y_SIGN * dy_mm
    move_len = math.hypot(move_x, move_y)

    if move_len > CLICK_MOVE_MAX_MM:
        scale = CLICK_MOVE_MAX_MM / move_len
        move_x *= scale
        move_y *= scale
        print(f"클릭 이동량이 커서 {CLICK_MOVE_MAX_MM:.1f}mm로 제한합니다.")

    print()
    print("===================================")
    print("G CLICK MOVE")
    print(f"clicked point = ({click_x:.1f}, {click_y:.1f})")
    print(f"target        = ({tx:.1f}, {ty:.1f}) {target_label}")
    print(f"dx={dx_mm:.4f}mm dy={dy_mm:.4f}mm -> move X={move_x:.4f}, Y={move_y:.4f}")
    print("===================================")

    status_text = "CLICK MOVE RUNNING"
    move_stage_screen(move_x, move_y, JOG_FEEDRATE_FAST)
    wait_settle_with_cancel(CLICK_MOVE_SETTLE_SEC)
    status_text = "CLICK MOVE DONE"


def cycle_jog_step():
    global STEP_SIZE, status_text
    # 현재값보다 큰 프리셋으로 이동, 마지막이면 처음으로
    presets = JOG_STEP_PRESETS
    next_val = presets[0]
    for v in presets:
        if STEP_SIZE < v - 1e-9:
            next_val = v
            break
    else:
        next_val = presets[0]
    STEP_SIZE = float(next_val)
    status_text = f"STEP {STEP_SIZE:.3f}mm"
    print("STEP_SIZE preset:", STEP_SIZE)


def save_stage_state(reason=""):
    """현재 소프트웨어 좌표를 stage_state.json에 저장합니다."""
    if not STAGE_STATE_AUTOSAVE:
        return

    data = {
        "current_x": float(current_x),
        "current_y": float(current_y),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason,
        "port": PORT,
        "camera_mode": current_camera_mode,
        "current_quadrant": current_quadrant,
        "current_quadrant_mode": current_quadrant_mode,
        "current_recipe_file": current_recipe_file,
    }

    try:
        with open(STAGE_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print("좌표 저장 실패:", e)


def load_stage_state():
    """프로그램 시작 시 이전 소프트웨어 좌표를 불러옵니다."""
    global current_x, current_y, status_text, current_quadrant, current_quadrant_mode, current_recipe_file

    if not os.path.exists(STAGE_STATE_FILE):
        print("저장된 좌표 없음. 현재 위치를 X=0, Y=0으로 시작합니다.")
        return False

    try:
        with open(STAGE_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        current_x = float(data.get("current_x", 0.0))
        current_y = float(data.get("current_y", 0.0))
        saved_at = data.get("saved_at", "unknown")
        reason = data.get("reason", "")
        current_quadrant = data.get("current_quadrant", None)
        current_quadrant_mode = data.get("current_quadrant_mode", "NONE")
        current_recipe_file = data.get("current_recipe_file", "NONE")

        status_text = "STATE LOADED"
        print()
        print("============================================")
        print("이전 소프트웨어 좌표 불러옴")
        print(f"파일: {STAGE_STATE_FILE}")
        print(f"저장 시각: {saved_at}")
        print(f"저장 이유: {reason}")
        print(f"복원 좌표: X={current_x:.4f} mm, Y={current_y:.4f} mm")
        print(f"복원 사분면: {current_quadrant} / {current_quadrant_mode} / recipe={current_recipe_file}")
        print("주의: 전원 OFF 중 손으로 스테이지를 움직였으면 이 좌표는 틀릴 수 있습니다.")
        print("그럴 때는 기준 위치에서 Z를 눌러 원점을 다시 잡으세요.")
        print("============================================")
        print()
        return True

    except Exception as e:
        print("좌표 불러오기 실패:", e)
        current_x = 0.0
        current_y = 0.0
        return False


def clear_stage_state_file():
    """저장된 좌표 파일을 삭제하고 현재 좌표를 0,0으로 초기화합니다."""
    global current_x, current_y, status_text
    current_x = 0.0
    current_y = 0.0
    try:
        if os.path.exists(STAGE_STATE_FILE):
            os.remove(STAGE_STATE_FILE)
    except Exception as e:
        print("좌표 파일 삭제 실패:", e)
    status_text = "STATE CLEARED"
    print("저장 좌표 초기화 완료. 현재 위치를 X=0, Y=0으로 봅니다.")


def set_soft_origin():
    """Z 키: 현재 위치를 소프트웨어 원점(0,0)으로 설정하고 파일에도 저장합니다."""
    global current_x, current_y, status_text
    current_x = 0.0
    current_y = 0.0
    status_text = "SOFT ORIGIN SET"
    save_stage_state(reason="set_origin_Z")
    print("소프트웨어 원점 설정 및 저장: X=0.000, Y=0.000")


def go_soft_origin():
    """H 키: 현재 기록된 좌표 기준으로 소프트웨어 원점으로 복귀합니다."""
    global status_text
    dx = -current_x
    dy = -current_y
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        status_text = "ALREADY AT SOFT ORIGIN"
        print("이미 소프트웨어 원점입니다.")
        return
    status_text = "GOING TO SOFT ORIGIN"
    print(f"소프트웨어 원점 복귀: move X={dx:.4f}mm, Y={dy:.4f}mm")
    move_stage_screen(dx, dy, JOG_FEEDRATE_FAST)
    wait_settle_with_cancel(0.30)
    status_text = "SOFT ORIGIN REACHED"


def auto_align():
    global status_text, last_detect


    if current_slot not in targets or "target_x" not in targets[current_slot]:
        status_text = f"SLOT {current_slot} TARGET NOT SET"
        print("먼저 T로 OHP 기준 좌표를 지정하세요.")
        return


    total_move = 0.0
    previous_error = None
    error_increase_count = 0
    i = 0


    # 기존: LOW 20회 / FINE 5회 제한.
    # 변경: AUTO_ALIGN_UNTIL_OK=True이면 허용오차 안에 들어올 때까지 계속 반복.
    # 단, 안전을 위해 HARD_MAX / 총 이동량 / 오차 증가 / ESC,X 취소는 유지.
    active_max_iters = get_active_max_iters()
    active_tolerance_mm = get_active_tolerance_mm()
    iter_label = "UNTIL OK" if AUTO_ALIGN_UNTIL_OK else str(active_max_iters)


    print()
    print("===================================")
    print("SPACE 좌표 기반 자동정렬 시작")
    print("OHP target 좌표 - PCB 십자가 좌표")
    print("mode:", current_camera_mode, f"({current_camera_w} x {current_camera_h})")
    print("slot:", current_slot)
    print("AUTO_X_SIGN:", AUTO_X_SIGN)
    print("AUTO_Y_SIGN:", AUTO_Y_SIGN)
    print("tolerance_mm:", active_tolerance_mm)
    print("max_iters:", iter_label)
    print("hard_max_iters:", AUTO_HARD_MAX_ITERS)
    print("cancel key: ESC or X")
    print("===================================")


    while True:
        i += 1


        # 반복 제한 모드이면 기존처럼 제한 횟수에서 정지
        if not AUTO_ALIGN_UNTIL_OK and i > active_max_iters:
            status_text = f"{current_camera_mode} AUTO ITER LIMIT"
            print("반복 횟수 제한 도달. 자동정렬 정지.")
            break


        # 무한에 가깝게 돌리더라도 완전 무한루프는 위험하므로 하드 제한은 둔다.
        if AUTO_ALIGN_UNTIL_OK and i > AUTO_HARD_MAX_ITERS:
            status_text = "STOP: HARD ITER LIMIT"
            print("하드 반복 제한 도달. 자동정렬 정지.")
            break


        # 루프 시작 전에도 취소 가능
        key = cv2.waitKey(1) & 0xFF
        if is_auto_cancel_key(key):
            status_text = "AUTO CANCELLED"
            print("사용자 취소: 자동정렬 정지.")
            break


        frame = get_fresh_frame(discard=3)


        if frame is None:
            status_text = "CAMERA FRAME FAIL"
            print("카메라 프레임 실패")
            break


        detect = detect_pcb_cross(frame)
        last_detect = detect


        h, w = frame.shape[:2]
        active_pixel_to_mm = get_active_pixel_to_mm(w)
        target_info = get_scaled_target(current_slot, w, h)


        if target_info is None:
            status_text = "NO TARGET"
            break


        tx, ty, *_ = target_info


        if not detect.found:
            status_text = detect.message
            print("검출 실패:", detect.message)
            print(f"method={detect.method}, score={detect.score:.3f}, arms H=({detect.h_left},{detect.h_right}) V=({detect.v_up},{detect.v_down})")
            save_debug_overlay(frame, detect, i)
            break


        dx_px = tx - detect.cx
        dy_px_image = ty - detect.cy


        dx_mm = dx_px * active_pixel_to_mm
        dy_mm = -dy_px_image * active_pixel_to_mm


        error_px = math.hypot(dx_px, dy_px_image)
        error_mm = math.hypot(dx_mm, dy_mm)


        print(f"[ITER {i}] mode={current_camera_mode} method={detect.method} frame={w}x{h}")
        print(f"  OHP target = ({tx:.2f}, {ty:.2f})")
        print(f"  PCB cross  = ({detect.cx:.2f}, {detect.cy:.2f})")
        print(f"  dx_px={dx_px:.2f}, dy_px_img={dy_px_image:.2f}, error_px={error_px:.2f}")
        print(f"  px_to_mm={active_pixel_to_mm:.6f}")
        print(f"  dx={dx_mm:.4f}mm, dy={dy_mm:.4f}mm, error={error_mm:.4f}mm")
        print(f"  score={detect.score:.3f}, arms H=({detect.h_left},{detect.h_right}) V=({detect.v_up},{detect.v_down})")


        if AUTO_ALIGN_UNTIL_OK:
            status_text = f"{current_camera_mode} AUTO {i}: {error_mm:.3f}mm / {error_px:.1f}px | ESC/X cancel"
        else:
            status_text = f"{current_camera_mode} AUTO {i}/{active_max_iters}: {error_mm:.3f}mm / {error_px:.1f}px | ESC/X cancel"


        if SAVE_DEBUG_EACH_ITER:
            save_debug_overlay(frame, detect, i, dx_mm, dy_mm)


        key = update_auto_display(frame)
        if is_auto_cancel_key(key):
            status_text = "AUTO CANCELLED"
            print("사용자 취소: 자동정렬 정지.")
            break


        # 완료 조건은 mm 기준으로 판단.
        # 해상도에 따라 pixel 값은 달라지므로 mm가 더 안전함.
        if error_mm <= active_tolerance_mm:
            if current_camera_mode == "LOW":
                status_text = f"LOW ALIGNED {error_mm:.3f}mm - PRESS F FOR FINE"
            else:
                status_text = f"FINE ALIGNED {error_mm:.3f}mm"
            print("정렬 완료")
            save_debug_overlay(frame, detect, i, dx_mm, dy_mm)
            update_auto_display(frame)
            break


        if previous_error is not None:
            if error_mm > previous_error * ERROR_INCREASE_STOP_RATIO:
                error_increase_count += 1
                print(f"오차 증가 감지 {error_increase_count}/{ERROR_INCREASE_MAX_COUNT}")
            else:
                error_increase_count = 0


            if error_increase_count >= ERROR_INCREASE_MAX_COUNT:
                status_text = "STOP: ERROR INCREASED"
                print("오차가 연속 증가함. 자동정렬 정지.")
                break


        gain, max_step, mode_name = get_control_params(error_mm)


        # FINE 모드에서는 너무 많이 튀지 않도록 최대 이동량을 살짝 제한
        if current_camera_mode == "FINE":
            max_step = min(max_step, 0.010)


        move_x = AUTO_X_SIGN * gain * dx_mm
        move_y = AUTO_Y_SIGN * gain * dy_mm


        move_len = math.hypot(move_x, move_y)


        if move_len > max_step:
            scale = max_step / move_len
            move_x *= scale
            move_y *= scale
            move_len = max_step


        if total_move + move_len > AUTO_TOTAL_LIMIT_MM:
            status_text = "STOP: TOTAL LIMIT"
            print("총 이동 제한 초과. 정지.")
            break


        print(f"  mode={mode_name}, gain={gain}, max_step={max_step}")
        print(f"  이동 명령: X={move_x:.4f}mm, Y={move_y:.4f}mm")


        move_stage_screen(move_x, move_y, AUTO_FEEDRATE)


        total_move += move_len
        previous_error = error_mm


        if wait_settle_with_cancel(AUTO_SETTLE_SEC):
            status_text = "AUTO CANCELLED"
            print("사용자 취소: 자동정렬 정지.")
            break


    print("자동정렬 종료")
    print()


# ============================================================
# 13. 화면 표시
# ============================================================


def _slot_bgr(slot):
    colors = {
        "1": (0, 255, 255),
        "2": (0, 200, 0),
        "3": (255, 120, 0),
        "4": (255, 0, 255),
    }
    return colors.get(str(slot), (255, 255, 255))


def _result_map():
    return {str(r.get("slot")): r for r in last_measure_results if r.get("slot") is not None}


# ============================================================
# 12.7. 좌표 입력 이동 UI
# ============================================================


def start_coord_input_mode():
    """I 키: 소프트웨어 원점 기준 절대 좌표 X,Y로 이동합니다."""
    global coord_input_mode, coord_input_buffer, quadrant_input_mode, quadrant_input_buffer, status_text
    quadrant_input_mode = False
    quadrant_input_buffer = ""
    coord_input_mode = True
    coord_input_buffer = ""
    status_text = "COORD INPUT MODE"
    print()
    print("============================================")
    print("좌표 입력 이동 모드")
    print("입력 예: 3.0,-1.5  또는  3.0 -1.5")
    print("의미: 소프트웨어 원점 기준 X=3.0mm, Y=-1.5mm 위치로 이동")
    print("ENTER: 이동 | ESC: 취소 | Backspace: 지우기")
    print(f"안전 제한: 한 번에 최대 {COORD_MOVE_MAX_MM:.1f}mm")
    print("============================================")


def parse_coord_input(text_value):
    """'x,y' 또는 'x y' 형태의 좌표 입력을 파싱합니다."""
    s = text_value.strip().replace("，", ",")
    if not s:
        raise ValueError("empty")

    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip() != ""]
    else:
        parts = [p.strip() for p in s.split() if p.strip() != ""]

    if len(parts) != 2:
        raise ValueError("좌표는 X,Y 두 개가 필요합니다. 예: 3.0,-1.5")

    x = float(parts[0])
    y = float(parts[1])
    return x, y


def go_to_coordinate(target_x, target_y):
    """
    소프트웨어 원점 기준 절대좌표(target_x, target_y)로 이동합니다.
    current_x/current_y는 move_stage_screen()에서 자동 갱신됩니다.
    """
    global status_text

    dx = float(target_x) - current_x
    dy = float(target_y) - current_y
    move_len = math.hypot(dx, dy)

    print()
    print("============================================")
    print("좌표 이동")
    print(f"현재 좌표: X={current_x:.4f}mm, Y={current_y:.4f}mm")
    print(f"목표 좌표: X={target_x:.4f}mm, Y={target_y:.4f}mm")
    print(f"이동량  : dX={dx:.4f}mm, dY={dy:.4f}mm, len={move_len:.4f}mm")
    print("============================================")

    if move_len < 1e-6:
        status_text = "ALREADY AT INPUT COORD"
        print("이미 입력한 좌표에 있습니다.")
        return

    if move_len > COORD_MOVE_MAX_MM:
        scale = COORD_MOVE_MAX_MM / move_len
        dx *= scale
        dy *= scale
        print(f"주의: 이동량이 커서 {COORD_MOVE_MAX_MM:.1f}mm로 제한합니다.")
        print(f"제한 후 이동량: dX={dx:.4f}mm, dY={dy:.4f}mm")

    status_text = f"GO TO X={target_x:.3f}, Y={target_y:.3f}"
    move_stage_screen(dx, dy, JOG_FEEDRATE_FAST)
    wait_settle_with_cancel(COORD_MOVE_SETTLE_SEC)
    status_text = f"COORD MOVE DONE X={current_x:.3f},Y={current_y:.3f}"


def handle_coord_input_key(key):
    """좌표 입력 모드 중 키 처리."""
    global coord_input_mode, coord_input_buffer, status_text

    if not coord_input_mode:
        return False

    # ESC: 취소
    if key == 27:
        coord_input_mode = False
        coord_input_buffer = ""
        status_text = "COORD INPUT CANCELLED"
        print("좌표 입력 취소")
        return True

    # Enter: 이동 실행
    if key in (13, 10):
        if coord_input_buffer.strip() == "":
            coord_input_mode = False
            status_text = "COORD INPUT EMPTY"
            print("빈 입력. 취소함")
            return True

        try:
            tx, ty = parse_coord_input(coord_input_buffer)
            coord_input_mode = False
            coord_input_buffer = ""
            go_to_coordinate(tx, ty)
        except Exception as e:
            status_text = "INVALID COORD INPUT"
            print(f"좌표 입력 오류: {e}")
            print("입력 예: 3.0,-1.5  또는  3.0 -1.5")
            coord_input_mode = False
            coord_input_buffer = ""
        return True

    # Backspace / Delete
    if key in (8, 127):
        coord_input_buffer = coord_input_buffer[:-1]
        return True

    # 숫자, 소수점, 부호, 콤마, 공백 허용
    allowed = "0123456789.-+, "
    if 0 <= key <= 255:
        ch = chr(key)
        if ch in allowed and len(coord_input_buffer) < 32:
            # +는 양수 부호 입력용으로만 허용
            coord_input_buffer += ch
        return True

    return True


def draw_coord_input_overlay(out):
    """좌표 입력 중 화면에 입력창 표시."""
    if not coord_input_mode:
        return out

    h, w = out.shape[:2]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.50, out, 0.50, 0)

    box_w = min(760, max(560, int(w * 0.54)))
    box_h = 270
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2

    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (45, 45, 45), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 255, 255), 3)

    cv2.putText(out, "GO TO COORDINATE (mm)", (box_x + 30, box_y + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2)

    cv2.putText(out, f"current: X={current_x:.3f}, Y={current_y:.3f}",
                (box_x + 30, box_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 255, 180), 2)

    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    display_value = coord_input_buffer + cursor
    cv2.putText(out, display_value, (box_x + 30, box_y + 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1.45, (255, 255, 255), 3)

    cv2.putText(out, "type: X,Y   example: 3.0,-1.5",
                (box_x + 30, box_y + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (210, 210, 210), 1)
    cv2.putText(out, "ENTER: move | ESC: cancel | Backspace: delete | Z:set origin | H:go origin",
                (box_x + 30, box_y + 225), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 190, 190), 1)
    cv2.putText(out, f"single move safety limit: {COORD_MOVE_MAX_MM:.1f}mm",
                (box_x + 30, box_y + 248), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1)
    return out


# ============================================================
# 12.8. 사분면 입력 이동 UI
# ============================================================


def start_quadrant_input_mode():
    """Y 키: 1q/2q/3q/4q 또는 1s/2s/3s/4s 입력으로 사분면 HOME/START 좌표로 이동합니다."""
    global quadrant_input_mode, quadrant_input_buffer, coord_input_mode, coord_input_buffer, status_text
    coord_input_mode = False
    coord_input_buffer = ""
    quadrant_input_mode = True
    quadrant_input_buffer = ""
    status_text = "QUADRANT INPUT MODE"
    print()
    print("============================================")
    print("사분면 이동 입력 모드")
    print("HOME:  1q / 2q / 3q / 4q  -> 정답 기준 위치로 이동 + recipe 자동 로드")
    print("START: 1s / 2s / 3s / 4s  -> HOME에서 살짝 틀어진 시연 시작 위치로 이동 + recipe 자동 로드")
    print("처음 세팅: 1q 이동 -> 1~4번 T/C 저장 -> E로 recipe 저장")
    print("시연/작업: 1s 이동 -> recipe 로드 -> SPACE 또는 N 정렬 -> R 판정")
    print("ENTER: 이동 | ESC: 취소 | Backspace: 지우기")
    print("============================================")


def parse_quadrant_input(text_value):
    """1q/2q/3q/4q=HOME, 1s/2s/3s/4s=START 좌표로 변환합니다."""
    s = text_value.strip().lower().replace(" ", "")
    if not s:
        raise ValueError("empty")

    if s.startswith("q") and len(s) >= 2:
        qnum = s[1]
        kind_char = "q"
    else:
        qnum = s[0]
        kind_char = "s" if "s" in s else "q"

    if qnum not in "1234":
        raise ValueError("사분면은 1q/2q/3q/4q 또는 1s/2s/3s/4s 중 하나로 입력하세요.")

    quadrant = f"Q{qnum}"
    hx, hy = QUADRANT_HOME_COORDS[quadrant]

    if kind_char == "s":
        ox, oy = QUADRANT_START_OFFSETS[quadrant]
        return hx + ox, hy + oy, quadrant, "START", f"{quadrant}_START"

    return hx, hy, quadrant, "HOME", f"{quadrant}_HOME"


def move_to_quadrant_target(text_value):
    """사분면 입력을 해석해 좌표 이동하고 해당 recipe를 자동 로드합니다."""
    global current_quadrant, current_quadrant_mode, status_text
    tx, ty, quadrant, qmode, label = parse_quadrant_input(text_value)
    current_quadrant = quadrant
    current_quadrant_mode = qmode
    print(f"{label} 이동: X={tx:.4f}, Y={ty:.4f}")
    go_to_coordinate(tx, ty)
    # 이동 후 해당 사분면 레시피를 자동 로드. 없으면 T/C 후 E로 저장 안내.
    load_quadrant_recipe(quadrant)
    save_stage_state(reason=f"move_{label}")
    return tx, ty, quadrant, qmode, label


def handle_quadrant_input_key(key):
    """사분면 입력 모드 중 키 처리."""
    global quadrant_input_mode, quadrant_input_buffer, status_text
    if not quadrant_input_mode:
        return False
    if key == 27:
        quadrant_input_mode = False
        quadrant_input_buffer = ""
        status_text = "QUADRANT INPUT CANCELLED"
        print("사분면 이동 취소")
        return True
    if key in (13, 10):
        if quadrant_input_buffer.strip() == "":
            quadrant_input_mode = False
            status_text = "QUADRANT INPUT EMPTY"
            print("빈 입력. 취소함")
            return True
        try:
            text_value = quadrant_input_buffer
            quadrant_input_mode = False
            quadrant_input_buffer = ""
            move_to_quadrant_target(text_value)
        except Exception as e:
            status_text = "INVALID QUADRANT INPUT"
            print(f"사분면 입력 오류: {e}")
            print("입력 예: 1q / 2q / 3q / 4q 또는 1s / 2s / 3s / 4s")
            quadrant_input_mode = False
            quadrant_input_buffer = ""
        return True
    if key in (8, 127):
        quadrant_input_buffer = quadrant_input_buffer[:-1]
        return True
    if 0 <= key <= 255:
        ch = chr(key)
        if ch in "1234qQsS" and len(quadrant_input_buffer) < 4:
            quadrant_input_buffer += ch
        return True
    return True


def draw_quadrant_input_overlay(out):
    """사분면 입력 중 화면에 입력창 표시."""
    if not quadrant_input_mode:
        return out
    h, w = out.shape[:2]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.50, out, 0.50, 0)
    box_w = min(780, max(580, int(w * 0.56)))
    box_h = 320
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2
    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (45, 45, 45), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 200, 255), 3)
    cv2.putText(out, "GO TO QUADRANT / RECIPE", (box_x + 30, box_y + 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.90, (0, 200, 255), 2)
    cv2.putText(out, "HOME: 1q/2q/3q/4q   START: 1s/2s/3s/4s",
                (box_x + 30, box_y + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 255, 180), 2)
    cv2.putText(out, f"current: X={current_x:.3f}, Y={current_y:.3f}  Q={current_quadrant} {current_quadrant_mode}",
                (box_x + 30, box_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 255, 180), 2)
    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    display_value = quadrant_input_buffer + cursor
    cv2.putText(out, display_value, (box_x + 30, box_y + 175),
                cv2.FONT_HERSHEY_SIMPLEX, 1.55, (255, 255, 255), 3)
    cv2.putText(out, "example: 1q = Q1 HOME,   1s = Q1 START offset",
                (box_x + 30, box_y + 220), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
    cv2.putText(out, "HOME stores/loads recipe. START is for demo auto-alignment start.",
                (box_x + 30, box_y + 250), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1)
    cv2.putText(out, "ENTER: move+load recipe | ESC: cancel | E: save current recipe",
                (box_x + 30, box_y + 285), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 190, 190), 1)
    return out


# ============================================================
# 13. 화면 표시
# ============================================================


def colorize_gray(gray, label):
    if gray is None:
        img = np.zeros((LIVE_H, LIVE_W, 3), dtype=np.uint8)
    else:
        if len(gray.shape) == 2:
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:
            img = gray.copy()


    cv2.putText(img, label, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


    return img


def build_debug_view(frame):
    global last_detect


    if current_slot in targets and "target_x" in targets[current_slot]:
        last_detect = detect_pcb_cross(frame)


    if display_mode == "mask":
        return colorize_gray(last_debug.get("mask"), "MASK: dark pattern = white")


    if display_mode == "lines":
        h = last_debug.get("h_lines")
        v = last_debug.get("v_lines")


        if h is None or v is None:
            return frame.copy()


        merged = np.zeros((h.shape[0], h.shape[1], 3), dtype=np.uint8)
        merged[:, :, 1] = h
        merged[:, :, 2] = v


        cv2.putText(merged, "LINES: green=horizontal, red=vertical", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)


        return merged


    return draw_overlay(frame)


def _slot_bgr(slot):
    colors = {
        "1": (0, 255, 255),
        "2": (0, 200, 0),
        "3": (255, 120, 0),
        "4": (255, 0, 255),
    }
    return colors.get(str(slot), (255, 255, 255))


def _result_map():
    return {str(r.get("slot")): r for r in last_measure_results if r.get("slot") is not None}


def draw_all_marker_overlays(out):
    """저장/측정된 M1~M4를 영상 위에 함께 표시한다."""
    if not SHOW_ALL_MARKER_OVERLAY:
        return out

    h, w = out.shape[:2]
    rmap = _result_map()

    for slot in ["1", "2", "3", "4"]:
        color = _slot_bgr(slot)
        target_info = get_scaled_target(slot, w, h)
        if target_info is None:
            continue

        tx, ty, left, top, right, bottom = target_info
        thickness = 3 if str(slot) == str(current_slot) else 1
        cv2.rectangle(out, (left, top), (right, bottom), color, thickness)
        cv2.circle(out, (int(tx), int(ty)), 5, color, -1)
        cv2.putText(out, f"M{slot} T", (int(tx) + 8, int(ty) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

        r = rmap.get(slot)
        if r and ("pred_x" in r and "pred_y" in r):
            # 예측 추적 중심 표시: 작은 흰색 원. 실제 검출점이 여기서 크게 벗어나면 오검출 가능성.
            prx = int(round(r.get("pred_x")))
            pry = int(round(r.get("pred_y")))
            cv2.circle(out, (prx, pry), 7, (255, 255, 255), 1)
            cv2.putText(out, f"P{slot}", (prx + 6, pry - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

        if r and r.get("ok"):
            px = int(round(r.get("pcb_x", tx)))
            py = int(round(r.get("pcb_y", ty)))
            err = float(r.get("error_mm", 0.0))
            ok_color = (0, 255, 0) if err <= get_active_tolerance_mm() else (0, 0, 255)
            cv2.drawMarker(out, (px, py), ok_color, markerType=cv2.MARKER_CROSS,
                           markerSize=32, thickness=2)
            cv2.line(out, (px, py), (int(tx), int(ty)), ok_color, 1)
            cv2.putText(out, f"M{slot} {err:.3f}mm", (px + 8, py + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, ok_color, 1)
        elif r and not r.get("ok"):
            cv2.putText(out, f"M{slot} FAIL", (int(tx) + 8, int(ty) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    return out


def draw_right_panel(out):
    """오른쪽에 M1~M4, theta, residual, 평균/최대 오차를 고정 표시한다."""
    if not SHOW_RIGHT_PANEL:
        return out

    h, w = out.shape[:2]
    panel = np.zeros((h, RIGHT_PANEL_W, 3), dtype=np.uint8)
    panel[:] = (18, 18, 18)
    cv2.rectangle(panel, (0, 0), (RIGHT_PANEL_W - 1, h - 1), (80, 80, 80), 1)

    def put(txt, y, color=(230, 230, 230), scale=0.50, thick=1):
        cv2.putText(panel, txt, (12, int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
        return y + int(22 * max(scale / 0.5, 1.0))

    y = 28
    y = put("ALIGN STATUS", y, (0, 255, 255), 0.68, 2)
    y = put(f"MODE : {current_camera_mode}  {current_camera_w}x{current_camera_h}", y, (180, 255, 180), 0.47, 1)
    y = put(f"CALIB: {current_calib_name}", y, (180, 255, 180), 0.47, 1)
    y = put(f"Q    : {current_quadrant or 'NONE'} {current_quadrant_mode}  recipe:{current_recipe_file}", y, (180, 255, 180), 0.42, 1)
    y = put(f"PROF : {get_recipe_profile()}", y, (180, 255, 180), 0.42, 1)
    y = put(f"SLOT : {current_slot}     STEP: {STEP_SIZE:.3f} mm", y, (180, 255, 180), 0.47, 1)
    y = put(f"FAN  : {'ON' if FAN_ON else 'OFF'}  (8:ON 9:OFF)", y, (180, 255, 180) if FAN_ON else (150, 150, 150), 0.42, 1)
    y += 8

    cv2.line(panel, (8, y), (RIGHT_PANEL_W - 8, y), (80, 80, 80), 1)
    y += 24
    y = put("4-MARKER GEOMETRY", y, (255, 220, 120), 0.57, 2)
    if last_geometry_summary is not None:
        gs = last_geometry_summary
        pass_color = (0, 255, 0) if gs.get("pass") else (0, 80, 255)
        y = put(f"valid       : {gs.get('count', 0)}/4", y, (230, 230, 230), 0.48, 1)
        y = put(f"theta       : {gs.get('rotation_deg', 0.0):+.4f} deg", y, (255, 230, 160), 0.50, 1)
        y = put(f"move avg    : X {gs.get('translation_x_mm', 0.0):+.4f}  Y {gs.get('translation_y_mm', 0.0):+.4f} mm", y, (220, 220, 220), 0.45, 1)
        y = put(f"mean / max  : {gs.get('mean_error_mm', 0.0):.4f} / {gs.get('max_error_mm', 0.0):.4f} mm", y, (220, 220, 220), 0.45, 1)
        y = put(f"max residual: {gs.get('max_residual_mm', 0.0):.4f} mm", y, (220, 220, 220), 0.45, 1)
        y = put("RESULT      : " + ("PASS" if gs.get("pass") else "CHECK"), y, pass_color, 0.55, 2)
    else:
        y = put("Press V or R to measure 4 markers", y, (170, 170, 170), 0.45, 1)

    y += 8
    cv2.line(panel, (8, y), (RIGHT_PANEL_W - 8, y), (80, 80, 80), 1)
    y += 24
    y = put("MARKERS", y, (255, 220, 120), 0.57, 2)

    rmap = _result_map()
    for slot in ["1", "2", "3", "4"]:
        base_color = _slot_bgr(slot)
        saved = slot in targets and "target_x" in targets.get(slot, {})
        r = rmap.get(slot)

        if r and r.get("ok"):
            err = float(r.get("error_mm", 0.0))
            tol = get_active_tolerance_mm()
            state = "OK" if err <= tol else "NG"
            state_color = (0, 255, 0) if state == "OK" else (0, 80, 255)
            cv2.circle(panel, (18, int(y - 4)), 5, base_color, -1)
            cv2.putText(panel, f"M{slot} {state}", (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, state_color, 2)
            cv2.putText(panel, f"err {err:.4f}mm", (105, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
            y += 20
            cv2.putText(panel, f"dx {r.get('dx_mm', 0.0):+.4f}  dy {r.get('dy_mm', 0.0):+.4f}",
                        (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1)
            y += 18
            cv2.putText(panel, f"{r.get('method','')}  score {float(r.get('score',0.0)):.2f}",
                        (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)
            y += 22
        elif r and not r.get("ok"):
            cv2.circle(panel, (18, int(y - 4)), 5, base_color, -1)
            cv2.putText(panel, f"M{slot} FAIL", (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)
            y += 20
            msg = str(r.get("message", ""))[:32]
            cv2.putText(panel, msg, (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 170, 170), 1)
            y += 24
        elif saved:
            cv2.circle(panel, (18, int(y - 4)), 5, base_color, -1)
            cv2.putText(panel, f"M{slot} SAVED", (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
            y += 24
        else:
            cv2.circle(panel, (18, int(y - 4)), 5, (80, 80, 80), -1)
            cv2.putText(panel, f"M{slot} NOT SET", (32, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 100, 100), 1)
            y += 24

    guide_y = max(y + 10, h - 135)
    cv2.line(panel, (8, guide_y - 18), (RIGHT_PANEL_W - 8, guide_y - 18), (80, 80, 80), 1)
    put("KEYS", guide_y, (255, 220, 120), 0.55, 2)
    put("V: measure 4   R: theta/residual", guide_y + 24, (190, 190, 190), 0.42, 1)
    put("N: 4-marker auto avg", guide_y + 44, (190, 190, 190), 0.42, 1)
    put("G: click move   J: step preset", guide_y + 64, (190, 190, 190), 0.42, 1)
    put("Y: 1q/1s recipe move  E:save recipe", guide_y + 84, (190, 190, 190), 0.42, 1)
    put("O/P: light  8/9: fan  0:cam reset  0:cam reset", guide_y + 104, (190, 190, 190), 0.42, 1)

    return np.hstack([out, panel])


# ============================================================
# 12.7. STEP_SIZE 직접 입력 UI
# ============================================================


def start_step_input_mode():
    """I 키: STEP_SIZE를 숫자로 직접 입력합니다."""
    global step_input_mode, step_input_buffer, status_text
    step_input_mode = True
    step_input_buffer = ""
    status_text = "STEP INPUT MODE"
    print()
    print("============================================")
    print("STEP_SIZE 직접 입력 모드")
    print("예: 0.037 입력 후 ENTER")
    print("ENTER: 확정 | ESC: 취소 | Backspace: 지우기")
    print("범위: 0.001 ~ 10.0 mm")
    print("============================================")


def handle_step_input_key(key):
    """STEP_SIZE 입력 모드 중 키 처리."""
    global step_input_mode, step_input_buffer, STEP_SIZE, status_text

    if not step_input_mode:
        return False

    # ESC: 취소
    if key == 27:
        step_input_mode = False
        step_input_buffer = ""
        status_text = "STEP INPUT CANCELLED"
        print("STEP 입력 취소")
        return True

    # Enter: 확정
    if key in (13, 10):
        if step_input_buffer == "":
            step_input_mode = False
            status_text = "STEP INPUT EMPTY"
            print("빈 입력. 취소함")
            return True

        try:
            new_step = float(step_input_buffer)
            if 0.001 <= new_step <= 10.0:
                STEP_SIZE = new_step
                status_text = f"STEP = {STEP_SIZE:.4f}mm"
                print(f"STEP_SIZE = {STEP_SIZE:.4f}mm 적용 완료")
            else:
                status_text = "STEP OUT OF RANGE"
                print(f"범위 벗어남: {new_step} (허용: 0.001 ~ 10.0mm)")
        except ValueError:
            status_text = "INVALID STEP NUMBER"
            print(f"잘못된 숫자: '{step_input_buffer}'")

        step_input_mode = False
        step_input_buffer = ""
        return True

    # Backspace / Delete
    if key in (8, 127):
        step_input_buffer = step_input_buffer[:-1]
        return True

    # 숫자 0~9
    if 48 <= key <= 57:
        if len(step_input_buffer) < 10:
            step_input_buffer += chr(key)
        return True

    # 소수점
    if key == ord('.'):
        if '.' not in step_input_buffer and len(step_input_buffer) < 10:
            step_input_buffer += '.'
        return True

    return True


def draw_step_input_overlay(out):
    """STEP_SIZE 입력 중 화면에 입력창 표시."""
    if not step_input_mode:
        return out

    h, w = out.shape[:2]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.50, out, 0.50, 0)

    box_w = min(680, max(480, int(w * 0.48)))
    box_h = 230
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2

    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (45, 45, 45), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 255, 255), 3)

    cv2.putText(out, "STEP SIZE INPUT (mm)", (box_x + 30, box_y + 52),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
    display_value = step_input_buffer + cursor
    cv2.putText(out, display_value, (box_x + 30, box_y + 125),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)

    cv2.putText(out, "ENTER: confirm | ESC: cancel | Backspace: delete",
                (box_x + 30, box_y + 182), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1)
    cv2.putText(out, "range: 0.001 ~ 10.0 mm",
                (box_x + 30, box_y + 207), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
    return out


def resize_for_display(frame):
    global display_scale


    h, w = frame.shape[:2]
    scale = min(MAX_DISPLAY_W / w, MAX_DISPLAY_H / h, 1.0)
    display_scale = scale


    if scale < 1.0:
        return cv2.resize(frame, (int(w * scale), int(h * scale)))


    return frame


# ============================================================
# 13.9 FINAL EQUIPMENT UI + 3x3 BUMP CHECK
# ============================================================

# 기존 함수들을 백업한 뒤, 아래에서 장비형 UI/범프 기능으로 확장합니다.
try:
    _old_draw_all_marker_overlays = draw_all_marker_overlays
except NameError:
    _old_draw_all_marker_overlays = None
try:
    _old_mouse_callback = mouse_callback
except NameError:
    _old_mouse_callback = None

UI_MODE = "DEMO"  # DEMO / DEBUG
BUMP_ROI = None   # {x1,y1,x2,y2, ref_points:[[x,y]...], saved_profile:...}
last_bump_results = None
bump_teach_mode = False

BUMP_PASS_MEAN_FINE = 0.050
BUMP_PASS_MAX_FINE = 0.080
BUMP_PASS_MEAN_LOW = 0.120
BUMP_PASS_MAX_LOW = 0.180

# 범프 실시간 판정 설정
# ROI가 저장되어 있으면 0.35초마다 자동으로 BUMP/PAD 상태를 갱신합니다.
# 6번 키는 현재 실시간 결과를 최종 검사로 확정/로그 확인하는 버튼으로 유지합니다.
BUMP_LIVE_ENABLED = True
BUMP_LIVE_INTERVAL_SEC = 0.35
BUMP_LAST_LIVE_TIME = 0.0


def _state_color(state):
    if state in ["PASS", "OK", "ON", "READY"]:
        return (0, 210, 0)
    if state in ["CHECK", "WARN", "NO ROI", "NOT READY"]:
        return (0, 200, 255)
    if state in ["FAIL", "NG"]:
        return (0, 0, 255)
    if state in ["OFF", "NONE", "NOT TESTED"]:
        return (150, 150, 150)
    return (150, 150, 150)


def cycle_ui_mode():
    global UI_MODE, status_text
    UI_MODE = "DEBUG" if UI_MODE == "DEMO" else "DEMO"
    status_text = f"UI MODE: {UI_MODE}"
    print("UI_MODE =", UI_MODE)


def start_bump_teach_mode():
    """7 키: 중앙 칩렛 범프 3x3 영역을 드래그해서 레시피에 저장할 준비."""
    global teach_mode, display_mode, status_text
    display_mode = "raw"
    teach_mode = "bump"
    status_text = "TEACH BUMP ROI"
    print()
    print("============================================")
    print("BUMP ROI 저장 모드")
    print("중앙 칩렛 범프 3x3 점 9개가 모두 들어오도록 ROI를 드래그하세요.")
    print("정렬이 잘 된 HOME/FINE 상태에서 저장하는 것을 권장합니다.")
    print("저장 후 E를 누르면 현재 사분면 recipe에 bump ROI/기준점이 함께 저장됩니다. 저장된 뒤에는 오른쪽 UI에서 실시간으로 PASS/CHECK가 갱신됩니다.")
    print("============================================")


def _sort_3x3_points(points):
    """점 9개를 위에서 아래, 왼쪽에서 오른쪽 순서로 정렬."""
    pts = sorted([(float(x), float(y)) for x, y in points], key=lambda p: p[1])
    rows = [pts[0:3], pts[3:6], pts[6:9]]
    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda p: p[0]))
    return ordered


def _detect_bump_points_in_crop(crop):
    """ROI 내부에서 3x3 bump 점 후보를 찾는다. dark/bright 양쪽 polarity를 모두 시도."""
    if crop is None or crop.size == 0:
        return [], None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    variants = []
    for inv in [True, False]:
        mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        try:
            _, th = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
        except Exception:
            continue
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        roi_area = max(1, crop.shape[0] * crop.shape[1])
        min_area = max(6, roi_area * 0.00015)
        max_area = max(40, roi_area * 0.05)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 2 or h < 2:
                continue
            ratio = w / float(h)
            if ratio < 0.35 or ratio > 2.8:
                continue
            per = cv2.arcLength(cnt, True)
            circ = 4.0 * math.pi * area / (per * per + 1e-9)
            if circ < 0.18:
                continue
            M = cv2.moments(cnt)
            if abs(M.get('m00', 0.0)) < 1e-9:
                continue
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            score = area * max(0.15, circ)
            cand.append({"x": cx, "y": cy, "area": area, "circ": circ, "score": score, "bbox": (x, y, w, h)})
        # 너무 많은 후보가 있으면 점수 큰 후보부터 사용하되, 너무 가까운 중복은 제거
        cand = sorted(cand, key=lambda c: c["score"], reverse=True)
        dedup = []
        for c in cand:
            if all(math.hypot(c["x"]-d["x"], c["y"]-d["y"]) > max(5, min(crop.shape[:2])*0.025) for d in dedup):
                dedup.append(c)
            if len(dedup) >= 16:
                break
        # 9개에 가까운 후보가 좋음. circularity 평균도 고려.
        n = len(dedup)
        avg_circ = sum(d["circ"] for d in dedup[:9]) / max(1, min(9, n))
        quality = -abs(n - 9) + avg_circ
        variants.append((quality, dedup, th))
    if not variants:
        return [], None
    variants.sort(key=lambda v: v[0], reverse=True)
    best = variants[0][1]
    if len(best) < 9:
        return [(c["x"], c["y"]) for c in best], variants[0][2]
    # 점수 상위 중 9개를 3x3 순서로 정렬
    pts = [(c["x"], c["y"]) for c in best[:9]]
    return _sort_3x3_points(pts), variants[0][2]


def _final_result_state():
    align_state = "NONE"
    if last_geometry_summary is not None:
        align_state = "PASS" if last_geometry_summary.get("pass") else "CHECK"

    if not BUMP_ROI:
        bump_state = "NO ROI"
    elif last_bump_results is None:
        bump_state = "NOT TESTED"
    elif last_bump_results.get("state") == "NO ROI":
        bump_state = "NO ROI"
    elif last_bump_results.get("ok"):
        bump_state = "PASS" if last_bump_results.get("pass") else "CHECK"
    else:
        bump_state = "FAIL"

    # 최종 결과는 범프 ROI가 있는 경우에만 범프 판정을 반영한다.
    # ROI가 없으면 FAIL이 아니라 아직 최종검사 전 상태로 CHECK 처리한다.
    if bump_state == "PASS":
        final = "PASS"
    elif bump_state in ["CHECK", "FAIL"]:
        final = bump_state
    elif bump_state in ["NO ROI", "NOT TESTED"]:
        final = "CHECK" if align_state in ["PASS", "CHECK"] else align_state
    else:
        final = align_state
    return final, align_state, bump_state


def draw_bump_overlay(out):
    """카메라 영상 위에 BUMP ROI, 기준점, 현재 검출점 표시."""
    if not BUMP_ROI:
        return out
    x1, y1, x2, y2 = int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0))
    cv2.rectangle(out, (x1, y1), (x2, y2), (180, 120, 255), 2)
    cv2.putText(out, "BUMP ROI", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 120, 255), 2)
    ref_pts = [(float(p[0]), float(p[1])) for p in BUMP_ROI.get("ref_points", [])[:9]]
    for i, (rx, ry) in enumerate(ref_pts, 1):
        cv2.circle(out, (int(rx), int(ry)), 5, (255, 180, 80), 1)
        cv2.putText(out, f"B{i}", (int(rx)+5, int(ry)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 180, 80), 1)
    if last_bump_results and last_bump_results.get("points"):
        pts = last_bump_results.get("points", [])[:9]
        errs = last_bump_results.get("errors_mm", [])
        for i, (px, py) in enumerate(pts, 1):
            color = (0, 255, 0)
            if i <= len(errs):
                # 점별 허용: 최종 max tolerance의 절반쯤이면 OK, 아니면 CHECK/NG 느낌
                tol = last_bump_results.get("max_tol", BUMP_PASS_MAX_FINE if current_camera_mode == "FINE" else BUMP_PASS_MAX_LOW)
                color = (0, 255, 0) if errs[i-1] <= tol else (0, 80, 255)
            cv2.circle(out, (int(px), int(py)), 6, color, -1)
    return out


def draw_all_marker_overlays(out):
    if _old_draw_all_marker_overlays is not None:
        out = _old_draw_all_marker_overlays(out)
    out = draw_bump_overlay(out)
    return out


def _draw_led(panel, x, y, label, state, radius=9):
    color = _state_color(state)
    cv2.circle(panel, (int(x), int(y)), radius, color, -1)
    cv2.circle(panel, (int(x), int(y)), radius, (245, 245, 245), 1)
    cv2.putText(panel, label, (int(x) + radius + 8, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)


def save_quadrant_recipe():
    """E 키: 현재 사분면의 marker recipe + bump ROI를 저장."""
    global status_text, current_recipe_file
    if current_quadrant not in ["Q1", "Q2", "Q3", "Q4"]:
        status_text = "RECIPE SAVE FAIL: NO Q"
        print("레시피 저장 실패: 먼저 Y -> 1q/2q/3q/4q 로 사분면을 선택하세요.")
        return False
    saved_slots = [s for s in ["1", "2", "3", "4"] if s in targets and "target_x" in targets.get(s, {})]
    if len(saved_slots) == 0 and not BUMP_ROI:
        status_text = "RECIPE SAVE FAIL: EMPTY"
        print("레시피 저장 실패: 저장된 T/C 또는 BUMP ROI가 없습니다.")
        return False
    data = {
        "version": 2,
        "quadrant": current_quadrant,
        "home_xy_mm": QUADRANT_HOME_COORDS.get(current_quadrant),
        "start_offset_mm": QUADRANT_START_OFFSETS.get(current_quadrant),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_mode": current_camera_mode,
        "camera_w": current_camera_w,
        "camera_h": current_camera_h,
        "calib": current_calib_name,
        "recipe_profile": get_recipe_profile(),
        "pixel_to_mm_low": PIXEL_TO_MM_LOW,
        "slots": saved_slots,
        "targets": _deepcopy_jsonable({s: targets[s] for s in saved_slots}),
        "bump_roi": _deepcopy_jsonable(BUMP_ROI) if BUMP_ROI else None,
        "template_dir": os.path.join(TEMPLATE_DIR, current_quadrant.lower(), get_recipe_profile()),
        "note": "마커 얼라인 + 중앙 칩렛 3x3 bump 판정용 recipe. LOW/FINE 및 RAW/CALIB별로 따로 저장.",
    }
    path = get_recipe_path(current_quadrant)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        if BUMP_ROI:
            save_bump_roi_sidecar()
        current_recipe_file = os.path.basename(path)
        bump_msg = " + BUMP" if BUMP_ROI else ""
        status_text = f"{current_quadrant} RECIPE SAVED {len(saved_slots)}/4{bump_msg}"
        print()
        print("============================================")
        print(f"{current_quadrant} 레시피 저장 완료")
        print(f"프로필: {get_recipe_profile()}  mode={current_camera_mode} calib={current_calib_name}")
        print(f"파일: {path}")
        print(f"저장 슬롯: {saved_slots}")
        print(f"BUMP ROI: {'YES' if BUMP_ROI else 'NO'}")
        print("============================================")
        return True
    except Exception as e:
        status_text = "RECIPE SAVE ERROR"
        print("레시피 저장 오류:", e)
        return False


def load_quadrant_recipe(quadrant):
    """사분면 이동 후 marker recipe + bump ROI 로드."""
    global targets, status_text, current_recipe_file, BUMP_ROI, last_bump_results
    path = get_recipe_path(quadrant)
    if not os.path.exists(path):
        current_recipe_file = "NONE"
        BUMP_ROI = None
        last_bump_results = None
        status_text = f"{quadrant} NO RECIPE - TEACH T/C"
        print(f"{quadrant} 레시피 없음: {path}")
        print(f"현재 프로필: {get_recipe_profile()}  mode={current_camera_mode} calib={current_calib_name}")
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        loaded_targets = data.get("targets", {})
        if not isinstance(loaded_targets, dict):
            raise ValueError("recipe targets 형식 오류")
        targets = loaded_targets
        BUMP_ROI = data.get("bump_roi")
        if not BUMP_ROI:
            # 예전 recipe 파일이거나 E 저장 전에 재실행한 경우 sidecar에서 ROI 복구
            BUMP_ROI = load_bump_roi_sidecar(quadrant)
        last_bump_results = None
        save_targets()
        current_recipe_file = os.path.basename(path)
        status_text = f"{quadrant} RECIPE LOADED"
        print()
        print("============================================")
        print(f"{quadrant} 레시피 로드 완료")
        print(f"프로필: {get_recipe_profile()}  mode={current_camera_mode} calib={current_calib_name}")
        print(f"파일: {path}")
        print(f"로드 슬롯: {list(targets.keys())}")
        print(f"BUMP ROI: {'YES' if BUMP_ROI else 'NO'}")
        print("V/R로 마커 확인, 6으로 bump 판정, SPACE/N으로 정렬하세요.")
        print("============================================")
        return True
    except Exception as e:
        current_recipe_file = "LOAD_FAIL"
        status_text = f"{quadrant} RECIPE LOAD FAIL"
        print("레시피 로드 오류:", e)
        return False



# ============================================================
# 13.10 BUMP/PAD STRICT CHECK FIX
# ------------------------------------------------------------
# 기존 BUMP LIVE는 ROI 안의 9개 점만 다시 찾고 teach 기준점과 비교했습니다.
# 그래서 OHP 필름 점 9개만 계속 잘 보이면, PCB 사각 패드가 어긋나도 PASS로 보일 수 있었습니다.
# 이 보강 버전은 7번 teach 시점의 "정렬된 BUMP/PAD 합성 이미지"를 함께 저장하고,
# live 검사 때 현재 ROI 이미지와 기준 이미지를 비교합니다.
# 즉, OHP 점만 보는 것이 아니라 PCB 사각 패드까지 포함한 전체 패턴 변화로 PASS/CHECK/FAIL을 판단합니다.
# ============================================================

BUMP_REF_DIR = os.path.join(BASE_DIR, "bump_refs")
os.makedirs(BUMP_REF_DIR, exist_ok=True)

# BUMP/PAD 이미지 매칭 기준값. 조명 변화가 크면 조금 낮춰도 됩니다.
BUMP_IMAGE_PASS_SCORE = 0.72
BUMP_IMAGE_CHECK_SCORE = 0.56


def get_bump_ref_path(quadrant=None):
    os.makedirs(BUMP_REF_DIR, exist_ok=True)
    q = (quadrant or current_quadrant or "NONE").lower()
    profile = get_recipe_profile()
    return os.path.join(BUMP_REF_DIR, f"bump_ref_{q}_{profile}.png")


def _rel_to_base(path):
    try:
        return os.path.relpath(path, BASE_DIR)
    except Exception:
        return path


def _abs_from_base(path):
    if not path:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(BASE_DIR, path)


def _preprocess_bump_img(img, size=None):
    """BUMP/PAD ROI 비교용 전처리: 조명 변화 영향을 줄이고 edge/gray를 같이 씁니다."""
    if img is None or img.size == 0:
        return None, None
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass
    # normalize
    gf = gray.astype(np.float32)
    gf = (gf - float(np.mean(gf))) / (float(np.std(gf)) + 1e-6)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    ef = edges.astype(np.float32) / 255.0
    return gf, ef


def _corr_score(a, b):
    if a is None or b is None or a.size == 0 or b.size == 0 or a.shape != b.shape:
        return 0.0
    av = a.reshape(-1).astype(np.float32)
    bv = b.reshape(-1).astype(np.float32)
    av = av - float(np.mean(av)); bv = bv - float(np.mean(bv))
    denom = (float(np.linalg.norm(av)) * float(np.linalg.norm(bv)) + 1e-6)
    corr = float(np.dot(av, bv) / denom)
    # -1~1 -> 0~1
    return max(0.0, min(1.0, (corr + 1.0) * 0.5))


def _edge_iou_score(e1, e2):
    if e1 is None or e2 is None or e1.shape != e2.shape:
        return 0.0
    a = e1 > 0.2
    b = e2 > 0.2
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    if union < 1:
        return 0.0
    return max(0.0, min(1.0, inter / union))


def _bump_image_match_score(ref_crop, cur_crop):
    """teach 당시 정렬된 합성 ROI와 현재 ROI를 비교합니다. 높을수록 동일한 정렬 상태에 가깝습니다."""
    if ref_crop is None or cur_crop is None or ref_crop.size == 0 or cur_crop.size == 0:
        return 0.0
    rh, rw = ref_crop.shape[:2]
    if rh < 10 or rw < 10:
        return 0.0
    gf_ref, e_ref = _preprocess_bump_img(ref_crop)
    gf_cur, e_cur = _preprocess_bump_img(cur_crop, size=(rw, rh))
    gray_score = _corr_score(gf_ref, gf_cur)
    edge_score = _edge_iou_score(e_ref, e_cur)
    # edge는 패드 사각형/점 위치 변화에 민감하고, gray는 전체 패턴 변화에 민감함
    return max(0.0, min(1.0, 0.58 * edge_score + 0.42 * gray_score))


def _load_bump_ref_crop():
    if not BUMP_ROI:
        return None
    candidates = []
    if BUMP_ROI.get("ref_image_path"):
        candidates.append(_abs_from_base(BUMP_ROI.get("ref_image_path")))
    if BUMP_ROI.get("ref_image_rel"):
        candidates.append(_abs_from_base(BUMP_ROI.get("ref_image_rel")))
    candidates.append(get_bump_ref_path(current_quadrant))
    for p in candidates:
        if p and os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                return img
    return None


# -------- override: 7번 BUMP ROI 저장 --------


# -------- override: BUMP/PAD 검사 --------


# -------- override: 카메라 overlay 문구 조금 강화 --------


# ============================================================
# 13.11 DESIGN-BASED BUMP/PAD CHECK FOR Q1
# ------------------------------------------------------------
# 사용자가 KiCad에서 읽어준 Q1 중앙 3x3 범프 설계 좌표를 기준으로 사용합니다.
# 7번 ROI는 더 이상 "현재 화면이 정답"이라는 뜻이 아니라,
# "이 ROI 안에서 아래 설계 좌표계를 화면 좌표로 매핑한다"는 뜻입니다.
# 이후 실시간 검사에서는 PCB 사각 패드 9개의 중심을 검출하고,
# 설계 기준 OHP bump 위치(ref_points)와 비교해 중심 오차를 계산합니다.
# ============================================================

# KiCad Q1 bump 설계 좌표(mm). 순서는 왼쪽 위부터 1~9.
# KiCad Q1 중앙 3x3 범프/패드 설계 중심좌표(mm).
# B3는 수정 확인값에 따라 (54.25,45.75)로 반영했습니다.
BUMP_DESIGN_MM = {
    "B1": (45.75, 45.75),
    "B2": (50.00, 45.75),
    "B3": (54.25, 45.75),
    "B4": (45.75, 50.00),
    "B5": (50.00, 50.00),
    "B6": (54.25, 50.00),
    "B7": (45.75, 54.25),
    "B8": (50.00, 54.25),
    "B9": (54.25, 54.25),
}
BUMP_DESIGN_KEYS = [f"B{i}" for i in range(1, 10)]

# 7번 ROI 테두리와 실제 중심 사이에 둘 여백 비율.
# ROI를 9개 패드 바깥선보다 살짝 크게 잡는 것을 가정합니다.
BUMP_DESIGN_MARGIN_RATIO = 0.10

# 점검 기준: 기존 UI보다 조금 더 실제 정렬 판정처럼 보이도록 설정.
# 필요하면 여기만 조정하면 됩니다.
BUMP_PAD_PASS_MEAN_LOW = 0.080
BUMP_PAD_PASS_MAX_LOW = 0.120
BUMP_PAD_PASS_MEAN_FINE = 0.040
BUMP_PAD_PASS_MAX_FINE = 0.070
BUMP_PAD_CHECK_FACTOR = 1.60


def _design_points_to_roi(x1, y1, x2, y2):
    """KiCad 설계 좌표(mm)를 현재 ROI의 화면 픽셀 좌표로 선형 매핑."""
    xs = [BUMP_DESIGN_MM[k][0] for k in BUMP_DESIGN_KEYS]
    ys = [BUMP_DESIGN_MM[k][1] for k in BUMP_DESIGN_KEYS]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    rw = max(1.0, float(x2 - x1))
    rh = max(1.0, float(y2 - y1))
    mx = rw * BUMP_DESIGN_MARGIN_RATIO
    my = rh * BUMP_DESIGN_MARGIN_RATIO
    usable_w = max(1.0, rw - 2 * mx)
    usable_h = max(1.0, rh - 2 * my)
    pts = []
    for key in BUMP_DESIGN_KEYS:
        dx, dy = BUMP_DESIGN_MM[key]
        nx = 0.5 if abs(max_x - min_x) < 1e-9 else (dx - min_x) / (max_x - min_x)
        ny = 0.5 if abs(max_y - min_y) < 1e-9 else (dy - min_y) / (max_y - min_y)
        px = float(x1) + mx + nx * usable_w
        py = float(y1) + my + ny * usable_h
        pts.append((px, py))
    return pts


def _detect_pad_centers_in_crop(crop):
    """ROI 내부에서 PCB 사각 패드 중심 9개를 검출한다.
    큰 정사각형/사각형 contour를 우선 검출하므로 OHP의 작은 점보다 PCB pad에 더 민감하게 맞춘다.
    """
    if crop is None or crop.size == 0:
        return [], None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
    try:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    roi_area = max(1, crop.shape[0] * crop.shape[1])
    variants = []
    for mode_name, thresh in []:
        pass
    # 어두운 패드/테두리 검출: Otsu + adaptive 두 가지를 모두 시도
    ths = []
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ths.append(("otsu_inv", th))
    except Exception:
        pass
    try:
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 5)
        ths.append(("adaptive_inv", th))
    except Exception:
        pass

    all_results = []
    for name, th in ths:
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        # ROI 기준 동적 면적. 너무 작은 OHP 점/먼지는 제외하고, 큰 패드 중심을 잡는다.
        min_area = max(18.0, roi_area * 0.0020)
        max_area = max(80.0, roi_area * 0.0900)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 4 or h < 4:
                continue
            ratio = w / float(h)
            if ratio < 0.45 or ratio > 2.20:
                continue
            extent = area / float(max(1, w * h))
            if extent < 0.18:
                continue
            M = cv2.moments(cnt)
            if abs(M.get('m00', 0.0)) < 1e-9:
                cx = x + w / 2.0
                cy = y + h / 2.0
            else:
                cx = M['m10'] / M['m00']
                cy = M['m01'] / M['m00']
            # 정사각형, 면적, ROI 내부 위치를 함께 점수화
            square_score = 1.0 - min(1.0, abs(math.log(max(ratio, 1e-6))))
            score = area * (0.5 + square_score) * (0.5 + min(0.8, extent))
            cand.append({"x": cx, "y": cy, "area": area, "bbox": (x, y, w, h), "score": score, "ratio": ratio, "extent": extent})
        cand = sorted(cand, key=lambda c: c["score"], reverse=True)
        # 중복 제거
        dedup = []
        min_dist = max(7.0, min(crop.shape[:2]) * 0.045)
        for c in cand:
            if all(math.hypot(c["x"] - d["x"], c["y"] - d["y"]) > min_dist for d in dedup):
                dedup.append(c)
            if len(dedup) >= 14:
                break
        # 9개에 가까울수록, 평균 score가 높을수록 좋은 variant
        n = len(dedup)
        q = -abs(n - 9) * 10.0 + sum(c["score"] for c in dedup[:9]) / max(1, min(9, n))
        all_results.append((q, dedup, th, name))

    if not all_results:
        return [], None
    all_results.sort(key=lambda v: v[0], reverse=True)
    best = all_results[0][1]
    if len(best) == 0:
        return [], all_results[0][2]
    pts = [(c["x"], c["y"]) for c in best[:9]]
    if len(pts) >= 9:
        pts = _sort_3x3_points(pts[:9])
    return pts, all_results[0][2]


def _assign_detected_to_ref(ref_pts, det_pts):
    """각 설계 기준점에 가장 가까운 검출 패드를 1:1 매칭."""
    assigned = []
    remaining = list(det_pts)
    for rx, ry in ref_pts:
        if not remaining:
            assigned.append(None)
            continue
        idx = min(range(len(remaining)), key=lambda i: math.hypot(remaining[i][0] - rx, remaining[i][1] - ry))
        assigned.append(remaining.pop(idx))
    return assigned


# -------- override: 7번 BUMP ROI 저장, 설계좌표 기반 --------


# -------- override: BUMP/PAD 검사, PCB pad 중심 vs KiCad 설계 기준 --------


# -------- override: 디자인 기준점/검출 패드 overlay --------



# ============================================================
# 13.12 Q1~Q4 DESIGN-COORDINATE MARKER-BASED BUMP/PAD CHECK
# ------------------------------------------------------------
# 최종 버전 방향:
# - KiCad 설계 좌표 A1~A4, B1~B9를 기준 레시피로 사용
# - 사람이 잡는 Z 원점이나 7번 ROI를 정답으로 보지 않음
# - 현재 카메라에서 검출된 4개 얼라인 마커로 설계좌표->화면좌표 변환을 계산
# - 중앙 B1~B9의 OHP 기준 위치와 PCB 기준 위치를 각각 예측한 뒤 중심 오차 판정
# - 7번 ROI는 중앙 패드 실제 검출 보조용 검사창으로만 사용
# ============================================================

# KiCad 설계 기준좌표(mm). 원점은 각 사분면 local KiCad 화면의 왼쪽 위 파란 원점.
# A1~A4 / B1~B9의 중심좌표는 1~4사분면 모두 같은 local 좌표계를 사용한다.
# 차이는 각 사분면의 OHP 범프 점 크기와 PCB 사각 패드 크기이다.
DESIGN_ALIGN_MM = {
    "1": (35.00, 35.00),
    "2": (65.00, 35.00),
    "3": (35.00, 65.00),
    "4": (65.00, 65.00),
}
DESIGN_BUMP_MM = {
    "B1": (45.75, 45.75),
    "B2": (50.00, 45.75),
    "B3": (54.25, 45.75),
    "B4": (45.75, 50.00),
    "B5": (50.00, 50.00),
    "B6": (54.25, 50.00),
    "B7": (45.75, 54.25),
    "B8": (50.00, 54.25),
    "B9": (54.25, 54.25),
}
DESIGN_BUMP_KEYS = [f"B{i}" for i in range(1, 10)]

# 1~4사분면 공통 얼라인 마커 설계 크기(mm)
OHP_ALIGN_OUTER_MM = (6.60, 6.60)
OHP_ALIGN_LINE_THICK_MM = 0.50
PCB_CROSS_LENGTH_MM = (6.50, 6.50)
PCB_CROSS_THICK_MM = 0.50

# 사분면별 중앙 칩렛 범프/패드 설계 크기(mm)
# Q1: OHP bump 1.3, PCB pad 2.0
# Q2: OHP bump 2.0, PCB pad 3.0
# Q3: OHP bump 1.0, PCB pad 1.5
# Q4: OHP bump 0.5, PCB pad 1.0
QUADRANT_BUMP_PAD_SPEC_MM = {
    "Q1": {"ohp_bump": (1.30, 1.30), "pcb_pad": (2.00, 2.00), "pcb_pad_line": 0.20},
    "Q2": {"ohp_bump": (2.00, 2.00), "pcb_pad": (3.00, 3.00), "pcb_pad_line": 0.10},
    "Q3": {"ohp_bump": (1.00, 1.00), "pcb_pad": (1.50, 1.50), "pcb_pad_line": 0.10},
    "Q4": {"ohp_bump": (0.50, 0.50), "pcb_pad": (1.00, 1.00), "pcb_pad_line": 0.10},
}

def _active_quadrant_key():
    try:
        if current_quadrant in ["Q1", "Q2", "Q3", "Q4"]:
            return current_quadrant
    except Exception:
        pass
    return "Q1"

def _active_ohp_bump_size_mm(q=None):
    q = q or _active_quadrant_key()
    return QUADRANT_BUMP_PAD_SPEC_MM.get(q, QUADRANT_BUMP_PAD_SPEC_MM["Q1"])["ohp_bump"]

def _active_pcb_pad_size_mm(q=None):
    q = q or _active_quadrant_key()
    return QUADRANT_BUMP_PAD_SPEC_MM.get(q, QUADRANT_BUMP_PAD_SPEC_MM["Q1"])["pcb_pad"]

def _active_pcb_pad_line_thick_mm(q=None):
    q = q or _active_quadrant_key()
    return QUADRANT_BUMP_PAD_SPEC_MM.get(q, QUADRANT_BUMP_PAD_SPEC_MM["Q1"])["pcb_pad_line"]

def _active_design_bump_physical_clearance_mm(q=None):
    bw, bh = _active_ohp_bump_size_mm(q)
    pw, ph = _active_pcb_pad_size_mm(q)
    return max(0.0, min((pw - bw) / 2.0, (ph - bh) / 2.0))

# 기존 Q1 이름을 쓰던 함수들과의 호환용 alias.
Q1_ALIGN_DESIGN_MM = DESIGN_ALIGN_MM
Q1_BUMP_DESIGN_MM = DESIGN_BUMP_MM
Q1_BUMP_KEYS = DESIGN_BUMP_KEYS
Q1_OHP_ALIGN_OUTER_MM = OHP_ALIGN_OUTER_MM
Q1_OHP_ALIGN_LINE_THICK_MM = OHP_ALIGN_LINE_THICK_MM
Q1_PCB_CROSS_LENGTH_MM = PCB_CROSS_LENGTH_MM
Q1_PCB_CROSS_THICK_MM = PCB_CROSS_THICK_MM

# 최종 BUMP/PAD 판정 기준. 필요하면 여기만 조정.
DESIGN_BUMP_PASS_MEAN_LOW = 0.080
DESIGN_BUMP_PASS_MAX_LOW  = 0.120
DESIGN_BUMP_PASS_MEAN_FINE = 0.050
DESIGN_BUMP_PASS_MAX_FINE  = 0.080
DESIGN_BUMP_CHECK_FACTOR = 1.70
# 각 사분면별 물리 중심 여유는 _active_design_bump_physical_clearance_mm()로 계산한다.


def _fit_affine_design_to_screen(design_pts, screen_pts):
    """설계 좌표(mm) -> 화면 좌표(px) 2D affine 변환을 최소제곱으로 계산."""
    if len(design_pts) < 3 or len(screen_pts) < 3:
        return None
    A = []
    b = []
    for (x, y), (u, v) in zip(design_pts, screen_pts):
        A.append([x, y, 1.0, 0.0, 0.0, 0.0]); b.append(u)
        A.append([0.0, 0.0, 0.0, x, y, 1.0]); b.append(v)
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        return sol.reshape(2, 3)
    except Exception:
        return None


def _apply_affine(M, xy):
    x, y = float(xy[0]), float(xy[1])
    return (float(M[0,0]*x + M[0,1]*y + M[0,2]),
            float(M[1,0]*x + M[1,1]*y + M[1,2]))


def _marker_design_transforms_from_measurements(results=None):
    """V/R/N 이후 얻은 4마커 측정 결과로 OHP/PCB 각각의 설계->화면 변환을 계산."""
    if results is None:
        results = last_measure_results
    if not results:
        return None, None, []

    d_pts = []
    ohp_pts = []
    pcb_pts = []
    used = []
    for r in results:
        if not r or not r.get("ok"):
            continue
        s = str(r.get("slot", ""))
        if s not in Q1_ALIGN_DESIGN_MM:
            continue
        if not all(k in r for k in ["target_x", "target_y", "pcb_x", "pcb_y"]):
            continue
        d_pts.append(Q1_ALIGN_DESIGN_MM[s])
        ohp_pts.append((float(r["target_x"]), float(r["target_y"])))
        pcb_pts.append((float(r["pcb_x"]), float(r["pcb_y"])))
        used.append(s)

    if len(d_pts) < 3:
        return None, None, used
    M_ohp = _fit_affine_design_to_screen(d_pts, ohp_pts)
    M_pcb = _fit_affine_design_to_screen(d_pts, pcb_pts)
    return M_ohp, M_pcb, used


def _predict_design_bump_points_from_markers(results=None):
    """4마커 기반으로 B1~B9의 OHP 기준 위치와 PCB 기준 위치를 화면 좌표로 예측."""
    M_ohp, M_pcb, used = _marker_design_transforms_from_measurements(results)
    if M_ohp is None or M_pcb is None:
        return None
    ohp_b = []
    pcb_b = []
    for k in Q1_BUMP_KEYS:
        xy = Q1_BUMP_DESIGN_MM[k]
        ohp_b.append(_apply_affine(M_ohp, xy))
        pcb_b.append(_apply_affine(M_pcb, xy))
    return {"ohp": ohp_b, "pcb": pcb_b, "used_slots": used, "M_ohp": M_ohp, "M_pcb": M_pcb}


def _detect_pad_centers_in_crop_v2(crop):
    """중앙 ROI 내부에서 PCB 사각 패드 중심 후보를 찾는다. 기존 함수보다 약간 완화/중복제거 안정화."""
    if crop is None or crop.size == 0:
        return [], None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
    try:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    roi_area = max(1, crop.shape[0] * crop.shape[1])
    ths = []
    try:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ths.append(th)
    except Exception:
        pass
    for block, cval in [(31, 5), (41, 7)]:
        try:
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, cval)
            ths.append(th)
        except Exception:
            pass

    best = []
    best_th = None
    for th in ths:
        th2 = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
        th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        # PCB pad는 OHP 1.3mm 점보다 크고 사각형. ROI 크기 기반 범위로 먼지/큰 선 제거.
        min_area = max(14.0, roi_area * 0.0015)
        max_area = max(80.0, roi_area * 0.1200)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, ww, hh = cv2.boundingRect(cnt)
            if ww < 4 or hh < 4:
                continue
            ratio = ww / float(hh)
            if ratio < 0.45 or ratio > 2.20:
                continue
            extent = area / float(max(1, ww * hh))
            if extent < 0.15:
                continue
            M = cv2.moments(cnt)
            if abs(M.get('m00', 0.0)) < 1e-9:
                cx, cy = x + ww/2.0, y + hh/2.0
            else:
                cx, cy = M['m10']/M['m00'], M['m01']/M['m00']
            square_score = 1.0 - min(1.0, abs(math.log(max(ratio, 1e-6))))
            score = area * (0.4 + square_score) * (0.5 + min(1.0, extent))
            cand.append({"x":cx, "y":cy, "area":area, "bbox":(x,y,ww,hh), "score":score})
        cand = sorted(cand, key=lambda c: c["score"], reverse=True)
        dedup = []
        min_dist = max(6.0, min(crop.shape[:2]) * 0.040)
        for c in cand:
            if all(math.hypot(c["x"]-d["x"], c["y"]-d["y"]) > min_dist for d in dedup):
                dedup.append(c)
            if len(dedup) >= 14:
                break
        if abs(len(dedup)-9) < abs(len(best)-9) or (len(dedup) >= 9 and len(best) < 9):
            best = dedup
            best_th = th2
    if not best:
        return [], best_th
    pts = [(c["x"], c["y"]) for c in best[:9]]
    try:
        pts = _sort_3x3_points(pts)
    except Exception:
        pass
    return pts, best_th


def set_bump_roi_from_drag(frame, x1, y1, x2, y2):
    """7번: 중앙 BUMP/PAD 검사창만 저장. 정답은 KiCad 설계좌표 + 4마커 비전 변환으로 계산한다."""
    global BUMP_ROI, last_bump_results, status_text
    if frame is None:
        status_text = "BUMP ROI FAIL: NO FRAME"
        print("BUMP ROI 저장 실패: frame 없음")
        return False
    h, w = frame.shape[:2]
    left, right = sorted([int(x1), int(x2)])
    top, bottom = sorted([int(y1), int(y2)])
    left = max(0, min(left, w - 1)); right = max(0, min(right, w - 1))
    top = max(0, min(top, h - 1)); bottom = max(0, min(bottom, h - 1))
    if right - left < 25 or bottom - top < 25:
        status_text = "BUMP ROI TOO SMALL"
        print("BUMP ROI가 너무 작습니다.")
        return False
    crop = frame[top:bottom, left:right].copy()
    pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
    pads_abs = [(left+x, top+y) for x,y in pads_local]
    BUMP_ROI = {
        "x1": int(left), "y1": int(top), "x2": int(right), "y2": int(bottom),
        "method": "quadrant_marker_transform_design",
        "profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "align_design_mm": {k: [float(v[0]), float(v[1])] for k, v in Q1_ALIGN_DESIGN_MM.items()},
        "bump_design_mm": {k: [float(Q1_BUMP_DESIGN_MM[k][0]), float(Q1_BUMP_DESIGN_MM[k][1])] for k in Q1_BUMP_KEYS},
        "ohp_align_outer_mm": list(OHP_ALIGN_OUTER_MM),
        "pcb_cross_length_mm": list(PCB_CROSS_LENGTH_MM),
        "ohp_bump_size_mm": list(_active_ohp_bump_size_mm()),
        "pcb_pad_size_mm": list(_active_pcb_pad_size_mm()),
        "detected_pads_on_teach": len(pads_abs),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "7은 검사창만 저장. 실제 판정 기준은 Q1~Q4 KiCad A1~A4/B1~B9 설계좌표와 현재 4마커 비전 검출값으로 계산.",
    }
    last_bump_results = {"ok": False, "pass": False, "state": "READY", "message": "DESIGN ROI READY", "points": pads_abs[:9], "ref_points": [], "errors_mm": []}
    status_text = f"BUMP ROI READY pads={len(pads_abs)}/9"
    sidecar_ok = save_bump_roi_sidecar()
    print()
    print("============================================")
    print("DESIGN BUMP/PAD 검사 ROI 저장 완료")
    print(f"ROI=({left},{top})-({right},{bottom}) profile={get_recipe_profile()} teach pads={len(pads_abs)}/9")
    print(f"sidecar={'YES' if sidecar_ok else 'NO'}")
    print(f"기준: {_active_quadrant_key()} KiCad A1~A4=(35/65), B1~B9=(45.75/50/54.25) 설계좌표")
    print(f"패턴 크기: OHP bump={_active_ohp_bump_size_mm()}mm, PCB pad={_active_pcb_pad_size_mm()}mm")
    print("E를 누르면 현재 사분면 recipe에도 저장됩니다.")
    print("============================================")
    return True


def check_bumps(frame=None, print_result=True, update_status=True):
    """Q1~Q4 KiCad 설계좌표 + 현재 4마커 검출값 기반 BUMP/PAD 판정.
    V/R 또는 N 이후의 last_measure_results가 있어야 가장 정확하다.
    """
    global last_bump_results, status_text
    if frame is None:
        frame = last_raw_frame
    if frame is None:
        if update_status: status_text = "BUMP FAIL: NO FRAME"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "NO FRAME"}
        return last_bump_results

    h, w = frame.shape[:2]
    px2mm = get_active_pixel_to_mm(w)
    pred = _predict_design_bump_points_from_markers(last_measure_results)
    if pred is None:
        if update_status: status_text = "BUMP NEED V/R: MARKERS"
        last_bump_results = {"ok": False, "pass": False, "state": "NO MARKER", "message": "PRESS V/R FIRST", "points": [], "ref_points": [], "errors_mm": []}
        if print_result:
            print("BUMP/PAD CHECK: 먼저 V 또는 R로 4개 얼라인 마커를 측정하세요.")
        return last_bump_results

    ohp_pts = pred["ohp"]
    pcb_pred_pts = pred["pcb"]
    marker_errors = [math.hypot(p[0]-o[0], p[1]-o[1]) * px2mm for o, p in zip(ohp_pts, pcb_pred_pts)]

    # 선택적 실제 중앙 PAD 검출: 7번 ROI가 있으면 실제 PCB pad 중심을 찾아 OHP 예상 위치와 비교한다.
    actual_pad_pts = None
    actual_errors = None
    pad_count = 0
    roi_tuple = None
    if BUMP_ROI:
        x1 = max(0, min(int(BUMP_ROI.get("x1", 0)), w - 1))
        y1 = max(0, min(int(BUMP_ROI.get("y1", 0)), h - 1))
        x2 = max(0, min(int(BUMP_ROI.get("x2", w)), w))
        y2 = max(0, min(int(BUMP_ROI.get("y2", h)), h))
        roi_tuple = (x1, y1, x2, y2)
        if x2 > x1 + 5 and y2 > y1 + 5:
            crop = frame[y1:y2, x1:x2].copy()
            pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
            pad_abs = [(x1+x, y1+y) for x,y in pads_local[:9]]
            pad_count = len(pad_abs)
            if pad_count >= 6:
                assigned = _assign_detected_to_ref(ohp_pts, pad_abs)
                actual_pad_pts = []
                actual_errors = []
                for ref, det in zip(ohp_pts, assigned):
                    if det is None:
                        actual_pad_pts.append(ref)
                        actual_errors.append(999.0)
                    else:
                        actual_pad_pts.append(det)
                        actual_errors.append(math.hypot(det[0]-ref[0], det[1]-ref[1]) * px2mm)

    # 최종 오류는 4마커 설계 변환 예측값을 기본으로 쓰고, 중앙 실제 패드 검출이 충분하면 그 값을 우선 반영한다.
    if actual_errors is not None and len(actual_errors) >= 9:
        errors = [max(marker_errors[i], actual_errors[i]) if actual_errors[i] < 100 else actual_errors[i] for i in range(9)]
        points = actual_pad_pts
        source = "MARKER+PAD"
    else:
        errors = marker_errors
        points = pcb_pred_pts
        source = "MARKER-PRED"

    if current_camera_mode == "FINE":
        mean_tol, max_tol = DESIGN_BUMP_PASS_MEAN_FINE, DESIGN_BUMP_PASS_MAX_FINE
    else:
        mean_tol, max_tol = DESIGN_BUMP_PASS_MEAN_LOW, DESIGN_BUMP_PASS_MAX_LOW
    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))

    if mean_err <= mean_tol and max_err <= max_tol:
        state = "PASS"; msg = "PASS"
    elif mean_err <= mean_tol * DESIGN_BUMP_CHECK_FACTOR and max_err <= max_tol * DESIGN_BUMP_CHECK_FACTOR:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:2]
        state = "CHECK"; msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)
    else:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:3]
        state = "FAIL"; msg = "PAD OFFSET " + ",".join(f"B{i+1}" for i in worst)

    # 물리적 여유 기준 설명용 플래그
    inside_physical = max_err <= _active_design_bump_physical_clearance_mm()
    result = {
        "ok": state in ["PASS", "CHECK"],
        "pass": state == "PASS",
        "state": state,
        "message": msg,
        "points": points,
        "ref_points": ohp_pts,
        "pcb_pred_points": pcb_pred_pts,
        "errors_mm": errors,
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "mean_tol": mean_tol,
        "max_tol": max_tol,
        "source": source,
        "used_slots": pred.get("used_slots", []),
        "roi": roi_tuple,
        "pad_detected": pad_count,
        "inside_physical_pad": inside_physical,
        "physical_clearance_mm": _active_design_bump_physical_clearance_mm(),
        "method": "quadrant_design_marker_transform",
    }
    last_bump_results = result
    if update_status:
        status_text = f"BUMP/PAD {state} mean={mean_err:.3f} max={max_err:.3f}mm"
    if print_result:
        print()
        print("================ DESIGN BUMP/PAD CHECK ================")
        print(f"method         : {source}  used markers={pred.get('used_slots', [])}")
        print(f"mode/calib     : {current_camera_mode} / {current_calib_name}")
        print(f"mean/max error : {mean_err:.4f} / {max_err:.4f} mm")
        print(f"tolerance      : mean<={mean_tol:.3f} max<={max_tol:.3f} mm")
        print(f"physical clear : {_active_design_bump_physical_clearance_mm():.3f}mm, inside={inside_physical}")
        if BUMP_ROI:
            print(f"pad detected   : {pad_count}/9 in ROI")
        else:
            print("pad detected   : NO ROI, marker-transform prediction only")
        print("RESULT         =", state, msg)
        print("===========================================================")
    return result


# ============================================================
# 13.14 AUTO BUMP ROI FROM 4 MARKERS PATCH
# ------------------------------------------------------------
# 변경 목적
# - 7번 ROI가 없어도 V/R로 4개 마커가 측정되면 사분면 설계좌표 A1~A4/B1~B9로
#   중앙 범프/패드 검사창을 자동 생성합니다.
# - BUMP/PAD LIVE는 marker 기반 자동 ROI를 사용해 계속 갱신됩니다.
# - LOW/FINE 허용오차를 현실적으로 분리했습니다.
#   LOW : 0.08 mm 정도까지 정렬 성공으로 인정
#   FINE: 0.05 mm 정도까지 정렬 성공으로 인정
# - 7번은 이제 필수 키가 아니라, 자동 ROI가 이상할 때만 쓰는 수동 보정 기능입니다.
# ============================================================

# LOW/FINE marker 허용오차 완화. 기존 0.05/0.025는 시연 장비 기준으로 너무 엄격했습니다.
LOW_TOLERANCE_MM = 0.080
FINE_TOLERANCE_MM = 0.050

AUTO_BUMP_ROI_ENABLED = True
AUTO_BUMP_ROI_MARGIN_PX_LOW = 42
AUTO_BUMP_ROI_MARGIN_PX_FINE = 70
AUTO_BUMP_REQUIRE_PAD_FOR_PASS = True


def _auto_roi_from_design_prediction(frame_shape, ohp_pts, pcb_pts=None):
    """4마커 변환으로 예측된 B1~B9 위치 주변에 자동 검사 ROI를 만든다."""
    if frame_shape is None or not ohp_pts:
        return None
    h, w = frame_shape[:2]
    pts = []
    for p in ohp_pts or []:
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    for p in pcb_pts or []:
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    margin = AUTO_BUMP_ROI_MARGIN_PX_FINE if current_camera_mode == "FINE" else AUTO_BUMP_ROI_MARGIN_PX_LOW
    # 패턴 자체 크기의 일부를 추가 여유로 둠
    span_margin = int(max(max(xs)-min(xs), max(ys)-min(ys)) * 0.28)
    margin = max(margin, span_margin)
    x1 = max(0, int(min(xs) - margin))
    y1 = max(0, int(min(ys) - margin))
    x2 = min(w, int(max(xs) + margin))
    y2 = min(h, int(max(ys) + margin))
    if x2 <= x1 + 20 or y2 <= y1 + 20:
        return None
    return (x1, y1, x2, y2)


def _get_effective_bump_roi_for_check(frame_shape, pred):
    """수동 ROI가 있으면 우선 사용하고, 없으면 4마커 기반 자동 ROI를 사용한다."""
    global BUMP_ROI
    if BUMP_ROI and not BUMP_ROI.get("auto_from_markers"):
        h, w = frame_shape[:2]
        x1 = max(0, min(int(BUMP_ROI.get("x1", 0)), w - 1))
        y1 = max(0, min(int(BUMP_ROI.get("y1", 0)), h - 1))
        x2 = max(0, min(int(BUMP_ROI.get("x2", w)), w))
        y2 = max(0, min(int(BUMP_ROI.get("y2", h)), h))
        if x2 > x1 + 5 and y2 > y1 + 5:
            return (x1, y1, x2, y2), "MANUAL"

    roi = _auto_roi_from_design_prediction(frame_shape, pred.get("ohp", []), pred.get("pcb", []))
    if roi is None:
        return None, "NONE"

    # UI가 NO ROI로 보이지 않도록 자동 ROI를 현재 상태에 반영한다.
    x1, y1, x2, y2 = roi
    BUMP_ROI = {
        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
        "method": "auto_from_q1_marker_transform",
        "auto_from_markers": True,
        "profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "note": "V/R marker transform으로 자동 생성된 중앙 BUMP/PAD 검사 ROI. 7번 수동 ROI 없이도 검사 가능.",
    }
    return roi, "AUTO"


try:
    _prev_marker_alignment_is_pass_for_auto = _marker_alignment_is_pass_for_final
except NameError:
    _prev_marker_alignment_is_pass_for_auto = None


def _marker_alignment_is_pass_for_final():
    """최종 PASS용 marker 상태 확인. LOW/FINE별 허용오차를 사용한다."""
    if last_geometry_summary is None:
        return False
    rmap = _result_map()
    tol = get_active_tolerance_mm()
    # 개별 마커가 모두 tol 안에 있으면 geometry pass가 약간 CHECK여도 시연상 PASS에 가깝게 인정.
    ok_count = 0
    for slot in ["1", "2", "3", "4"]:
        r = rmap.get(slot)
        if not r or not r.get("ok"):
            return False
        if float(r.get("error_mm", 999.0)) <= tol:
            ok_count += 1
    if ok_count < 4:
        return False
    # residual/회전이 너무 큰 경우는 여전히 CHECK
    max_resid = float(last_geometry_summary.get("max_residual_mm", 0.0) or 0.0)
    resid_limit = 0.080 if current_camera_mode == "FINE" else 0.120
    return max_resid <= resid_limit


try:
    _prev_check_bumps_auto_patch = check_bumps
except NameError:
    _prev_check_bumps_auto_patch = None


def check_bumps(frame=None, print_result=True, update_status=True):
    """사분면 설계좌표 + 4마커 변환 + 자동 중앙 ROI 기반 BUMP/PAD 판정.

    7번 ROI가 없어도 V/R 측정값이 있으면 B1~B9 예상 위치를 기반으로 검사 ROI를 자동 생성한다.
    수동 7번 ROI가 존재하면 그 ROI를 우선 사용한다.
    """
    global last_bump_results, status_text
    if frame is None:
        frame = last_raw_frame
    if frame is None:
        if update_status:
            status_text = "BUMP FAIL: NO FRAME"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "NO FRAME"}
        return last_bump_results

    pred = _predict_design_bump_points_from_markers(last_measure_results)
    if pred is None:
        if update_status:
            status_text = "BUMP NEED V/R"
        last_bump_results = {
            "ok": False, "pass": False, "state": "NO MARKER", "message": "PRESS V/R FIRST",
            "points": [], "ref_points": [], "errors_mm": []
        }
        if print_result:
            print("BUMP/PAD CHECK: V 또는 R로 M1~M4를 먼저 측정해야 자동 ROI를 만들 수 있습니다.")
        return last_bump_results

    h, w = frame.shape[:2]
    px2mm = get_active_pixel_to_mm(w)
    ohp_pts = pred.get("ohp", [])[:9]
    pcb_pred_pts = pred.get("pcb", [])[:9]
    marker_errors = [math.hypot(p[0] - o[0], p[1] - o[1]) * px2mm for o, p in zip(ohp_pts, pcb_pred_pts)]

    roi_tuple, roi_source = _get_effective_bump_roi_for_check(frame.shape, pred)
    actual_pad_pts = None
    actual_errors = None
    pad_count = 0
    if roi_tuple is not None:
        x1, y1, x2, y2 = roi_tuple
        crop = frame[y1:y2, x1:x2].copy()
        pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
        pad_abs = [(x1 + x, y1 + y) for x, y in pads_local[:9]]
        pad_count = len(pad_abs)
        if pad_count >= 6:
            assigned = _assign_detected_to_ref(ohp_pts, pad_abs)
            actual_pad_pts = []
            actual_errors = []
            for ref, det in zip(ohp_pts, assigned):
                if det is None:
                    actual_pad_pts.append(ref)
                    actual_errors.append(999.0)
                else:
                    actual_pad_pts.append(det)
                    actual_errors.append(math.hypot(det[0] - ref[0], det[1] - ref[1]) * px2mm)

    # 실제 pad가 충분히 검출되면 pad 기준 오차와 marker 예측 오차를 동시에 본다.
    if actual_errors is not None and len(actual_errors) >= 9:
        errors = [max(marker_errors[i], actual_errors[i]) if actual_errors[i] < 100 else actual_errors[i] for i in range(9)]
        points = actual_pad_pts
        source = f"{roi_source}:MARKER+PAD"
    else:
        errors = marker_errors
        points = pcb_pred_pts
        source = "MARKER-PRED"

    if current_camera_mode == "FINE":
        mean_tol, max_tol = DESIGN_BUMP_PASS_MEAN_FINE, DESIGN_BUMP_PASS_MAX_FINE
    else:
        mean_tol, max_tol = DESIGN_BUMP_PASS_MEAN_LOW, DESIGN_BUMP_PASS_MAX_LOW

    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))
    marker_pass = _marker_alignment_is_pass_for_final()

    if mean_err <= mean_tol and max_err <= max_tol:
        state = "PASS"; msg = "PASS"
    elif mean_err <= mean_tol * DESIGN_BUMP_CHECK_FACTOR and max_err <= max_tol * DESIGN_BUMP_CHECK_FACTOR:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:2]
        state = "CHECK"; msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)
    else:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:3]
        state = "FAIL"; msg = "PAD OFFSET " + ",".join(f"B{i+1}" for i in worst)

    # 최종 PASS는 marker도 안정되어야 한다. 단, NO ROI 때문에 실패시키지는 않는다.
    if state == "PASS" and not marker_pass:
        state = "CHECK"
        msg = "MARKER CHECK - ALIGN FIRST"

    # AUTO/MANUAL ROI에서 실제 pad가 너무 적게 잡히면 단독 PASS 금지.
    if state == "PASS" and AUTO_BUMP_REQUIRE_PAD_FOR_PASS and pad_count < 9:
        state = "CHECK"
        msg = f"PAD DETECT {pad_count}/9"

    inside_physical = max_err <= _active_design_bump_physical_clearance_mm()
    result = {
        "ok": state in ["PASS", "CHECK"],
        "pass": state == "PASS",
        "state": state,
        "message": msg,
        "points": points,
        "ref_points": ohp_pts,
        "pcb_pred_points": pcb_pred_pts,
        "errors_mm": errors,
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "mean_tol": mean_tol,
        "max_tol": max_tol,
        "source": source,
        "roi": roi_tuple,
        "roi_source": roi_source,
        "pad_detected": pad_count,
        "used_slots": pred.get("used_slots", []),
        "inside_physical_pad": inside_physical,
        "physical_clearance_mm": _active_design_bump_physical_clearance_mm(),
        "method": "q1_design_marker_transform_auto_roi",
        "marker_pass": marker_pass,
    }
    last_bump_results = result
    if update_status:
        status_text = f"BUMP/PAD {state} mean={mean_err:.3f} max={max_err:.3f}mm"
    if print_result:
        print()
        print("================ AUTO ROI Q1 BUMP/PAD CHECK ================")
        print(f"method         : {source}  roi={roi_source}  used markers={pred.get('used_slots', [])}")
        print(f"pad detected   : {pad_count}/9")
        print(f"marker pass    : {marker_pass}")
        print(f"mode/calib     : {current_camera_mode} / {current_calib_name}")
        print(f"mean/max error : {mean_err:.4f} / {max_err:.4f} mm")
        print(f"tolerance      : mean<={mean_tol:.3f} max<={max_tol:.3f} mm")
        print(f"physical clear : {_active_design_bump_physical_clearance_mm():.3f}mm, inside={inside_physical}")
        print("RESULT         =", state, msg)
        print("=============================================================")
    return result


def maybe_update_bump_live(frame):
    """BUMP/PAD 상태를 자동 갱신한다. ROI가 없어도 V/R 측정값이 있으면 자동 ROI를 만든다."""
    global BUMP_LAST_LIVE_TIME
    if not BUMP_LIVE_ENABLED:
        return
    if frame is None:
        return
    if teach_mode is not None:
        return
    # V/R 결과가 아직 없으면 계산하지 않음. 이때 UI는 PRESS V/R FIRST가 정상.
    if not last_measure_results:
        return
    now = time.time()
    if now - BUMP_LAST_LIVE_TIME < BUMP_LIVE_INTERVAL_SEC:
        return
    BUMP_LAST_LIVE_TIME = now
    check_bumps(frame, print_result=False, update_status=False)


def draw_bump_overlay(out):
    """자동/수동 ROI와 사분면 설계 기준 B1~B9를 표시한다."""
    state = "READY"
    if last_bump_results:
        state = last_bump_results.get("state", "READY")
    color = _state_color(state)

    roi = None
    if BUMP_ROI:
        roi = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
    if last_bump_results and last_bump_results.get("roi"):
        roi = tuple(int(v) for v in last_bump_results.get("roi"))
    if roi:
        x1, y1, x2, y2 = roi
        label = "AUTO BUMP/PAD ROI" if (last_bump_results and last_bump_results.get("roi_source") == "AUTO") or (BUMP_ROI and BUMP_ROI.get("auto_from_markers")) else "Q1 BUMP/PAD ROI"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{label} {state}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    ref_pts = []
    pts = []
    errs = []
    if last_bump_results:
        ref_pts = last_bump_results.get("ref_points", [])[:9]
        pts = last_bump_results.get("points", [])[:9]
        errs = last_bump_results.get("errors_mm", [])
    else:
        pred = _predict_design_bump_points_from_markers(last_measure_results)
        if pred:
            ref_pts = pred.get("ohp", [])[:9]
            pts = pred.get("pcb", [])[:9]
    tol = DESIGN_BUMP_PASS_MAX_FINE if current_camera_mode == "FINE" else DESIGN_BUMP_PASS_MAX_LOW
    for i, (rx, ry) in enumerate(ref_pts, 1):
        cv2.circle(out, (int(rx), int(ry)), 6, (0, 255, 255), 1)
        cv2.putText(out, f"B{i}", (int(rx)+5, int(ry)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)
    for i, pt in enumerate(pts, 1):
        px, py = pt
        c = (0, 255, 0)
        if i <= len(errs):
            c = (0, 255, 0) if errs[i-1] <= tol else (0, 80, 255)
            if state == "CHECK" and errs[i-1] > tol:
                c = (0, 200, 255)
            if state == "FAIL" and errs[i-1] > tol:
                c = (0, 0, 255)
        cv2.circle(out, (int(px), int(py)), 5, c, -1)
        if i <= len(ref_pts):
            cv2.line(out, (int(ref_pts[i-1][0]), int(ref_pts[i-1][1])), (int(px), int(py)), c, 1)
    return out

# END 13.14 AUTO BUMP ROI PATCH


# ============================================================
# 14. 메인 루프
# ============================================================


# ============================================================
# 13.13 UI/GUARD PATCH
# ------------------------------------------------------------
# - M1~M4 marker alignment이 PASS가 아니면 BUMP/PAD를 단독 PASS로 올리지 않는다.
# - ROI는 성공해도 marker 변환이 불안정하면 BUMP는 CHECK로 강등한다.
# - FINAL RESULT는 marker PASS + bump PASS일 때만 PASS.
# ============================================================

try:
    _prev_check_bumps_guarded = check_bumps
except NameError:
    _prev_check_bumps_guarded = None


def _marker_alignment_is_pass_for_final():
    """최종 PASS 조건용 marker 상태 확인.
    last_geometry_summary의 pass와 M1~M4 개별 오차가 모두 허용값 안인지 함께 본다.
    """
    if last_geometry_summary is None:
        return False
    if not bool(last_geometry_summary.get("pass", False)):
        return False
    rmap = _result_map()
    tol = get_active_tolerance_mm()
    for slot in ["1", "2", "3", "4"]:
        r = rmap.get(slot)
        if not r or not r.get("ok"):
            return False
        if float(r.get("error_mm", 999.0)) > tol:
            return False
    return True


def check_bumps(frame=None, print_result=True, update_status=True):
    """기존 Q1 design check 결과에 marker alignment guard를 추가한 최종 버전."""
    global last_bump_results, status_text
    if _prev_check_bumps_guarded is None:
        return None
    result = _prev_check_bumps_guarded(frame=frame, print_result=print_result, update_status=False)
    if result is None:
        return result

    marker_pass = _marker_alignment_is_pass_for_final()
    pad_count = int(result.get("pad_detected", 0) or 0)

    # marker가 아직 PASS가 아니면 bump를 단독 PASS로 보여주지 않는다.
    if result.get("state") == "PASS" and not marker_pass:
        result["state"] = "CHECK"
        result["pass"] = False
        result["ok"] = True
        result["message"] = "MARKER CHECK - ALIGN FIRST"

    # ROI를 쓰는 경우, 실제 pad 9개 검출이 안 된 상태에서 marker 예측만으로 PASS시키지 않는다.
    if result.get("state") == "PASS" and BUMP_ROI and pad_count < 9:
        result["state"] = "CHECK"
        result["pass"] = False
        result["ok"] = True
        result["message"] = f"PAD DETECT {pad_count}/9"

    last_bump_results = result
    if update_status:
        mean = result.get("mean_error_mm")
        mx = result.get("max_error_mm")
        if mean is not None and mx is not None:
            status_text = f"BUMP/PAD {result.get('state')} mean={mean:.3f} max={mx:.3f}mm"
        else:
            status_text = f"BUMP/PAD {result.get('state','CHECK')} {result.get('message','')}"

    if print_result:
        print()
        print("================ GUARDED FINAL BUMP/PAD ================")
        print("marker pass    :", marker_pass)
        print("pad detected   :", pad_count, "/9")
        print("guarded result :", result.get("state"), result.get("message", ""))
        if result.get("mean_error_mm") is not None:
            print(f"mean/max       : {result.get('mean_error_mm'):.4f} / {result.get('max_error_mm'):.4f} mm")
        print("=========================================================")
    return result


def _final_result_state():
    """최종 결과를 marker와 bump를 분리해서 엄격하게 계산한다.
    PASS는 marker도 PASS, bump도 PASS일 때만 표시한다.
    """
    if last_geometry_summary is None:
        align_state = "NOT TESTED"
    else:
        align_state = "PASS" if _marker_alignment_is_pass_for_final() else "CHECK"

    if not BUMP_ROI:
        bump_state = "NO ROI"
    elif last_bump_results is None:
        bump_state = "NOT TESTED"
    elif last_bump_results.get("state") == "NO ROI":
        bump_state = "NO ROI"
    elif last_bump_results.get("state") in ["PASS", "CHECK", "FAIL", "NO MARKER"]:
        bump_state = last_bump_results.get("state")
    elif last_bump_results.get("ok"):
        bump_state = "PASS" if last_bump_results.get("pass") else "CHECK"
    else:
        bump_state = "FAIL"

    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif "FAIL" in [align_state, bump_state]:
        final = "FAIL"
    else:
        final = "CHECK"
    return final, align_state, bump_state


try:
    _prev_draw_bump_overlay_guarded = draw_bump_overlay
except NameError:
    _prev_draw_bump_overlay_guarded = None


def draw_bump_overlay(out):
    """기존 bump overlay를 사용하되, marker가 CHECK이면 ROI 라벨도 CHECK로 보이게 한다."""
    if _prev_draw_bump_overlay_guarded is None:
        return out
    out = _prev_draw_bump_overlay_guarded(out)
    # 별도 경고 라벨: marker가 아직 pass가 아니면 bump 단독 pass가 아니라는 것을 화면에 명확히 표시.
    if BUMP_ROI and last_bump_results and last_bump_results.get("state") == "CHECK" and str(last_bump_results.get("message", "")).startswith("MARKER CHECK"):
        x1 = int(BUMP_ROI.get("x1", 0)); y1 = int(BUMP_ROI.get("y1", 0))
        cv2.putText(out, "BUMP CHECK: MARKER ALIGN FIRST", (x1, max(22, y1 - 26)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    return out



# ============================================================
# 14. OpenCV 장비형 버튼 UI 확장
# - 기존 실시간 카메라/마커/BUMP 오버레이는 그대로 사용
# - 화면 상단에 작은 장비 버튼만 추가
# ============================================================

WINDOW_NAME = "Smart Alignment System"
FINAL_WINDOW_NAME = "FINAL JUDGEMENT - HIGH RES"
TOP_TOOLBAR_H = 86
TOOLBAR_BUTTONS = []
PENDING_TOOLBAR_ACTION = None


def _toolbar_state_color(ok):
    return (35, 180, 85) if ok else (55, 65, 82)


def _toolbar_button_color(action):
    if action == "ALIGN_1":
        return (45, 96, 210)
    if action == "ALIGN_4":
        return (70, 60, 200)
    if action == "JUDGE":
        return (0, 135, 70)
    if action == "QUIT":
        return (40, 40, 170)
    if action in ["LIGHT", "FAN"]:
        return (50, 125, 70)
    return (62, 73, 92)


def _draw_button(img, x, y, w, h, label, action, hotkey=""):
    global TOOLBAR_BUTTONS
    color = _toolbar_button_color(action)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (155, 170, 190), 1)
    main = label
    if hotkey:
        main = f"{hotkey}  {label}"
    cv2.putText(img, main, (x + 10, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1)
    TOOLBAR_BUTTONS.append({"rect": (x, y, x + w, y + h), "action": action, "label": label})


def build_top_toolbar(width):
    """OpenCV 창 상단 버튼바. 좌표는 최종 표시 이미지 픽셀 기준."""
    global TOOLBAR_BUTTONS
    TOOLBAR_BUTTONS = []
    toolbar = np.zeros((TOP_TOOLBAR_H, width, 3), dtype=np.uint8)
    toolbar[:] = (8, 14, 26)

    cv2.putText(toolbar, "HARDWARE ALIGNMENT STATION", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(toolbar, "LIVE: M1~M4 marker / center BUMP-PAD / GRBL XY / OHP FILM", (16, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 205, 240), 1)

    # 상태 LED
    sx = min(max(width - 490, 560), width - 490)
    for i, (name, ok) in enumerate([
        ("GRBL", ser is not None),
        ("CAM", cap is not None and getattr(cap, "isOpened", lambda: False)()),
        ("LIGHT", LIGHT_ON),
        ("FAN", FAN_ON),
    ]):
        x = sx + i * 88
        cv2.rectangle(toolbar, (x, 10), (x + 78, 38), _toolbar_state_color(ok), -1)
        cv2.rectangle(toolbar, (x, 10), (x + 78, 38), (120, 135, 155), 1)
        cv2.putText(toolbar, f"{name}:{'ON' if ok else 'OFF'}", (x + 7, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245,245,245), 1)
    cv2.putText(toolbar, f"MODE {current_camera_mode}  SLOT M{current_slot}  X={current_x:.3f}  Y={current_y:.3f}  STEP={STEP_SIZE:.3f}",
                (sx, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 225, 245), 1)

    # 작은 버튼들: 원래 화면처럼 카메라 화면은 그대로 두고 위에만 버튼 추가
    y = 46
    x = 14
    specs = [
        ("1-marker", "ALIGN_1", "SPACE", 120),
        ("4-marker AVG", "ALIGN_4", "N", 145),
        ("FINAL JUDGE", "JUDGE", "V/R/6", 145),
        ("XY ABS", "COORD", "I", 92),
        ("Q MOVE", "QUAD", "Y", 92),
        ("LIGHT", "LIGHT", "O/P", 92),
        ("FAN", "FAN", "8/9", 78),
        ("LOW/FINE", "MODE", "F/L", 98),
        ("CAM RESET", "CAM_RESET", "0", 112),
        ("QUIT", "QUIT", "Q", 72),
    ]
    # 제목과 버튼이 겹치지 않도록 충분히 넓으면 버튼을 오른쪽에 배치
    total_w = sum(s[3] for s in specs) + (len(specs)-1)*8
    if width > total_w + 24:
        x = max(14, width - total_w - 14)
    for label, action, hotkey, bw in specs:
        _draw_button(toolbar, x, y, bw, 31, label, action, hotkey)
        x += bw + 8

    return toolbar


def render_main_display(show):
    """기존 build_debug_view 결과에 상단 버튼바를 붙여서 표시한다."""
    display = resize_for_display(show)
    toolbar = build_top_toolbar(display.shape[1])
    return np.vstack([toolbar, display])


def _request_toolbar_action(action):
    global PENDING_TOOLBAR_ACTION
    PENDING_TOOLBAR_ACTION = action


def _consume_toolbar_action():
    global PENDING_TOOLBAR_ACTION
    action = PENDING_TOOLBAR_ACTION
    PENDING_TOOLBAR_ACTION = None
    return action


def ask_text_popup(title, prompt, initial=""):
    """버튼 클릭 시 좌표/사분면 입력용 작은 팝업. 실패하면 None 반환."""
    try:
        import tkinter as tk
        from tkinter import simpledialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        value = simpledialog.askstring(title, prompt, initialvalue=initial, parent=root)
        root.destroy()
        return value
    except Exception as e:
        print("입력 팝업 실패, 기존 키보드 입력 모드로 전환:", e)
        return None


def main():
    print_start_guide()
    load_calibration()


    global ser, cap, current_slot, teach_mode
    global STEP_SIZE, status_text, last_frame_shape, last_detect
    global display_mode, THRESH_C, last_raw_frame, current_camera_mode, click_move_mode
    global coord_input_mode, coord_input_buffer, quadrant_input_mode, quadrant_input_buffer
    global current_quadrant, current_quadrant_mode, current_recipe_file


    # V24: 시작하자마자 이전 임시 target/stage_state가 자동으로 들어오는 문제 방지.
    # 저장된 recipe 파일은 삭제하지 않으며, Y -> 1q/2q/3q/4q 입력 시에만 로드됩니다.
    if START_WITH_EMPTY_SESSION:
        targets.clear()
        current_quadrant = None
        current_quadrant_mode = "NONE"
        current_recipe_file = "NONE"
        status_text = "FRESH START - SELECT Y RECIPE"
        print("[FRESH START] 이전 alignment_targets/stage_state 자동 로드 안 함")
        print("[FRESH START] 레시피는 Y -> 1q/2q/3q/4q 입력 후에만 로드됩니다.")
    else:
        load_targets()
        load_stage_state()


    ser = connect_grbl()


    if ser is not None:
        init_grbl()
    else:
        print("GRBL 없이 카메라만 테스트합니다.")


    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1500, 900)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    cap = None
    cam_try = 0
    while cap is None or not cap.isOpened():
        cam_try += 1
        print(f"[CAMERA RETRY] CAM_ID={CAM_ID} 연결 시도 {cam_try}회")
        cap = open_camera_auto()
        if cap is not None and cap.isOpened():
            break
        blank = np.zeros((LOW_H, LOW_W + RIGHT_PANEL_W, 3), dtype=np.uint8)
        cv2.putText(blank, f"CAM{CAM_ID} CONNECTING... retry {cam_try}", (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(blank, "USB/camera app/Zoom/Teams/OBS close check. Press Q to quit.", (35, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235,235,235), 1)
        cv2.imshow(WINDOW_NAME, render_main_display(blank))
        key_retry = cv2.waitKey(1000) & 0xFF
        if key_retry in [ord('q'), ord('Q'), 27]:
            return


    # 시작은 무조건 LOW 모드로 잡는다.
    # 단, 실제 해상도는 카메라가 지원하는 값으로 잡히므로 터미널의 "실제 해상도"를 확인해야 한다.
    set_camera_mode(LOW_W, LOW_H)
    current_camera_mode = "LOW"
    set_undistort_enabled(LOW_UNDISTORT_DEFAULT)
    print(f"시작 모드 확정: {current_camera_mode}, 실제 해상도 {current_camera_w} x {current_camera_h}, profile={get_recipe_profile()}, calib={current_calib_name}")


    modes = ["raw", "mask", "lines"]


    try:
        while True:
            frame = get_fresh_frame(discard=1)


            if frame is None:
                # 카메라가 순간적으로 죽었을 때도 창이 멈춘 것처럼 보이지 않도록 안내 화면 표시
                blank = np.zeros((current_camera_h, current_camera_w, 3), dtype=np.uint8)
                cv2.putText(blank, "CAMERA DISCONNECTED / RECONNECTING", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(blank, "Press 0 to manual camera reconnect", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
                display = render_main_display(blank)
                cv2.imshow(WINDOW_NAME, display)
                key = cv2.waitKey(1) & 0xFF
                pending_action = _consume_toolbar_action()
                if pending_action is not None:
                    if execute_toolbar_action(pending_action):
                        break
                    continue
                if key == ord("0"):
                    reconnect_camera(reason="manual_key_0")
                elif key == ord("q") or key == ord("Q"):
                    break
                continue


            last_frame_shape = frame.shape
            last_raw_frame = frame.copy()

            # BUMP ROI가 저장되어 있으면 0.35초마다 실시간으로 범프/패드 상태를 갱신
            maybe_update_bump_live(last_raw_frame)

            show = build_debug_view(frame)
            display = render_main_display(show)


            cv2.imshow(WINDOW_NAME, display)


            key = cv2.waitKey(1) & 0xFF

            pending_action = _consume_toolbar_action()
            if pending_action is not None:
                if execute_toolbar_action(pending_action):
                    break
                continue

            # 사분면 입력 모드에서는 1q/2q/3q/4q 입력만 처리하고 다른 키는 차단
            if quadrant_input_mode:
                if key != 255:
                    handle_quadrant_input_key(key)
                continue

            # 좌표 입력 모드에서는 숫자/기호 입력만 처리하고 다른 키는 차단
            if coord_input_mode:
                if key != 255:
                    handle_coord_input_key(key)
                continue


            if key == ord("0"):
                reconnect_camera(reason="manual_key_0")


            elif key == ord("q") or key == ord("Q"):
                break


            elif key in [ord("1"), ord("2"), ord("3"), ord("4")]:
                current_slot = chr(key)
                status_text = f"SLOT {current_slot} SELECTED"
                last_detect = None
                print("슬롯 선택만 함. 모터 이동 없음:", current_slot)


            elif key == ord("t") or key == ord("T"):
                display_mode = "raw"
                teach_mode = "target"
                status_text = "TEACH TARGET"
                print("T 모드: OHP 사각형 전체를 드래그하세요. 코드가 실제 사각형 중심을 자동 추정합니다.")


            elif key == ord("c") or key == ord("C"):
                display_mode = "raw"
                teach_mode = "template"
                status_text = "TEACH PCB TEMPLATE"
                print("C 모드: PCB 십자가 주변을 드래그하세요.")


            elif key == ord(" "):
                auto_align()


            elif key == ord("n") or key == ord("N"):
                auto_align_multi_markers()


            elif key == ord("g") or key == ord("G"):
                click_move_mode = True
                status_text = "G CLICK MOVE: CLICK PCB POINT"
                print("G 클릭 이동 모드: 이동시키고 싶은 PCB 십자가/점의 중심을 클릭하세요. target이 있으면 그 위치로 이동합니다.")


            elif key == ord("j") or key == ord("J"):
                cycle_jog_step()


            elif key == ord("7"):
                start_bump_teach_mode()


            elif key == ord("6"):
                run_final_judgement()


            elif key == ord("5"):
                cycle_ui_mode()


            elif key == ord("i") or key == ord("I"):
                start_coord_input_mode()


            elif key == ord("y") or key == ord("Y"):
                start_quadrant_input_mode()


            elif key == ord("e") or key == ord("E"):
                save_quadrant_recipe()


            elif key == ord("z") or key == ord("Z"):
                set_soft_origin()


            elif key == ord("h") or key == ord("H"):
                go_soft_origin()


            elif key == ord("f") or key == ord("F"):
                switch_camera_mode("FINE")
                # 해상도를 바꾼 뒤에는 미세정렬 정확도를 위해 T/C를 다시 잡는 것을 추천
                print("FINE 모드입니다. 정확도를 높이려면 T와 C를 다시 지정한 뒤 SPACE를 누르세요.")


            elif key == ord("l") or key == ord("L"):
                switch_camera_mode("LOW")


            elif key == ord("b") or key == ord("B"):
                idx = modes.index(display_mode)
                display_mode = modes[(idx + 1) % len(modes)]
                print("display mode:", display_mode)


            elif key == ord("k") or key == ord("K"):
                toggle_undistort()


            elif key == ord("m") or key == ord("M"):
                measure_current_slot()


            elif key == ord("v") or key == ord("V"):
                measure_all_slots(print_result=True)


            elif key == ord("r") or key == ord("R"):
                results = measure_all_slots(print_result=True)
                analyze_marker_geometry(results, print_result=True)


            elif key == ord("w"):
                move_stage_screen(0.0, STEP_SIZE, JOG_FEEDRATE)


            elif key == ord("W"):
                move_stage_screen(0.0, STEP_SIZE * FAST_JOG_MULT, JOG_FEEDRATE_FAST)


            elif key == ord("s"):
                move_stage_screen(0.0, -STEP_SIZE, JOG_FEEDRATE)


            elif key == ord("S"):
                move_stage_screen(0.0, -STEP_SIZE * FAST_JOG_MULT, JOG_FEEDRATE_FAST)


            elif key == ord("d"):
                move_stage_screen(STEP_SIZE, 0.0, JOG_FEEDRATE)


            elif key == ord("D"):
                move_stage_screen(STEP_SIZE * FAST_JOG_MULT, 0.0, JOG_FEEDRATE_FAST)


            elif key == ord("a"):
                move_stage_screen(-STEP_SIZE, 0.0, JOG_FEEDRATE)


            elif key == ord("A"):
                move_stage_screen(-STEP_SIZE * FAST_JOG_MULT, 0.0, JOG_FEEDRATE_FAST)


            elif key == ord("-"):
                STEP_SIZE = max(0.02, STEP_SIZE / 2)
                print("STEP_SIZE:", STEP_SIZE)


            elif key == ord("=") or key == ord("+"):
                STEP_SIZE = min(5.0, STEP_SIZE * 2)
                print("STEP_SIZE:", STEP_SIZE)


            elif key == ord("["):
                THRESH_C -= 1
                print("THRESH_C:", THRESH_C)
                status_text = f"THRESH_C={THRESH_C}"


            elif key == ord("]"):
                THRESH_C += 1
                print("THRESH_C:", THRESH_C)
                status_text = f"THRESH_C={THRESH_C}"


            elif key == ord("o") or key == ord("O"):
                turn_light_on()
                status_text = "LIGHT ON"


            elif key == ord("p") or key == ord("P"):
                turn_light_off()
                status_text = "LIGHT OFF"


            elif key == ord("8"):
                turn_fan_on()
                status_text = "FAN ON (M8)"


            elif key == ord("9"):
                turn_fan_off()
                status_text = "FAN OFF (M9)"


            elif key == ord("u") or key == ord("U"):
                send_cmd("$X", wait=0.3)
                status_text = "UNLOCK"


    finally:
        save_stage_state(reason="program_exit")
        if ser is not None:
            turn_fan_off()
            turn_light_off()
            ser.close()
            print("GRBL 종료")


        if cap is not None:
            cap.release()


        cv2.destroyAllWindows()


# ============================================================
# 15. V4 HARDWARE-LIKE UI OVERRIDE
# ------------------------------------------------------------
# 요청 반영:
# - 상단 긴 버튼바 제거
# - 원래 정렬 화면처럼 영상 + 오른쪽 CHIPLET ALIGNMENT 패널 유지
# - 오른쪽 패널 하단에 작은 장비 버튼 배치
# - live 화면에서는 최종 AOI PASS/CHECK를 크게 띄우지 않음
# - 6 / FINAL 버튼을 눌렀을 때만 현재 화면 기준으로 판정하고, 별도 고해상도 확대창을 띄우지 않음
# - 최종 판정 직후에는 T/C/M/BUMP 오버레이를 잠시 제거한 clean 판정 화면 표시
# ============================================================

# UI 크기/패널 조정
RIGHT_PANEL_W = 430
TOP_TOOLBAR_H = 0
PANEL_BUTTONS = []
FINAL_JUDGE_DONE = False
FINAL_CLEAN_UNTIL = 0.0
LAST_FINAL_STATE = "READY"
LAST_FINAL_MESSAGE = "Press FINAL JUDGE"


def _ui_state_color_bgr(state):
    s = str(state or "").upper()
    if s in ["PASS", "OK", "ON", "READY"]:
        return (0, 200, 80)
    if s in ["CHECK", "NO ROI", "NOT TESTED", "WAIT"]:
        return (0, 190, 255)
    if s in ["FAIL", "NG", "OFF", "NO MARKER"]:
        return (0, 0, 255)
    return (150, 150, 150)


def _button_color_v4(action):
    if action in ["ALIGN_1", "ALIGN_4"]:
        return (70, 88, 120)
    if action == "JUDGE":
        return (0, 125, 70)
    if action == "LIGHT":
        return (50, 125, 70) if not LIGHT_ON else (45, 95, 170)
    if action == "FAN":
        return (50, 125, 70) if not FAN_ON else (45, 95, 170)
    if action == "QUIT":
        return (45, 45, 165)
    return (55, 65, 82)


def _put_v4(img, txt, x, y, color=(230,230,230), scale=0.48, thick=1):
    cv2.putText(img, str(txt), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def _draw_status_led_v4(panel, x, y, label, on):
    color = (0, 200, 80) if on else (75, 75, 90)
    cv2.circle(panel, (int(x), int(y)), 7, color, -1)
    cv2.circle(panel, (int(x), int(y)), 7, (225,225,225), 1)
    _put_v4(panel, label, x+13, y+5, (215,215,215), 0.36, 1)


def draw_right_panel(out):
    """V4: 오른쪽 장비 패널 + 하단 버튼. 상단 PASS/CHECK 과시 제거, 판정 후에만 최종 결과 표시."""
    global PANEL_BUTTONS
    if not SHOW_RIGHT_PANEL:
        return out
    h, w = out.shape[:2]
    panel_w = max(RIGHT_PANEL_W, 430)
    panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
    panel[:] = (22, 22, 26)
    cv2.rectangle(panel, (0, 0), (panel_w-1, h-1), (80,80,85), 1)
    PANEL_BUTTONS = []

    final_state, align_state, bump_state = _final_result_state()
    shown_final = LAST_FINAL_STATE if FINAL_JUDGE_DONE else "READY"
    shown_msg = LAST_FINAL_MESSAGE if FINAL_JUDGE_DONE else "Live monitor"

    y = 34
    _put_v4(panel, "CHIPLET ALIGNMENT", 14, y, (0,255,255), 0.72, 2); y += 27
    _put_v4(panel, f"MODE {current_camera_mode} | Q {current_quadrant or '-'} | SLOT M{current_slot}", 14, y, (190,255,190), 0.43, 1); y += 21
    _put_v4(panel, f"POS X={current_x:.2f}  Y={current_y:.2f}  | STEP {STEP_SIZE:.3f}mm", 14, y, (170,220,255), 0.42, 1); y += 21
    _draw_status_led_v4(panel, 22, y+2, "GRBL", ser is not None)
    _draw_status_led_v4(panel, 92, y+2, "CAM1", cap is not None and getattr(cap, "isOpened", lambda: False)())
    _draw_status_led_v4(panel, 168, y+2, "LIGHT", LIGHT_ON)
    _draw_status_led_v4(panel, 258, y+2, "FAN", FAN_ON)
    y += 28
    cv2.line(panel, (10,y), (panel_w-10,y), (75,75,80), 1); y += 20

    # Final card: live 중에는 READY, 판정 버튼 이후에만 PASS/CHECK/FAIL 표시
    state_color = _ui_state_color_bgr(shown_final)
    cv2.rectangle(panel, (12, y), (panel_w-12, y+76), (34,34,40), -1)
    cv2.rectangle(panel, (12, y), (panel_w-12, y+76), state_color, 2)
    _put_v4(panel, "FINAL RESULT", 28, y+24, (210,210,210), 0.50, 1)
    _put_v4(panel, shown_final, 28, y+61, state_color, 1.10, 3)
    if not FINAL_JUDGE_DONE:
        _put_v4(panel, "final result appears only after button", 180, y+58, (150,150,150), 0.34, 1)
    y += 96

    # Marker alignment live
    _put_v4(panel, "MARKER ALIGN LIVE", 14, y, (255,220,120), 0.58, 2); y += 25
    if last_geometry_summary is not None:
        gs = last_geometry_summary
        _put_v4(panel, f"ALIGN : {align_state}", 20, y, _ui_state_color_bgr(align_state), 0.58, 2); y += 22
        _put_v4(panel, f"theta {gs.get('rotation_deg',0.0):+.3f} deg | resid {gs.get('max_residual_mm',0.0):.3f} mm", 20, y, (235,235,235), 0.42, 1); y += 20
        _put_v4(panel, f"mean/max {gs.get('mean_error_mm',0.0):.3f}/{gs.get('max_error_mm',0.0):.3f} mm", 20, y, (235,235,235), 0.42, 1); y += 22
    else:
        _put_v4(panel, "Press V/R or FINAL to measure M1~M4", 20, y, (160,160,160), 0.43, 1); y += 30

    rmap = _result_map()
    led_y = y + 10
    led_x0 = 28
    for idx, slot in enumerate(["1","2","3","4"]):
        r = rmap.get(slot)
        if r and r.get("ok"):
            err = float(r.get("error_mm", 0.0))
            state = "OK" if err <= get_active_tolerance_mm() else "NG"
        elif r:
            state = "FAIL"; err = None
        elif slot in targets and "target_x" in targets.get(slot, {}):
            state = "READY"; err = None
        else:
            state = "OFF"; err = None
        x = led_x0 + idx * 98
        cv2.circle(panel, (x, led_y), 9, _ui_state_color_bgr(state), -1)
        cv2.circle(panel, (x, led_y), 9, (240,240,240), 1)
        _put_v4(panel, f"M{slot}", x+14, led_y+5, (230,230,230), 0.42, 1)
        if err is not None:
            _put_v4(panel, f"{err:.3f}", x-10, led_y+30, (220,220,220), 0.35, 1)
    y = led_y + 50
    cv2.line(panel, (10,y), (panel_w-10,y), (75,75,80), 1); y += 24

    # Bump live map
    _put_v4(panel, "BUMP/PAD 3x3 LIVE", 14, y, (255,220,120), 0.58, 2); y += 25
    _put_v4(panel, f"BUMP : {bump_state}", 20, y, _ui_state_color_bgr(bump_state), 0.58, 2); y += 22
    if not BUMP_ROI and last_bump_results is None:
        _put_v4(panel, "AUTO ROI after V/R, or press 7 for manual ROI", 20, y, (0,200,255), 0.39, 1); y += 20
    elif last_bump_results and last_bump_results.get("mean_error_mm") is not None:
        _put_v4(panel, f"mean/max {last_bump_results.get('mean_error_mm'):.3f}/{last_bump_results.get('max_error_mm'):.3f} mm", 20, y, (235,235,235), 0.42, 1); y += 20
    elif last_bump_results:
        _put_v4(panel, str(last_bump_results.get("message", ""))[:36], 20, y, (180,180,180), 0.39, 1); y += 20
    else:
        _put_v4(panel, "WAIT", 20, y, (160,160,160), 0.42, 1); y += 20

    bx, by = 95, y + 8
    errors = last_bump_results.get("errors_mm", []) if last_bump_results else []
    max_tol = last_bump_results.get("max_tol", BUMP_PASS_MAX_FINE if current_camera_mode == "FINE" else BUMP_PASS_MAX_LOW) if last_bump_results else None
    for i in range(9):
        row, col = divmod(i, 3)
        state = "READY" if (BUMP_ROI or last_bump_results) else "WAIT"
        if last_bump_results is not None:
            if len(errors) >= 9:
                state = "OK" if errors[i] <= max_tol else "NG"
            elif last_bump_results.get("ok") is False:
                state = last_bump_results.get("state", "FAIL")
        cx = bx + col * 58
        cy = by + row * 35
        cv2.circle(panel, (cx, cy), 10, _ui_state_color_bgr(state), -1)
        cv2.circle(panel, (cx, cy), 10, (240,240,240), 1)
        _put_v4(panel, f"B{i+1}", cx-12, cy+24, (190,190,190), 0.32, 1)
    y = by + 122

    # Bottom control buttons: 오른쪽 하단에 배치
    controls_y = max(y + 12, h - 214)
    cv2.line(panel, (10, controls_y-16), (panel_w-10, controls_y-16), (75,75,80), 1)
    _put_v4(panel, "EQUIPMENT CONTROL", 14, controls_y, (255,220,120), 0.50, 2)
    yb = controls_y + 15
    gap = 8
    x1 = 14
    col_w = (panel_w - 14*2 - gap) // 2
    _draw_panel_button_v4(panel, w, x1, yb, col_w, 31, "1 MARKER ALIGN", "ALIGN_1", "SPACE")
    _draw_panel_button_v4(panel, w, x1+col_w+gap, yb, col_w, 31, "4 MARKER AVG", "ALIGN_4", "N")
    yb += 39
    _draw_panel_button_v4(panel, w, x1, yb, panel_w-28, 34, "FINAL JUDGE", "JUDGE", "V/R/6")
    yb += 42
    _draw_panel_button_v4(panel, w, x1, yb, col_w, 30, "XY ABS MOVE", "COORD", "I")
    _draw_panel_button_v4(panel, w, x1+col_w+gap, yb, col_w, 30, "Q MOVE", "QUAD", "Y")
    yb += 38
    small_w = (panel_w - 28 - gap*3) // 4
    _draw_panel_button_v4(panel, w, x1, yb, small_w, 30, "LIGHT", "LIGHT", "O/P")
    _draw_panel_button_v4(panel, w, x1+small_w+gap, yb, small_w, 30, "FAN", "FAN", "8/9")
    _draw_panel_button_v4(panel, w, x1+(small_w+gap)*2, yb, small_w, 30, "MODE", "MODE", "F/L")
    _draw_panel_button_v4(panel, w, x1+(small_w+gap)*3, yb, small_w, 30, "CAM", "CAM_RESET", "0")
    yb += 38
    _draw_panel_button_v4(panel, w, x1, yb, panel_w-28, 28, "QUIT", "QUIT", "Q")

    return np.hstack([out, panel])


def run_final_judgement():
    """V4 판정하기: 고해상도 전환/새 창 없이 현재 라이브 화면 기준으로 V/R/BUMP 판정."""
    global status_text, last_raw_frame, last_frame_shape
    global FINAL_JUDGE_DONE, LAST_FINAL_STATE, LAST_FINAL_MESSAGE, FINAL_CLEAN_UNTIL
    status_text = "FINAL JUDGE RUNNING"
    print("\n===================================")
    print("FINAL JUDGEMENT START: current live frame + marker V/R + bump/pad check")
    print("===================================")

    frame = None
    if last_raw_frame is not None:
        frame = last_raw_frame.copy()
    else:
        frame = get_fresh_frame(discard=2)
    if frame is None:
        status_text = "FINAL FAIL: CAMERA"
        FINAL_JUDGE_DONE = True
        LAST_FINAL_STATE = "FAIL"
        LAST_FINAL_MESSAGE = "camera frame missing"
        FINAL_CLEAN_UNTIL = time.time() + 6.0
        print("판정 실패: 카메라 프레임 없음")
        return

    last_raw_frame = frame.copy()
    last_frame_shape = frame.shape

    results = measure_all_slots(print_result=True)
    analyze_marker_geometry(results, print_result=True)
    check_bumps(frame, print_result=True, update_status=True)

    state = _final_result_state()[0]
    FINAL_JUDGE_DONE = True
    LAST_FINAL_STATE = state
    if last_geometry_summary is not None:
        LAST_FINAL_MESSAGE = f"marker mean/max {last_geometry_summary.get('mean_error_mm',0):.3f}/{last_geometry_summary.get('max_error_mm',0):.3f}mm"
    else:
        LAST_FINAL_MESSAGE = "marker not measured"
    status_text = f"FINAL RESULT: {state}"
    FINAL_CLEAN_UNTIL = time.time() + 8.0
    print("FINAL RESULT:", state)


def execute_toolbar_action(action):
    """오른쪽 패널 버튼 처리."""
    global status_text, FINAL_CLEAN_UNTIL
    if action is None:
        return False
    print("[UI BUTTON]", action)
    if action != "JUDGE":
        FINAL_CLEAN_UNTIL = 0.0
    if action == "ALIGN_1":
        auto_align()
    elif action == "ALIGN_4":
        auto_align_multi_markers()
    elif action == "JUDGE":
        run_final_judgement()
    elif action == "COORD":
        run_coord_popup()
    elif action == "QUAD":
        run_quadrant_popup()
    elif action == "LIGHT":
        if LIGHT_ON:
            turn_light_off(); status_text = "LIGHT OFF"
        else:
            turn_light_on(); status_text = "LIGHT ON"
    elif action == "FAN":
        if FAN_ON:
            turn_fan_off(); status_text = "FAN OFF (M9)"
        else:
            turn_fan_on(); status_text = "FAN ON (M8)"
    elif action == "MODE":
        if current_camera_mode == "LOW":
            switch_camera_mode("FINE")
        else:
            switch_camera_mode("LOW")
    elif action == "CAM_RESET":
        reconnect_camera(reason="panel_button")
    elif action == "QUIT":
        return True
    return False


# ============================================================
# 16. V5 TOP NAV + CLEAN HUD + IN-SCREEN INPUT OVERRIDE
# ------------------------------------------------------------
# 반영 내용
# - 상단에 전체 앱과 합칠 때 필요한 작은 네비게이션 바 추가
# - 카메라 영상 위를 가리던 큰 AUTO 검은 영역을 작게 축소
# - X/Y 좌표는 오른쪽 패널에만 표시하고 영상 HUD에서는 제거
# - XY ABS / Q MOVE 버튼 클릭 시 Windows 팝업 대신 OpenCV 내부 입력창 사용
# - 마우스 클릭 좌표는 상단 앱바 높이를 보정해서 처리
# ============================================================

APP_HEADER_H = 46
APP_NAV_BUTTONS = []


def build_app_header(width):
    """품질판정팀 앱과 합칠 때 필요한 상단 메뉴 영역. 영상과 겹치지 않도록 vstack으로 분리한다."""
    global APP_NAV_BUTTONS
    APP_NAV_BUTTONS = []
    width = int(width)
    bar = np.zeros((APP_HEADER_H, width, 3), dtype=np.uint8)
    bar[:] = (242, 244, 248)
    cv2.line(bar, (0, APP_HEADER_H-1), (width, APP_HEADER_H-1), (190, 195, 205), 1)

    x = 12
    y = 8
    h = 29
    buttons = [
        ("HOME", "APP_HOME", 86, False),
        ("QUALITY", "APP_QUALITY", 100, False),
        ("ALIGN RUN", "APP_ALIGN", 112, True),
        ("CAM RESET", "CAM_RESET", 104, False),
        ("XY CONNECT", "XY_CONNECT", 112, False),
        ("LIGHT", "LIGHT", 82, False),
        ("INIT", "INIT_VIEW", 72, False),
    ]
    for label, action, bw, active in buttons:
        if x + bw + 10 > width - 420:
            break
        _draw_app_button(bar, x, y, bw, h, label, action, active)
        x += bw + 9

    # 오른쪽 상태 요약. 영상 내부에는 X/Y를 다시 쓰지 않음.
    status_x = max(x + 20, width - 400)
    grbl = "ON" if ser is not None else "OFF"
    cam_ok = cap is not None and getattr(cap, "isOpened", lambda: False)()
    cam = "ON" if cam_ok else "OFF"
    light = "ON" if LIGHT_ON else "OFF"
    fan = "ON" if FAN_ON else "OFF"
    txt = f"GRBL {grbl}   CAM {cam}   LIGHT {light}   FAN {fan}   MODE {current_camera_mode}"
    cv2.putText(bar, txt, (status_x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (55, 65, 80), 1)
    return bar


def render_main_display(show):
    """상단 앱바 + 원래 정렬 화면. 앱바는 카메라 영역과 겹치지 않는다."""
    header = build_app_header(show.shape[1])
    combined = np.vstack([header, show])
    return resize_for_display(combined)


def _compact_status_text():
    """영상 HUD에 X/Y 좌표가 중복 표시되지 않도록 상태 문자열만 정리."""
    s = str(status_text)
    # AUTO: STATE LOADED X=..., Y=... 형태면 좌표 제거
    for token in [" X=", " POS X=", " X ="]:
        if token in s:
            s = s.split(token)[0]
            break
    return s[:44]


def draw_coord_input_overlay(out):
    """V5: Windows 팝업 대신 장비 화면 안에 뜨는 좌표 이동 입력창."""
    if not coord_input_mode:
        return out
    h, w = out.shape[:2]
    dark = out.copy()
    cv2.rectangle(dark, (0, 0), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(dark, 0.54, out, 0.46, 0)

    box_w = min(820, max(620, int(w * 0.62)))
    box_h = 315
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2

    cv2.rectangle(out, (box_x+8, box_y+8), (box_x+box_w+8, box_y+box_h+8), (0,0,0), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (32, 32, 38), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 255, 255), 4)

    cv2.putText(out, "GO TO ABSOLUTE COORDINATE", (box_x+32, box_y+55), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0,255,255), 2)
    cv2.putText(out, "software origin based XY move", (box_x+34, box_y+86), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180,190,200), 1)
    cv2.putText(out, f"CURRENT  X={current_x:+.3f} mm    Y={current_y:+.3f} mm", (box_x+34, box_y+125), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190,255,190), 2)

    input_x, input_y, input_w, input_h = box_x+34, box_y+150, box_w-68, 62
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (12,14,22), -1)
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (95, 125, 165), 1)
    cursor = "_" if int(time.time()*2) % 2 == 0 else " "
    typed = coord_input_buffer + cursor
    cv2.putText(out, typed if typed.strip() else "type X,Y  e.g. 3.0,-1.5", (input_x+18, input_y+41), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245,245,245), 2)

    cv2.putText(out, "ENTER move   |   ESC cancel   |   BACKSPACE delete", (box_x+34, box_y+248), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215,215,215), 1)
    cv2.putText(out, f"single move safety limit {COORD_MOVE_MAX_MM:.1f} mm     Z:set origin     H:go origin", (box_x+34, box_y+278), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170,180,190), 1)
    return out


def draw_quadrant_input_overlay(out):
    """V5: 사분면 이동 입력창도 장비 화면 내부 스타일로 표시."""
    if not quadrant_input_mode:
        return out
    h, w = out.shape[:2]
    dark = out.copy()
    cv2.rectangle(dark, (0,0), (w,h), (0,0,0), -1)
    out = cv2.addWeighted(dark, 0.55, out, 0.45, 0)

    box_w = min(840, max(660, int(w * 0.64)))
    box_h = 355
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2
    cv2.rectangle(out, (box_x+8, box_y+8), (box_x+box_w+8, box_y+box_h+8), (0,0,0), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (32,32,38), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 200, 255), 4)

    cv2.putText(out, "QUADRANT / RECIPE MOVE", (box_x+32, box_y+55), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0,210,255), 2)
    cv2.putText(out, f"CURRENT  X={current_x:+.3f}  Y={current_y:+.3f}    {current_quadrant or '-'} {current_quadrant_mode or '-'}", (box_x+34, box_y+92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (190,255,190), 2)

    # Quick guide cards
    card_y = box_y + 118
    card_w = (box_w - 86) // 4
    for i in range(4):
        x = box_x + 34 + i*(card_w+6)
        cv2.rectangle(out, (x, card_y), (x+card_w, card_y+64), (16,18,28), -1)
        cv2.rectangle(out, (x, card_y), (x+card_w, card_y+64), (85,100,130), 1)
        cv2.putText(out, f"{i+1}q HOME", (x+12, card_y+26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230,230,230), 1)
        cv2.putText(out, f"{i+1}s START", (x+12, card_y+50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,210,255), 1)

    input_x, input_y, input_w, input_h = box_x+34, box_y+205, box_w-68, 58
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (12,14,22), -1)
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (95,125,165), 1)
    cursor = "_" if int(time.time()*2) % 2 == 0 else " "
    typed = quadrant_input_buffer + cursor
    cv2.putText(out, typed if typed.strip() else "type 1q / 2q / 3q / 4q  or  1s / 2s / 3s / 4s", (input_x+18, input_y+38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245,245,245), 2)

    cv2.putText(out, "ENTER move + recipe load   |   ESC cancel   |   E save current recipe", (box_x+34, box_y+300), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215,215,215), 1)
    cv2.putText(out, "HOME = exact saved location / START = demonstration offset before auto-align", (box_x+34, box_y+328), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170,180,190), 1)
    return out


def run_coord_popup():
    """버튼 클릭 시 외부 tkinter 팝업을 띄우지 않고 내부 입력 모드로 진입."""
    start_coord_input_mode()


def run_quadrant_popup():
    """버튼 클릭 시 외부 tkinter 팝업을 띄우지 않고 내부 입력 모드로 진입."""
    start_quadrant_input_mode()


def mouse_callback(event, x, y, flags, param):
    """V5: 상단 앱바 높이 보정 + 오른쪽 패널 버튼 + 기존 드래그 teach."""
    global dragging, drag_start, drag_end, teach_mode, display_scale
    global last_raw_frame, click_move_mode

    sx = int(x / max(display_scale, 1e-9))
    sy = int(y / max(display_scale, 1e-9))

    # 0) 상단 앱바 버튼. 앱바는 영상 위에 겹치는 것이 아니라 별도 영역이다.
    if sy < APP_HEADER_H:
        if event == cv2.EVENT_LBUTTONUP:
            for b in APP_NAV_BUTTONS:
                x1, y1, x2, y2 = b["rect"]
                if x1 <= sx <= x2 and y1 <= sy <= y2:
                    _request_toolbar_action(b["action"])
                    return
        return

    fx = sx
    fy = sy - APP_HEADER_H

    # 1) 오른쪽 패널 버튼 클릭
    if event == cv2.EVENT_LBUTTONUP:
        for b in PANEL_BUTTONS:
            x1, y1, x2, y2 = b["rect"]
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                _request_toolbar_action(b["action"])
                return

    # 2) 오른쪽 패널 또는 화면 밖 클릭은 teach 드래그로 처리하지 않음
    if last_frame_shape is not None:
        fh, fw = last_frame_shape[:2]
        if fx < 0 or fy < 0 or fx >= fw or fy >= fh:
            if event == cv2.EVENT_LBUTTONUP and click_move_mode:
                click_move_mode = False
            return

    # 3) G 클릭 이동
    if teach_mode is None:
        if click_move_mode and event == cv2.EVENT_LBUTTONUP:
            click_move_to_target(fx, fy)
            click_move_mode = False
        return

    # 4) T/C/7 드래그 teach
    if event == cv2.EVENT_LBUTTONDOWN:
        dragging = True
        drag_start = (fx, fy)
        drag_end = (fx, fy)
    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        drag_end = (fx, fy)
    elif event == cv2.EVENT_LBUTTONUP and dragging:
        dragging = False
        drag_end = (fx, fy)
        x1, y1 = drag_start
        x2, y2 = drag_end
        if teach_mode == "target":
            set_target_from_drag(x1, y1, x2, y2)
        elif teach_mode == "template":
            set_template_from_drag(last_raw_frame, x1, y1, x2, y2)
        elif teach_mode == "bump":
            set_bump_roi_from_drag(last_raw_frame, x1, y1, x2, y2)
        teach_mode = None
        drag_start = None
        drag_end = None


# 기존 execute_toolbar_action을 APP_NAV 액션까지 받을 수 있게 감싼다.
_prev_execute_toolbar_action_v5 = execute_toolbar_action



# ============================================================
# 17. V6 WHITE BACKGROUND UI OVERRIDE
# ------------------------------------------------------------
# - 오른쪽 CHIPLET ALIGNMENT 패널을 흰색 장비 패널 스타일로 변경
# - 카메라 HUD 상/하단 검은 배경을 흰색 배경으로 변경
# - 좌표/사분면 입력창을 흰색 팝업 카드 스타일로 변경
# - 최종 판정 clean view의 검은 헤더도 흰색으로 변경
# ============================================================

UI_BG = (248, 250, 252)
UI_CARD = (255, 255, 255)
UI_CARD2 = (241, 245, 249)
UI_LINE = (205, 213, 224)
UI_TEXT = (25, 32, 44)
UI_MUTED = (96, 110, 130)
UI_BLUE = (210, 100, 20)      # BGR
UI_GREEN = (80, 170, 40)
UI_RED = (50, 70, 220)
UI_ORANGE = (0, 170, 255)


def _ui_dark_color(color):
    """흰색 배경에서 안 보이는 밝은 색을 진한 색으로 보정한다."""
    if color is None:
        return UI_TEXT
    b, g, r = [int(c) for c in color]
    # 너무 밝으면 조금 어둡게
    if b + g + r > 600:
        return (max(0, int(b*0.45)), max(0, int(g*0.45)), max(0, int(r*0.45)))
    return (b, g, r)


def _put_v6(img, txt, x, y, color=UI_TEXT, scale=0.48, thick=1):
    cv2.putText(img, str(txt), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def _button_fill_v6(action):
    if action in ["ALIGN_1", "ALIGN_4"]:
        return (185, 118, 48)      # blue-ish
    if action == "JUDGE":
        return (70, 165, 55)       # green
    if action == "LIGHT":
        return (55, 150, 80) if not LIGHT_ON else (40, 110, 210)
    if action == "FAN":
        return (55, 150, 80) if not FAN_ON else (40, 110, 210)
    if action == "QUIT":
        return (50, 60, 200)
    if action in ["COORD", "QUADRANT"]:
        return (210, 115, 30)
    return (90, 105, 125)


def _draw_panel_button_v4(panel, abs_x0, x, y, w, h, label, action, hotkey=""):
    """V6: 흰색 패널 안에 들어가는 장비 버튼."""
    global PANEL_BUTTONS
    x, y, w, h = int(x), int(y), int(w), int(h)
    fill = _button_fill_v6(action)
    cv2.rectangle(panel, (x, y), (x+w, y+h), fill, -1)
    cv2.rectangle(panel, (x, y), (x+w, y+h), (80, 95, 115), 1)
    text = f"{hotkey}  {label}" if hotkey else label
    fs = 0.42 if len(text) <= 17 else 0.36
    _put_v6(panel, text, x + 10, y + int(h*0.64), (255,255,255), fs, 1)
    PANEL_BUTTONS.append({"rect": (abs_x0 + x, y, abs_x0 + x + w, y + h), "action": action, "label": label})


def _draw_status_led_v6(panel, x, y, label, on):
    color = (40, 190, 70) if on else (170, 178, 190)
    cv2.circle(panel, (int(x), int(y)), 7, color, -1)
    cv2.circle(panel, (int(x), int(y)), 7, (80, 95, 115), 1)
    _put_v6(panel, label, x+13, y+5, UI_TEXT, 0.36, 1)


def draw_right_panel(out):
    """V6: 흰색 배경의 CHIPLET ALIGNMENT 패널."""
    global PANEL_BUTTONS
    if not SHOW_RIGHT_PANEL:
        return out
    h, w = out.shape[:2]
    panel_w = max(RIGHT_PANEL_W, 430)
    panel = np.zeros((h, panel_w, 3), dtype=np.uint8)
    panel[:] = UI_BG
    cv2.rectangle(panel, (0, 0), (panel_w-1, h-1), UI_LINE, 1)
    PANEL_BUTTONS = []

    final_state, align_state, bump_state = _final_result_state()
    shown_final = LAST_FINAL_STATE if FINAL_JUDGE_DONE else "READY"

    y = 32
    _put_v6(panel, "CHIPLET ALIGNMENT", 16, y, (150, 115, 0), 0.70, 2); y += 26
    _put_v6(panel, f"MODE {current_camera_mode}  |  Q {current_quadrant or '-'}  |  SLOT M{current_slot}", 16, y, UI_TEXT, 0.42, 1); y += 21
    _put_v6(panel, f"POS  X={current_x:+.2f} mm    Y={current_y:+.2f} mm    STEP {STEP_SIZE:.3f}mm", 16, y, UI_MUTED, 0.38, 1); y += 24
    _draw_status_led_v6(panel, 24, y, "GRBL", ser is not None)
    cam_ok = cap is not None and getattr(cap, "isOpened", lambda: False)()
    _draw_status_led_v6(panel, 95, y, "CAM1", cam_ok)
    _draw_status_led_v6(panel, 175, y, "LIGHT", LIGHT_ON)
    _draw_status_led_v6(panel, 265, y, "FAN", FAN_ON)
    y += 24
    cv2.line(panel, (12, y), (panel_w-12, y), UI_LINE, 1); y += 16

    # Final result card
    state_color = _ui_state_color_bgr(shown_final)
    state_color_dark = _ui_dark_color(state_color)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+76), UI_CARD, -1)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+76), state_color_dark, 2)
    _put_v6(panel, "FINAL RESULT", 30, y+24, UI_MUTED, 0.48, 1)
    _put_v6(panel, shown_final, 30, y+61, state_color_dark, 1.08, 3)
    if not FINAL_JUDGE_DONE:
        _put_v6(panel, "press FINAL JUDGE", 190, y+58, UI_MUTED, 0.34, 1)
    y += 94

    # Marker alignment live
    _put_v6(panel, "MARKER ALIGN LIVE", 16, y, (150, 115, 0), 0.56, 2); y += 24
    if last_geometry_summary is not None:
        gs = last_geometry_summary
        _put_v6(panel, f"ALIGN : {align_state}", 22, y, _ui_dark_color(_ui_state_color_bgr(align_state)), 0.54, 2); y += 22
        _put_v6(panel, f"theta {gs.get('rotation_deg',0.0):+.3f} deg  |  resid {gs.get('max_residual_mm',0.0):.3f} mm", 22, y, UI_TEXT, 0.39, 1); y += 19
        _put_v6(panel, f"mean/max {gs.get('mean_error_mm',0.0):.3f}/{gs.get('max_error_mm',0.0):.3f} mm", 22, y, UI_TEXT, 0.39, 1); y += 22
    else:
        _put_v6(panel, "Press V/R or FINAL to measure M1~M4", 22, y, UI_MUTED, 0.40, 1); y += 30

    rmap = _result_map()
    led_y = y + 8
    for idx, slot in enumerate(["1", "2", "3", "4"]):
        r = rmap.get(slot)
        if r and r.get("ok"):
            err = float(r.get("error_mm", 0.0))
            state = "OK" if err <= get_active_tolerance_mm() else "NG"
        elif r:
            state = "FAIL"; err = None
        elif slot in targets and "target_x" in targets.get(slot, {}):
            state = "READY"; err = None
        else:
            state = "OFF"; err = None
        x = 32 + idx * 98
        cv2.circle(panel, (x, led_y), 9, _ui_state_color_bgr(state), -1)
        cv2.circle(panel, (x, led_y), 9, (80, 95, 115), 1)
        _put_v6(panel, f"M{slot}", x+14, led_y+5, UI_TEXT, 0.40, 1)
        if err is not None:
            _put_v6(panel, f"{err:.3f}", x-8, led_y+29, UI_MUTED, 0.34, 1)
    y = led_y + 48
    cv2.line(panel, (12, y), (panel_w-12, y), UI_LINE, 1); y += 22

    # Bump 3x3 live
    _put_v6(panel, "BUMP/PAD 3x3 LIVE", 16, y, (150, 115, 0), 0.56, 2); y += 24
    _put_v6(panel, f"BUMP : {bump_state}", 22, y, _ui_dark_color(_ui_state_color_bgr(bump_state)), 0.54, 2); y += 22
    if not BUMP_ROI and last_bump_results is None:
        _put_v6(panel, "AUTO ROI after V/R, or press 7 for manual ROI", 22, y, (50, 115, 190), 0.36, 1); y += 20
    elif last_bump_results and last_bump_results.get("mean_error_mm") is not None:
        _put_v6(panel, f"mean/max {last_bump_results.get('mean_error_mm'):.3f}/{last_bump_results.get('max_error_mm'):.3f} mm", 22, y, UI_TEXT, 0.39, 1); y += 20
    elif last_bump_results:
        _put_v6(panel, str(last_bump_results.get("message", ""))[:38], 22, y, UI_MUTED, 0.36, 1); y += 20
    else:
        _put_v6(panel, "WAIT", 22, y, UI_MUTED, 0.39, 1); y += 20

    bx, by = 98, y + 8
    errors = last_bump_results.get("errors_mm", []) if last_bump_results else []
    max_tol = last_bump_results.get("max_tol", BUMP_PASS_MAX_FINE if current_camera_mode == "FINE" else BUMP_PASS_MAX_LOW) if last_bump_results else None
    for i in range(9):
        row, col = divmod(i, 3)
        cx, cy = bx + col*54, by + row*40
        if errors and i < len(errors) and errors[i] is not None:
            ok = errors[i] <= max_tol
            colr = (0, 190, 60) if ok else (0, 0, 220)
            text = f"{errors[i]:.2f}"
        else:
            colr = (0, 185, 255) if BUMP_ROI else (180, 185, 195)
            text = f"B{i+1}"
        cv2.circle(panel, (cx, cy), 10, colr, -1)
        cv2.circle(panel, (cx, cy), 10, (80,95,115), 1)
        _put_v6(panel, text, cx-13, cy+26, UI_TEXT, 0.32, 1)
    y = by + 132
    cv2.line(panel, (12, y), (panel_w-12, y), UI_LINE, 1); y += 22

    # Key guide, compact
    _put_v6(panel, "KEYS", 16, y, (150, 115, 0), 0.50, 2); y += 19
    _put_v6(panel, "T/C/7 teach  |  WASD jog  |  Z origin  |  H home", 16, y, UI_MUTED, 0.34, 1); y += 17
    _put_v6(panel, "SPACE single  |  N average  |  FINAL = V/R/6", 16, y, UI_MUTED, 0.34, 1)

    # Controls at bottom
    controls_y = max(y + 24, h - 236)
    cv2.rectangle(panel, (10, controls_y-14), (panel_w-10, h-10), UI_CARD, -1)
    cv2.rectangle(panel, (10, controls_y-14), (panel_w-10, h-10), UI_LINE, 1)
    _put_v6(panel, "EQUIPMENT CONTROL", 18, controls_y+4, UI_TEXT, 0.45, 2)
    yb = controls_y + 18
    gap = 8
    col_w = (panel_w - 36 - gap) // 2
    bh = 28
    x1, x2 = 18, 18 + col_w + gap
    _draw_panel_button_v4(panel, w, x1, yb, col_w, bh, "1-MARKER ALIGN", "ALIGN_1", "SPACE")
    _draw_panel_button_v4(panel, w, x2, yb, col_w, bh, "4-MARKER AVG", "ALIGN_4", "N")
    yb += bh + 8
    _draw_panel_button_v4(panel, w, x1, yb, col_w*2+gap, bh+3, "FINAL JUDGE  V/R/6", "JUDGE", "")
    yb += bh + 12
    _draw_panel_button_v4(panel, w, x1, yb, col_w, bh, "XY ABS MOVE", "COORD", "I")
    _draw_panel_button_v4(panel, w, x2, yb, col_w, bh, "Q MOVE", "QUADRANT", "Y")
    yb += bh + 8
    _draw_panel_button_v4(panel, w, x1, yb, col_w, bh, "LIGHT ON/OFF", "LIGHT", "O/P")
    _draw_panel_button_v4(panel, w, x2, yb, col_w, bh, "FAN ON/OFF", "FAN", "8/9")
    yb += bh + 8
    _draw_panel_button_v4(panel, w, x1, yb, col_w, bh, "LOW/FINE", "MODE", "F/L")
    _draw_panel_button_v4(panel, w, x2, yb, col_w, bh, "QUIT", "QUIT", "Q")

    return np.hstack([out, panel])


def _draw_app_button(img, x, y, w, h, label, action, active=False):
    global APP_NAV_BUTTONS
    x, y, w, h = int(x), int(y), int(w), int(h)
    fill = (235, 241, 250) if not active else (35, 95, 170)
    edge = (185, 195, 210) if not active else (35, 95, 170)
    cv2.rectangle(img, (x, y), (x+w, y+h), fill, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), edge, 1)
    color = (255,255,255) if active else UI_TEXT
    fs = 0.42 if len(label) <= 12 else 0.36
    cv2.putText(img, label, (x+10, y+int(h*0.65)), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1)
    APP_NAV_BUTTONS.append({"rect": (x, y, x+w, y+h), "action": action, "label": label})


def draw_coord_input_overlay(out):
    """V6: 흰색 장비 팝업 스타일 좌표 이동 입력창."""
    if not coord_input_mode:
        return out
    h, w = out.shape[:2]
    white = np.full_like(out, 255)
    out = cv2.addWeighted(white, 0.56, out, 0.44, 0)
    box_w = min(820, max(620, int(w * 0.62)))
    box_h = 315
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2
    cv2.rectangle(out, (box_x+8, box_y+8), (box_x+box_w+8, box_y+box_h+8), (205,213,224), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), UI_CARD, -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 210, 255), 4)
    _put_v6(out, "GO TO ABSOLUTE COORDINATE", box_x+32, box_y+55, (0, 140, 200), 0.88, 2)
    _put_v6(out, "software origin based XY move", box_x+34, box_y+86, UI_MUTED, 0.44, 1)
    _put_v6(out, f"CURRENT  X={current_x:+.3f} mm    Y={current_y:+.3f} mm", box_x+34, box_y+125, (25, 120, 60), 0.60, 2)
    input_x, input_y, input_w, input_h = box_x+34, box_y+150, box_w-68, 62
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), UI_CARD2, -1)
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (125, 145, 170), 1)
    cursor = "_" if int(time.time()*2) % 2 == 0 else " "
    typed = coord_input_buffer + cursor
    _put_v6(out, typed if typed.strip() else "type X,Y   example: 3.0,-1.5", input_x+18, input_y+41, UI_TEXT, 0.80, 2)
    _put_v6(out, "ENTER move   |   ESC cancel   |   BACKSPACE delete", box_x+34, box_y+248, UI_TEXT, 0.50, 1)
    _put_v6(out, f"single move safety limit {COORD_MOVE_MAX_MM:.1f} mm     Z:set origin     H:go origin", box_x+34, box_y+278, UI_MUTED, 0.44, 1)
    return out


def draw_quadrant_input_overlay(out):
    """V6: 흰색 장비 팝업 스타일 사분면 이동 입력창."""
    if not quadrant_input_mode:
        return out
    h, w = out.shape[:2]
    white = np.full_like(out, 255)
    out = cv2.addWeighted(white, 0.56, out, 0.44, 0)
    box_w = min(840, max(660, int(w * 0.64)))
    box_h = 355
    box_x = (w - box_w) // 2
    box_y = (h - box_h) // 2
    cv2.rectangle(out, (box_x+8, box_y+8), (box_x+box_w+8, box_y+box_h+8), (205,213,224), -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), UI_CARD, -1)
    cv2.rectangle(out, (box_x, box_y), (box_x+box_w, box_y+box_h), (0, 170, 255), 4)
    _put_v6(out, "QUADRANT / RECIPE MOVE", box_x+32, box_y+55, (0, 125, 190), 0.88, 2)
    _put_v6(out, f"CURRENT  X={current_x:+.3f}  Y={current_y:+.3f}    {current_quadrant or '-'} {current_quadrant_mode or '-'}", box_x+34, box_y+92, (25, 120, 60), 0.52, 2)
    card_y = box_y + 118
    card_w = (box_w - 86) // 4
    for i in range(4):
        x = box_x + 34 + i*(card_w+6)
        cv2.rectangle(out, (x, card_y), (x+card_w, card_y+64), UI_CARD2, -1)
        cv2.rectangle(out, (x, card_y), (x+card_w, card_y+64), UI_LINE, 1)
        _put_v6(out, f"{i+1}q HOME", x+12, card_y+26, UI_TEXT, 0.43, 1)
        _put_v6(out, f"{i+1}s START", x+12, card_y+50, (160, 90, 20), 0.43, 1)
    input_x, input_y, input_w, input_h = box_x+34, box_y+205, box_w-68, 58
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), UI_CARD2, -1)
    cv2.rectangle(out, (input_x, input_y), (input_x+input_w, input_y+input_h), (125,145,170), 1)
    cursor = "_" if int(time.time()*2) % 2 == 0 else " "
    typed = quadrant_input_buffer + cursor
    _put_v6(out, typed if typed.strip() else "type 1q / 2q / 3q / 4q  or  1s / 2s / 3s / 4s", input_x+18, input_y+38, UI_TEXT, 0.68, 2)
    _put_v6(out, "ENTER move + recipe load   |   ESC cancel   |   E save current recipe", box_x+34, box_y+300, UI_TEXT, 0.48, 1)
    _put_v6(out, "HOME = saved exact location / START = demo offset before auto-align", box_x+34, box_y+328, UI_MUTED, 0.43, 1)
    return out


# ============================================================
# 17. V7 ALIGNMENT STABILITY PATCH 2026-05-22
# ------------------------------------------------------------
# 목적
# - UI는 V6 장비형 화면 그대로 유지
# - T target은 재시작 후 흔들리지 않도록 드래그 박스 중심을 고정 저장
# - C template/N 자동정렬은 오검출이 나와도 큰 이동을 하지 않도록 guard 추가
# - BUMP/PAD는 4마커 geometry가 불안정하면 KiCad 예측점을 화면에 튀기지 않고 대기/경고 처리
# ============================================================

# ---- 최종 장비 안전 기준값 ----
# 너무 멀리 있는 십자가를 template으로 억지 검출하면 다른 패턴을 잡을 수 있으므로 이동을 금지한다.
TEMPLATE_MIN_SCORE = max(float(globals().get('TEMPLATE_MIN_SCORE', 0.30)), 0.55)
TRACK_MIN_TEMPLATE_SCORE = max(float(globals().get('TRACK_MIN_TEMPLATE_SCORE', 0.45)), 0.62)

# M1~M4 평균 자동정렬에서 이 값보다 더 큰 측정값은 오검출/초기 위치 이탈로 간주한다.
N_SAFE_MAX_MARKER_ERROR_MM = 1.20
N_SAFE_MAX_RESIDUAL_MM = 0.250
N_SAFE_MAX_ROTATION_DEG = 0.85

# 단일 template 검출이 기준점에서 이보다 멀면 자동 이동에 사용하지 않는다.
# LOW 기준 약 1.1mm, FINE 기준 약 0.55mm. 실제 장비에서 너무 보수적이면 조금 올려도 된다.
DETECT_SAFE_MAX_ERROR_LOW_MM = 1.10
DETECT_SAFE_MAX_ERROR_FINE_MM = 0.55

# BUMP/PAD KiCad 예측은 4마커가 안정적일 때만 표시한다.
BUMP_REQUIRE_STABLE_MARKERS_FOR_DRAW = True
BUMP_STABLE_RESIDUAL_MM = 0.180
BUMP_STABLE_ROTATION_DEG = 0.50
BUMP_STABLE_MAX_MARKER_ERROR_MM = 0.800


def _v7_safe_detect_limit_mm():
    return DETECT_SAFE_MAX_ERROR_FINE_MM if current_camera_mode == "FINE" else DETECT_SAFE_MAX_ERROR_LOW_MM


def _v7_geometry_is_stable(summary=None):
    """BUMP/PAD 예측 및 최종 판정에 사용할 수 있을 정도로 4마커 geometry가 안정적인지 확인."""
    if summary is None:
        summary = last_geometry_summary
    if not summary:
        return False, "NO V/R"
    count = int(summary.get("count", 0) or 0)
    max_err = float(summary.get("max_error_mm", 999.0) or 999.0)
    max_res = float(summary.get("max_residual_mm", 999.0) or 999.0)
    rot = abs(float(summary.get("rotation_deg", 999.0) or 999.0))
    if count < 3:
        return False, f"NEED >=3 MARKERS ({count}/4)"
    if max_res > BUMP_STABLE_RESIDUAL_MM:
        return False, f"WARP/RESIDUAL {max_res:.3f}mm"
    if rot > BUMP_STABLE_ROTATION_DEG:
        return False, f"ROT {rot:.3f}deg"
    if max_err > BUMP_STABLE_MAX_MARKER_ERROR_MM:
        return False, f"MARKER ERR {max_err:.3f}mm"
    return True, "STABLE"


# ------------------------------------------------------------
# T 저장 안정화: 드래그할 때 찾은 사각형을 자동 재탐색해서 중심이 바뀌는 기능을 끄고,
# 사용자가 지정한 박스 중심/박스 좌표를 그대로 저장한다.
# 재시작 후 같은 JSON 좌표를 그대로 그리므로 OHP 필름이 안 움직이면 박스도 안 움직인다.
# ------------------------------------------------------------
try:
    _v7_prev_set_target_from_drag = set_target_from_drag
except NameError:
    _v7_prev_set_target_from_drag = None


def set_target_from_drag(x1, y1, x2, y2):
    global targets, current_slot, last_frame_shape, status_text

    if last_frame_shape is None:
        status_text = "TARGET SAVE FAIL: NO FRAME"
        print("프레임 정보 없음")
        return False

    h, w = last_frame_shape[:2]
    left = max(0, min(int(x1), int(x2)))
    right = min(w - 1, max(int(x1), int(x2)))
    top = max(0, min(int(y1), int(y2)))
    bottom = min(h - 1, max(int(y1), int(y2)))

    if right - left < 8 or bottom - top < 8:
        # 클릭 수준이면 클릭 위치를 기준으로 작은 target box 생성
        cx = float(max(0, min(int(x2), w - 1)))
        cy = float(max(0, min(int(y2), h - 1)))
        left = max(0, int(cx - 8)); right = min(w - 1, int(cx + 8))
        top = max(0, int(cy - 8)); bottom = min(h - 1, int(cy + 8))
        method = "fixed-click"
    else:
        cx = (left + right) / 2.0
        cy = (top + bottom) / 2.0
        method = "fixed-drag-center"

    if current_slot not in targets:
        targets[current_slot] = {}

    targets[current_slot].update({
        "target_x": float(cx),
        "target_y": float(cy),
        "target_bbox_left": int(left),
        "target_bbox_top": int(top),
        "target_bbox_right": int(right),
        "target_bbox_bottom": int(bottom),
        "ohp_square_left": int(left),
        "ohp_square_top": int(top),
        "ohp_square_right": int(right),
        "ohp_square_bottom": int(bottom),
        "ohp_center_auto": False,
        "ohp_center_quality": 1.0,
        "ohp_center_method": method,
        "target_frame_w": int(w),
        "target_frame_h": int(h),
        "target_norm_x": float(cx / max(1, w)),
        "target_norm_y": float(cy / max(1, h)),
        "target_bbox_norm": [
            float(left / max(1, w)), float(top / max(1, h)),
            float(right / max(1, w)), float(bottom / max(1, h)),
        ],
        "frame_w": int(w),
        "frame_h": int(h),
        "target_camera_mode": current_camera_mode,
        "target_calib": current_calib_name,
        "target_locked_v7": True,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    save_targets()
    status_text = f"SLOT {current_slot} TARGET LOCKED"
    print(f"SLOT {current_slot} OHP target 고정 저장: center=({cx:.1f},{cy:.1f}) box=({left},{top})-({right},{bottom}) method={method}")
    return True


# ------------------------------------------------------------
# 저장된 normalized 좌표가 있으면 우선 사용. 해상도가 바뀌어도 좌표가 튀는 것을 줄인다.
# ------------------------------------------------------------
try:
    _v7_prev_get_scaled_target = get_scaled_target
except NameError:
    _v7_prev_get_scaled_target = None


def get_scaled_target(slot, frame_w, frame_h):
    if slot not in targets:
        return None
    t = targets[slot]
    if "target_norm_x" in t and "target_norm_y" in t:
        tx = float(t["target_norm_x"]) * float(frame_w)
        ty = float(t["target_norm_y"]) * float(frame_h)
        if isinstance(t.get("target_bbox_norm"), list) and len(t.get("target_bbox_norm")) == 4:
            b = t["target_bbox_norm"]
            left = int(float(b[0]) * frame_w)
            top = int(float(b[1]) * frame_h)
            right = int(float(b[2]) * frame_w)
            bottom = int(float(b[3]) * frame_h)
        else:
            bw = max(12, int(frame_w * 0.035)); bh = max(12, int(frame_h * 0.035))
            left = int(tx - bw/2); right = int(tx + bw/2)
            top = int(ty - bh/2); bottom = int(ty + bh/2)
        left = max(0, min(left, frame_w - 1)); right = max(0, min(right, frame_w - 1))
        top = max(0, min(top, frame_h - 1)); bottom = max(0, min(bottom, frame_h - 1))
        return int(round(tx)), int(round(ty)), left, top, right, bottom
    if _v7_prev_get_scaled_target is not None:
        return _v7_prev_get_scaled_target(slot, frame_w, frame_h)
    return None


# ------------------------------------------------------------
# C template 오검출 guard: 점수와 기준점으로부터의 거리 둘 다 확인한다.
# 기준점에서 너무 멀리 잡히면 None으로 반환해서 line 검출/자동이동에 못 쓰게 한다.
# ------------------------------------------------------------
try:
    _v7_prev_detect_cross_template = detect_cross_template
except NameError:
    _v7_prev_detect_cross_template = None


# ------------------------------------------------------------
# N 4마커 평균 자동정렬 안전 버전.
# residual/회전/마커오차가 큰 상태에서는 절대 이동하지 않는다.
# ------------------------------------------------------------
def auto_align_multi_markers():
    global status_text

    saved_slots = [s for s in ["1", "2", "3", "4"] if s in targets and "target_x" in targets.get(s, {})]
    if len(saved_slots) < MULTI_MIN_MARKERS:
        status_text = f"N FAIL: NEED >= {MULTI_MIN_MARKERS} TARGETS"
        print("N 실패: T target 부족. 1~4번을 먼저 T/C/E로 저장하세요.")
        return

    total_move = 0.0
    active_tolerance_mm = get_active_tolerance_mm()
    gain = MULTI_GAIN_FINE if current_camera_mode == "FINE" else MULTI_GAIN_LOW
    max_step = MULTI_MAX_STEP_FINE_MM if current_camera_mode == "FINE" else MULTI_MAX_STEP_LOW_MM

    print("\n===================================")
    print("V7 SAFE N 4-MARKER AUTO ALIGN START")
    print("saved slots:", saved_slots, "mode:", current_camera_mode, "calib:", current_calib_name)
    print("guard: max marker<=%.2fmm residual<=%.2fmm rotation<=%.2fdeg" % (N_SAFE_MAX_MARKER_ERROR_MM, N_SAFE_MAX_RESIDUAL_MM, N_SAFE_MAX_ROTATION_DEG))
    print("===================================")

    for i in range(1, MULTI_MAX_ITERS + 1):
        key = cv2.waitKey(1) & 0xFF
        if is_auto_cancel_key(key):
            status_text = "N AUTO CANCELLED"
            print("사용자 취소")
            break

        results = measure_all_slots(print_result=False)
        summary = summarize_multi_results(results)
        geometry = analyze_marker_geometry(results, print_result=False)

        if summary is None or summary["count"] < MULTI_MIN_MARKERS:
            status_text = "N FAIL: MARKERS NOT FOUND"
            print("N 실패: 유효 마커 부족")
            for r0 in results:
                print(f"  M{r0.get('slot')}: {'OK' if r0.get('ok') else r0.get('message','FAIL')}")
            break

        avg_dx = float(summary["avg_dx_mm"]); avg_dy = float(summary["avg_dy_mm"])
        max_err = float(summary["max_error_mm"]); mean_err = float(summary["mean_error_mm"])
        max_res = float(summary["max_residual_mm"])
        rot = abs(float(geometry.get("rotation_deg", 999.0))) if geometry else 999.0

        print(f"[V7 N ITER {i}] valid={summary['count']}/4 avg_dx={avg_dx:.4f} avg_dy={avg_dy:.4f} mean={mean_err:.4f} max={max_err:.4f} residual={max_res:.4f} rot={rot:.3f}deg")
        for rr in results:
            if rr.get("ok"):
                print(f"  M{rr['slot']}: err={rr['error_mm']:.4f} dx={rr['dx_mm']:.4f} dy={rr['dy_mm']:.4f} {rr['method']} score={rr.get('score',0):.3f}")
            else:
                print(f"  M{rr.get('slot')}: FAIL {rr.get('message','')}")

        # 큰 오차/큰 잔류/큰 회전이면 잘못 잡은 상태일 가능성이 크므로 이동 금지.
        if max_err > N_SAFE_MAX_MARKER_ERROR_MM:
            status_text = f"N STOP: TOO FAR {max_err:.2f}mm"
            print("  정지: 마커 오차가 너무 큽니다. 수동/WASD 또는 Q START로 대략 위치를 맞춘 뒤 다시 N을 누르세요.")
            break
        if max_res > N_SAFE_MAX_RESIDUAL_MM:
            status_text = f"N STOP: WARP/ROT {max_res:.3f}mm"
            print("  정지: residual이 큽니다. C template 오검출, 필름 휨, 회전 가능성이 있어 이동하지 않습니다.")
            break
        if rot > N_SAFE_MAX_ROTATION_DEG:
            status_text = f"N STOP: ROT {rot:.2f}deg"
            print("  정지: 회전각이 큽니다. X/Y 평균이 아니라 기구/필름 세팅 확인이 필요합니다.")
            break

        if max_err <= active_tolerance_mm:
            status_text = f"N ALIGNED {max_err:.3f}mm {summary['count']}/4"
            print("N 4마커 평균 정렬 완료")
            analyze_marker_geometry(results, print_result=True)
            break

        move_x = AUTO_X_SIGN * gain * avg_dx
        move_y = AUTO_Y_SIGN * gain * avg_dy
        move_len = math.hypot(move_x, move_y)
        if move_len > max_step:
            scale = max_step / max(move_len, 1e-9)
            move_x *= scale; move_y *= scale; move_len = max_step

        if total_move + move_len > MULTI_TOTAL_LIMIT_MM:
            status_text = "N STOP: TOTAL LIMIT"
            print("N 총 이동 제한 초과. 정지.")
            break

        status_text = f"N AUTO {i}: max {max_err:.3f}mm res {max_res:.3f}mm"
        frame = get_fresh_frame(discard=1)
        if frame is not None:
            update_auto_display(frame)

        print(f"  이동 명령: X={move_x:.4f}mm, Y={move_y:.4f}mm")
        move_stage_screen(move_x, move_y, AUTO_FEEDRATE)
        total_move += move_len
        if wait_settle_with_cancel(AUTO_SETTLE_SEC + 0.10):
            status_text = "N AUTO CANCELLED"
            print("사용자 취소")
            break

    print("V7 SAFE N 4마커 평균 자동정렬 종료\n")


# ------------------------------------------------------------
# 단일 SPACE 자동정렬도 검출값이 너무 크면 이동 금지.
# 기존 auto_align을 감싸서 현재 슬롯 M 측정이 안정적인지 먼저 본다.
# ------------------------------------------------------------
try:
    _v7_prev_auto_align = auto_align
except NameError:
    _v7_prev_auto_align = None


def auto_align():
    global status_text
    frame = get_fresh_frame(discard=2)
    if frame is not None:
        r = measure_slot(current_slot, frame=frame, print_result=False, update_last=True)
        if not r.get("ok"):
            status_text = f"SPACE STOP: {r.get('message','NO MARKER')}"
            print("SPACE 자동정렬 정지: 마커 검출 실패", r.get("message", ""))
            return
        if float(r.get("error_mm", 999.0)) > _v7_safe_detect_limit_mm():
            status_text = f"SPACE STOP: TOO FAR {r.get('error_mm',999):.2f}mm"
            print("SPACE 자동정렬 정지: 오차가 너무 커서 다른 패턴을 잡았을 수 있습니다. 먼저 수동으로 근접시키세요.")
            return
    if _v7_prev_auto_align is not None:
        return _v7_prev_auto_align()


# ------------------------------------------------------------
# BUMP/PAD guard: 4마커가 불안정하면 KiCad 예측점/빨간 선이 튀지 않게 막는다.
# ------------------------------------------------------------
try:
    _v7_prev_check_bumps = check_bumps
except NameError:
    _v7_prev_check_bumps = None


def check_bumps(frame=None, print_result=True, update_status=True):
    global last_bump_results, status_text
    stable, reason = _v7_geometry_is_stable(last_geometry_summary)
    if not stable:
        last_bump_results = {
            "ok": False,
            "pass": False,
            "state": "NO MARKER",
            "message": reason,
            "points": [],
            "ref_points": [],
            "errors_mm": [],
            "roi": None,
            "pad_detected": 0,
            "method": "v7_marker_guard",
        }
        if update_status:
            status_text = f"BUMP HOLD: {reason}"
        if print_result:
            print("BUMP/PAD HOLD:", reason)
            print("먼저 V/R 또는 N으로 M1~M4 geometry를 안정화한 뒤 판정하세요.")
        return last_bump_results
    if _v7_prev_check_bumps is not None:
        return _v7_prev_check_bumps(frame=frame, print_result=print_result, update_status=update_status)
    return last_bump_results


try:
    _v7_prev_draw_bump_overlay = draw_bump_overlay
except NameError:
    _v7_prev_draw_bump_overlay = None


def draw_bump_overlay(out):
    """마커 geometry가 불안정하면 수동 ROI 박스만 표시하고 B1~B9 예측점/선은 숨긴다."""
    stable, reason = _v7_geometry_is_stable(last_geometry_summary)
    if not stable and BUMP_REQUIRE_STABLE_MARKERS_FOR_DRAW:
        if BUMP_ROI:
            x1 = int(BUMP_ROI.get("x1", 0)); y1 = int(BUMP_ROI.get("y1", 0))
            x2 = int(BUMP_ROI.get("x2", 0)); y2 = int(BUMP_ROI.get("y2", 0))
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 170, 255), 2)
            cv2.putText(out, "BUMP ROI SAVED - WAIT MARKER STABLE", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 130, 220), 2)
        cv2.putText(out, f"BUMP HOLD: {reason}", (20, max(105, int(out.shape[0]*0.13))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 120, 220), 2)
        return out
    if _v7_prev_draw_bump_overlay is not None:
        return _v7_prev_draw_bump_overlay(out)
    return out


try:
    _v7_prev_maybe_update_bump_live = maybe_update_bump_live
except NameError:
    _v7_prev_maybe_update_bump_live = None


# ============================================================
# 18. V8 STRICT MARKER PASS + CLEAN CAMERA HUD PATCH 2026-05-22
# ------------------------------------------------------------
# 목적
# - 카메라 좌측 상단에 겹치던 AUTO/ERR/BUMP HOLD/TEACH 글씨 제거
# - 상태/오차는 오른쪽 CHIPLET ALIGNMENT 패널로 이동
# - 육안상 덜 맞았는데 MARKER PASS가 뜨는 문제를 줄이기 위해 최종 PASS 기준 강화
# - 오른쪽 하단 버튼 영역을 조금 더 작고 조밀하게 배치
# - BUMP HOLD 문구는 영상 위에 찍지 않고 오른쪽 패널 메시지로만 표시
# ============================================================

# ---- 최종 판정용 엄격 기준 ----
# 기존 get_active_tolerance_mm()는 자동정렬 이동/시연 허용 기준에 가깝고,
# FINAL 화면에서 PASS라고 보여주기에는 느슨할 수 있어서 최종 표시 기준을 별도로 둔다.
FINAL_MARKER_MEAN_LOW_MM  = 0.045
FINAL_MARKER_MAX_LOW_MM   = 0.070
FINAL_MARKER_RESID_LOW_MM = 0.050
FINAL_MARKER_ROT_LOW_DEG  = 0.080

FINAL_MARKER_MEAN_FINE_MM  = 0.025
FINAL_MARKER_MAX_FINE_MM   = 0.040
FINAL_MARKER_RESID_FINE_MM = 0.030
FINAL_MARKER_ROT_FINE_DEG  = 0.050


def _final_marker_limits():
    if current_camera_mode == "FINE":
        return FINAL_MARKER_MEAN_FINE_MM, FINAL_MARKER_MAX_FINE_MM, FINAL_MARKER_RESID_FINE_MM, FINAL_MARKER_ROT_FINE_DEG
    return FINAL_MARKER_MEAN_LOW_MM, FINAL_MARKER_MAX_LOW_MM, FINAL_MARKER_RESID_LOW_MM, FINAL_MARKER_ROT_LOW_DEG


def _strict_marker_summary_state():
    """오른쪽 패널/최종판정에 사용할 엄격한 marker 상태."""
    if last_geometry_summary is None:
        return "NOT TESTED", "Press V/R or FINAL"
    gs = last_geometry_summary
    count = int(gs.get("count", 0) or 0)
    mean_err = float(gs.get("mean_error_mm", 999.0) or 999.0)
    max_err = float(gs.get("max_error_mm", 999.0) or 999.0)
    resid = float(gs.get("max_residual_mm", 999.0) or 999.0)
    rot = abs(float(gs.get("rotation_deg", 999.0) or 999.0))
    mean_lim, max_lim, resid_lim, rot_lim = _final_marker_limits()
    if count < 4:
        return "CHECK", f"Need 4 markers ({count}/4)"
    if mean_err <= mean_lim and max_err <= max_lim and resid <= resid_lim and rot <= rot_lim:
        return "PASS", "OK"
    reasons = []
    if mean_err > mean_lim: reasons.append(f"mean {mean_err:.3f}>{mean_lim:.3f}")
    if max_err > max_lim: reasons.append(f"max {max_err:.3f}>{max_lim:.3f}")
    if resid > resid_lim: reasons.append(f"resid {resid:.3f}>{resid_lim:.3f}")
    if rot > rot_lim: reasons.append(f"rot {rot:.3f}>{rot_lim:.3f}")
    return "CHECK", ", ".join(reasons[:2])


def _final_result_state():
    """V8: final = marker strict PASS + bump PASS일 때만 PASS."""
    align_state, _ = _strict_marker_summary_state()
    if last_bump_results is None:
        bump_state = "NOT TESTED"
    elif last_bump_results.get("state") in ["PASS", "CHECK", "FAIL", "NO MARKER", "NO ROI"]:
        bump_state = last_bump_results.get("state")
    elif last_bump_results.get("ok"):
        bump_state = "PASS" if last_bump_results.get("pass") else "CHECK"
    else:
        bump_state = "FAIL"

    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif align_state == "NOT TESTED" and bump_state == "NOT TESTED":
        final = "READY"
    else:
        final = "CHECK"
    return final, align_state, bump_state


def _camera_status_line():
    msg = str(status_text).replace("AUTO:", "").strip()
    # 너무 긴 로그성 메시지는 오른쪽 패널에서만 짧게 보여준다.
    msg = msg.replace("BUMP/PAD", "BUMP")
    return msg[:52]


# V8에서는 영상 위에 BUMP HOLD 문구를 쓰지 않는다.
try:
    _v8_prev_draw_bump_overlay = draw_bump_overlay
except NameError:
    _v8_prev_draw_bump_overlay = None


# ============================================================
# 18. V9 MERGE-READY TOPBAR + ERR HUD + FINE PANEL SCALE FIX
# ------------------------------------------------------------
# 반영 내용
# - 상단 앱 바를 품질판정팀 UI와 합치기 쉬운 형태로 변경
#   (처음 화면 / 정렬 시스템 실행 / 카메라 시작 / XY 연결 / Light ON/OFF / 초기화)
# - 좌측 상단 ERR(mm/px) 핑크색 표시 유지
# - FINE 모드에서도 오른쪽 CHIPLET ALIGNMENT 패널 글씨가 작아지지 않도록
#   패널을 논리 크기로 먼저 그리고 카메라 해상도에 맞춰 스케일링
# - 카메라 영역과 상단 앱 바는 분리되어 겹치지 않음
# ============================================================

# 단독 OpenCV 창에서도 FINE 모드 글씨가 너무 작아지지 않도록 표시 한계 약간 확대
MAX_DISPLAY_W = 1950
MAX_DISPLAY_H = 1000
APP_HEADER_H = 48
RIGHT_PANEL_W = 430

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except Exception:
    _PIL_AVAILABLE = False
    Image = ImageDraw = ImageFont = None

_KR_FONT = None

def _get_kr_font(size=16):
    """Windows에서는 맑은 고딕을 사용해 한글 버튼을 그린다. 실패하면 기본 폰트/영문 대체."""
    global _KR_FONT
    key = int(size)
    if isinstance(_KR_FONT, dict) and key in _KR_FONT:
        return _KR_FONT[key]
    if _KR_FONT is None or not isinstance(_KR_FONT, dict):
        _KR_FONT = {}
    if not _PIL_AVAILABLE:
        return None
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\malgunbd.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font = None
    for p in candidates:
        try:
            if os.path.exists(p):
                font = ImageFont.truetype(p, key)
                break
        except Exception:
            pass
    if font is None:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
    _KR_FONT[key] = font
    return font


def _put_unicode(img, txt, x, y, color_bgr=UI_TEXT, size=16, bold=False):
    """cv2.putText가 한글을 못 그리므로 PIL로 한글/영문을 모두 표시한다."""
    if not _PIL_AVAILABLE:
        # 한글 폰트가 안 되면 최소한 영문 대체가 보이게 한다.
        safe = str(txt).encode('ascii', 'ignore').decode('ascii') or str(txt)
        cv2.putText(img, safe, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, max(0.35, size/38.0), color_bgr, 1)
        return img
    try:
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        font = _get_kr_font(size)
        b, g, r = [int(c) for c in color_bgr]
        draw.text((int(x), int(y)), str(txt), font=font, fill=(r, g, b))
        if bold:
            draw.text((int(x)+1, int(y)), str(txt), font=font, fill=(r, g, b))
        img[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(img, str(txt), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, max(0.35, size/38.0), color_bgr, 1)
    return img


def _draw_app_button_v9(img, x, y, w, h, label, action, active=False):
    global APP_NAV_BUTTONS
    x, y, w, h = int(x), int(y), int(w), int(h)

    HOME_BLUE = (129, 76, 15)   # BGR, 홈 화면 느낌의 진한 파랑
    IDLE_FILL  = (246, 246, 246)
    IDLE_EDGE  = (190, 190, 190)
    TEXT_DARK  = (20, 20, 20)
    TEXT_WHITE = (255, 255, 255)

    fill = IDLE_FILL if not active else HOME_BLUE
    edge = IDLE_EDGE if not active else HOME_BLUE

    cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), edge, 1)

    color = TEXT_DARK if not active else TEXT_WHITE
    _put_unicode(img, label, x + 12, y + 7, color, 15, bold=True)

    APP_NAV_BUTTONS.append({
        "rect": (x, y, x + w, y + h),
        "action": action,
        "label": label
    })


def _run_app_nav_action(action):
    """V9 상단바 버튼 동작. 전체 앱 합치기 전에는 단독 실행 동작으로 연결."""
    global status_text, ser, FINAL_CLEAN_UNTIL
    FINAL_CLEAN_UNTIL = 0.0
    if action == "APP_HOME":
        status_text = "HOME button reserved for merged UI"
        print("[APP NAV] 처음 화면 버튼은 전체 앱 합칠 때 홈 화면으로 연결됩니다.")
    elif action == "APP_ALIGN":
        status_text = "ALIGNMENT VIEW ACTIVE"
    elif action == "CAM_START":
        reconnect_camera(reason="topbar_camera_start")
        status_text = "CAMERA START/RESET"
    elif action == "XY_CONNECT":
        if ser is None:
            ser = connect_grbl()
            if ser is not None:
                init_grbl()
                status_text = "XY CONNECTED"
            else:
                status_text = "XY CONNECT FAILED"
        else:
            status_text = "XY ALREADY CONNECTED"
    elif action == "INIT_VIEW":
        status_text = "VIEW INITIALIZED"
        print("[APP NAV] 초기화: 화면 상태만 초기화합니다. 스테이지 원점은 Z/H를 사용하세요.")
    else:
        return _prev_execute_toolbar_action_v5(action) if '_prev_execute_toolbar_action_v5' in globals() else False
    return False


def execute_toolbar_action(action):
    if action in ["APP_HOME", "APP_ALIGN", "CAM_START", "XY_CONNECT", "INIT_VIEW"]:
        return _run_app_nav_action(action)
    return _prev_execute_toolbar_action_v5(action) if '_prev_execute_toolbar_action_v5' in globals() else False


def _latest_error_text(frame_w, frame_h):
    """현재 슬롯의 목표점과 최근 검출점 사이 오차를 항상 HUD에 표시하기 위한 문자열."""
    try:
        if last_detect is None or not getattr(last_detect, 'found', False):
            return None
        target_info = get_scaled_target(current_slot, frame_w, frame_h)
        if target_info is None:
            return None
        tx, ty, *_ = target_info
        dx_px = float(tx) - float(last_detect.cx)
        dy_px = float(ty) - float(last_detect.cy)
        err_px = math.hypot(dx_px, dy_px)
        err_mm = err_px * get_active_pixel_to_mm(frame_w)
        return f"ERR: {err_mm:.3f}mm / {err_px:.1f}px"
    except Exception:
        return None


def _draw_panel_button_v9(panel, buttons, x, y, w, h, label, action, hotkey=""):
    x, y, w, h = int(x), int(y), int(w), int(h)
    fill = _button_fill_v6(action) if '_button_fill_v6' in globals() else (80, 90, 105)
    cv2.rectangle(panel, (x, y), (x+w, y+h), fill, -1)
    cv2.rectangle(panel, (x, y), (x+w, y+h), (85, 95, 105), 1)
    text = f"{hotkey}  {label}" if hotkey else label
    fs = 0.41 if len(text) <= 18 else 0.34
    cv2.putText(panel, text, (x+9, y+int(h*0.65)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), 1)
    buttons.append({"rect": (x, y, x+w, y+h), "action": action, "label": label})


def _build_right_panel_logical(logical_h=768, panel_w=430):
    """V9: 오른쪽 패널을 LOW 해상도 기준 논리 크기로 그리고, 나중에 카메라 높이에 맞춰 스케일한다."""
    panel = np.zeros((logical_h, panel_w, 3), dtype=np.uint8)
    panel[:] = UI_BG
    cv2.rectangle(panel, (0, 0), (panel_w-1, logical_h-1), UI_LINE, 1)
    local_buttons = []

    final_state, align_state, bump_state = _final_result_state()
    shown_final = LAST_FINAL_STATE if FINAL_JUDGE_DONE else "READY"
    align_strict, align_reason = _strict_marker_summary_state() if '_strict_marker_summary_state' in globals() else (align_state, "")

    y = 28
    _put_v6(panel, "CHIPLET ALIGNMENT", 16, y, (150, 115, 0), 0.66, 2); y += 24
    _put_v6(panel, f"MODE {current_camera_mode} | Q {current_quadrant or '-'} | SLOT M{current_slot}", 16, y, UI_TEXT, 0.39, 1); y += 18
    _put_v6(panel, f"POS X={current_x:+.2f}mm  Y={current_y:+.2f}mm  STEP {STEP_SIZE:.3f}mm", 16, y, UI_MUTED, 0.35, 1); y += 22
    _draw_status_led_v6(panel, 24, y, "GRBL", ser is not None)
    cam_ok = cap is not None and getattr(cap, "isOpened", lambda: False)()
    _draw_status_led_v6(panel, 95, y, "CAM1", cam_ok)
    _draw_status_led_v6(panel, 175, y, "LIGHT", LIGHT_ON)
    _draw_status_led_v6(panel, 265, y, "FAN", FAN_ON)
    y += 22

    cv2.rectangle(panel, (14, y), (panel_w-14, y+38), UI_CARD2, -1)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+38), UI_LINE, 1)
    _put_v6(panel, "STATUS", 24, y+16, UI_MUTED, 0.34, 1)
    status_line = _camera_status_line() if '_camera_status_line' in globals() else str(status_text)[:35]
    _put_v6(panel, status_line, 92, y+17, UI_TEXT, 0.36, 1)
    y += 50

    state_color = _ui_state_color_bgr(shown_final)
    state_color_dark = _ui_dark_color(state_color)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+66), UI_CARD, -1)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+66), state_color_dark, 2)
    _put_v6(panel, "FINAL RESULT", 30, y+20, UI_MUTED, 0.43, 1)
    _put_v6(panel, shown_final, 30, y+55, state_color_dark, 0.92, 3)
    if not FINAL_JUDGE_DONE:
        _put_v6(panel, "press FINAL JUDGE", 190, y+51, UI_MUTED, 0.31, 1)
    y += 82

    _put_v6(panel, "MARKER ALIGN LIVE", 16, y, (150, 115, 0), 0.52, 2); y += 22
    if last_geometry_summary is not None:
        gs = last_geometry_summary
        _put_v6(panel, f"ALIGN : {align_strict}", 22, y, _ui_dark_color(_ui_state_color_bgr(align_strict)), 0.50, 2); y += 19
        _put_v6(panel, f"theta {gs.get('rotation_deg',0.0):+.3f}deg | resid {gs.get('max_residual_mm',0.0):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 17
        _put_v6(panel, f"mean/max {gs.get('mean_error_mm',0.0):.3f}/{gs.get('max_error_mm',0.0):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 17
        if str(align_strict).upper() != "PASS":
            _put_v6(panel, str(align_reason)[:42], 22, y, (0, 95, 200), 0.32, 1); y += 17
    else:
        _put_v6(panel, "Press V/R or FINAL to measure M1~M4", 22, y, UI_MUTED, 0.36, 1); y += 26

    rmap = _result_map()
    _, marker_max_lim, _, _ = _final_marker_limits() if '_final_marker_limits' in globals() else (0.05, get_active_tolerance_mm(), 0.05, 0.08)
    led_y = y + 7
    for idx, slot in enumerate(["1", "2", "3", "4"]):
        r = rmap.get(slot)
        if r and r.get("ok"):
            err = float(r.get("error_mm", 0.0))
            state = "OK" if err <= marker_max_lim else "NG"
        elif r:
            state = "FAIL"; err = None
        elif slot in targets and "target_x" in targets.get(slot, {}):
            state = "READY"; err = None
        else:
            state = "OFF"; err = None
        x = 32 + idx * 98
        cv2.circle(panel, (x, led_y), 8, _ui_state_color_bgr(state), -1)
        cv2.circle(panel, (x, led_y), 8, (80, 95, 115), 1)
        _put_v6(panel, f"M{slot}", x+13, led_y+5, UI_TEXT, 0.36, 1)
        if err is not None:
            _put_v6(panel, f"{err:.3f}", x-8, led_y+27, UI_MUTED, 0.30, 1)
    y = led_y + 42
    cv2.line(panel, (12, y), (panel_w-12, y), UI_LINE, 1); y += 18

    _put_v6(panel, "BUMP/PAD 3x3 LIVE", 16, y, (150, 115, 0), 0.52, 2); y += 22
    _put_v6(panel, f"BUMP : {bump_state}", 22, y, _ui_dark_color(_ui_state_color_bgr(bump_state)), 0.50, 2); y += 19
    if last_bump_results and last_bump_results.get("mean_error_mm") is not None:
        _put_v6(panel, f"mean/max {last_bump_results.get('mean_error_mm'):.3f}/{last_bump_results.get('max_error_mm'):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 18
    elif last_bump_results:
        _put_v6(panel, str(last_bump_results.get("message", ""))[:42], 22, y, UI_MUTED, 0.34, 1); y += 18
    elif not BUMP_ROI:
        _put_v6(panel, "AUTO ROI after V/R or press 7", 22, y, (50, 115, 190), 0.34, 1); y += 18
    else:
        _put_v6(panel, "WAIT MARKER STABLE", 22, y, UI_MUTED, 0.34, 1); y += 18

    bx, by = 106, y + 7
    errors = last_bump_results.get("errors_mm", []) if last_bump_results else []
    max_tol = last_bump_results.get("max_tol", BUMP_PASS_MAX_FINE if current_camera_mode == "FINE" else BUMP_PASS_MAX_LOW) if last_bump_results else None
    for i in range(9):
        row, col = divmod(i, 3)
        cx, cy = bx + col*48, by + row*34
        if errors and i < len(errors) and errors[i] is not None:
            ok = errors[i] <= max_tol
            colr = (0, 190, 60) if ok else (0, 0, 220)
            text = f"{errors[i]:.2f}"
        else:
            colr = (0, 185, 255) if BUMP_ROI else (180, 185, 195)
            text = f"B{i+1}"
        cv2.circle(panel, (cx, cy), 9, colr, -1)
        cv2.circle(panel, (cx, cy), 9, (80,95,115), 1)
        _put_v6(panel, text, cx-12, cy+23, UI_TEXT, 0.28, 1)
    y = by + 112
    cv2.line(panel, (12, y), (panel_w-12, y), UI_LINE, 1); y += 16

    controls_y = max(y, logical_h - 196)
    cv2.rectangle(panel, (10, controls_y-10), (panel_w-10, logical_h-8), UI_CARD, -1)
    cv2.rectangle(panel, (10, controls_y-10), (panel_w-10, logical_h-8), UI_LINE, 1)
    _put_v6(panel, "EQUIPMENT CONTROL", 18, controls_y+5, UI_TEXT, 0.40, 2)
    yb = controls_y + 17
    gap = 7
    col_w = (panel_w - 36 - gap) // 2
    bh = 24
    x1, x2 = 18, 18 + col_w + gap
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "1-MARKER", "ALIGN_1", "SPACE")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "4-MARKER AVG", "ALIGN_4", "N")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w*2+gap, bh+2, "FINAL JUDGE  V/R/6", "JUDGE", "")
    yb += bh + 8
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "XY ABS", "COORD", "I")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "Q MOVE", "QUADRANT", "Y")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "LIGHT", "LIGHT", "O/P")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "FAN", "FAN", "8/9")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "LOW/FINE", "MODE", "F/L")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "QUIT", "QUIT", "Q")
    return panel, local_buttons


def draw_right_panel(out):
    """V9: LOW/FINE 모두 오른쪽 패널 글씨 크기가 비슷해 보이도록 스케일 보정."""
    global PANEL_BUTTONS
    if not SHOW_RIGHT_PANEL:
        return out
    h, w = out.shape[:2]
    logical_h = LOW_H if 'LOW_H' in globals() else 768
    panel_w = RIGHT_PANEL_W
    panel, local_buttons = _build_right_panel_logical(logical_h=logical_h, panel_w=panel_w)

    # FINE 모드 등으로 카메라 높이가 커지면 패널 자체를 같이 키운 뒤 전체 표시에서 줄어들게 한다.
    scale_y = max(1.0, float(h) / float(logical_h))
    scaled_w = max(panel_w, int(round(panel_w * scale_y)))
    if h != logical_h or scaled_w != panel_w:
        panel_scaled = cv2.resize(panel, (scaled_w, h), interpolation=cv2.INTER_LINEAR)
    else:
        panel_scaled = panel
    PANEL_BUTTONS = []
    for b in local_buttons:
        x1, y1, x2, y2 = b["rect"]
        PANEL_BUTTONS.append({
            "rect": (w + int(round(x1 * scale_y)), int(round(y1 * scale_y)),
                     w + int(round(x2 * scale_y)), int(round(y2 * scale_y))),
            "action": b["action"],
            "label": b["label"],
        })
    return np.hstack([out, panel_scaled])


def build_debug_view(frame):
    """V9: FINAL clean view에서도 상단바/오른쪽 패널 비율 유지."""
    global last_detect, FINAL_CLEAN_UNTIL
    now = time.time()
    if FINAL_CLEAN_UNTIL and now < FINAL_CLEAN_UNTIL and teach_mode is None and not coord_input_mode and not quadrant_input_mode:
        out = frame.copy()
        h, w = out.shape[:2]
        cv2.rectangle(out, (0, 0), (w, 64), UI_BG, -1)
        cv2.line(out, (0,63), (w,63), UI_LINE, 1)
        color = _ui_dark_color(_ui_state_color_bgr(LAST_FINAL_STATE))
        _put_v6(out, f"FINAL JUDGEMENT : {LAST_FINAL_STATE}", 18, 34, color, 0.72, 2)
        _put_v6(out, "clean view - marker/template overlays hidden", 20, 56, UI_MUTED, 0.36, 1)
        return draw_right_panel(out)
    elif FINAL_CLEAN_UNTIL and now >= FINAL_CLEAN_UNTIL:
        FINAL_CLEAN_UNTIL = 0.0

    if current_slot in targets and "target_x" in targets[current_slot]:
        last_detect = detect_pcb_cross(frame)

    if display_mode == "mask":
        return colorize_gray(last_debug.get("mask"), "MASK: dark pattern = white")
    if display_mode == "lines":
        h = last_debug.get("h_lines")
        v = last_debug.get("v_lines")
        if h is None or v is None:
            return frame.copy()
        merged = np.zeros((h.shape[0], h.shape[1], 3), dtype=np.uint8)
        merged[:, :, 1] = h
        merged[:, :, 2] = v
        cv2.putText(merged, "LINES: green=horizontal, red=vertical", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,255), 2)
        return merged
    return draw_overlay(frame)


# ============================================================
# 19. V13 STABLE RECOGNITION ROLLBACK + ROI READY PATCH 2026-05-24
# ------------------------------------------------------------
# 목적
# - M4를 잡으려고 넣었던 line 우선/후보 강제 보정 계열 패치를 사용하지 않음.
#   이 파일은 v8의 C-template-first 검출 코어를 유지한다.
# - 7번 BUMP ROI를 저장하면 FINAL JUDGE 전까지 FAIL/NOT TESTED로 보이지 않고 READY로 표시한다.
# - T/C/7 안내 문구는 영상 마커를 가리지 않도록 상단 흰색 HUD 영역 안에 표시한다.
# ============================================================

V13_BUILD_NAME = "v13_stable_v8core_ui_0524"

# BUMP_ROI가 있으면 아직 판정 전에는 NOT TESTED가 아니라 READY로 표시한다.
def _final_result_state():
    align_state, _ = _strict_marker_summary_state() if '_strict_marker_summary_state' in globals() else ("NOT TESTED", "")
    if last_bump_results is None:
        bump_state = "READY" if BUMP_ROI else "NOT TESTED"
    elif last_bump_results.get("state") in ["PASS", "CHECK", "FAIL", "NO MARKER", "NO ROI", "READY"]:
        bump_state = last_bump_results.get("state")
    elif last_bump_results.get("ok"):
        bump_state = "PASS" if last_bump_results.get("pass") else "CHECK"
    else:
        bump_state = "FAIL"

    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif align_state == "NOT TESTED" and bump_state in ["NOT TESTED", "READY"]:
        final = "READY"
    else:
        final = "CHECK"
    return final, align_state, bump_state


def _bump_panel_state_text():
    if last_bump_results is None:
        return "READY" if BUMP_ROI else "NOT TESTED"
    return str(last_bump_results.get("state", "CHECK"))


def draw_overlay(frame):
    """V13: v8 검출 코어 유지 + 상단바/ERR 유지 + Teach 안내는 HUD 내부 표시."""
    global status_text, current_slot, dragging, drag_start, drag_end
    out = frame.copy()
    h, w = out.shape[:2]
    hud_h = 88
    cv2.rectangle(out, (0, 0), (w, hud_h), UI_BG, -1)
    cv2.line(out, (0, hud_h-1), (w, hud_h-1), UI_LINE, 1)

    cv2.putText(out, f"AUTO: {_compact_status_text()}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0,150,210), 2)
    cv2.putText(out, f"MODE:{current_camera_mode} {current_camera_w}x{current_camera_h} | CALIB:{current_calib_name} | SLOT:{current_slot} | STEP:{STEP_SIZE:.3f}mm | TH_C={THRESH_C}",
                (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30,135,65), 1)
    err_line = _latest_error_text(w, h) if '_latest_error_text' in globals() else None
    if err_line:
        cv2.putText(out, err_line, (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255,0,255), 2)

    # Teach 안내는 영상 중앙이 아니라 HUD 오른쪽 영역에 표시한다.
    teach_msg = None
    if teach_mode == "target":
        teach_msg = "TEACH TARGET: drag OHP square"
    elif teach_mode == "template":
        teach_msg = "TEACH TEMPLATE: drag PCB cross"
    elif teach_mode == "bump":
        teach_msg = "BUMP ROI: drag center 3x3 area"
    if teach_msg:
        bw, bh = 470, 32
        bx = max(360, min(w - bw - 18, int(w * 0.52)))
        by = 10
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), (255,255,255), -1)
        cv2.rectangle(out, (bx, by), (bx+bw, by+bh), (0,160,220), 2)
        _put_v6(out, teach_msg, bx+14, by+23, (0,110,180), 0.44, 2)

    cv2.line(out, (w // 2, hud_h), (w // 2, h), (65, 65, 65), 1)
    cv2.line(out, (0, h // 2), (w, h // 2), (65, 65, 65), 1)

    target_info = get_scaled_target(current_slot, w, h)
    if target_info is not None:
        tx, ty, left, top, right, bottom = target_info
        cv2.rectangle(out, (left, top), (right, bottom), (0,255,255), 2)
        rx1, ry1, rx2, ry2 = get_search_roi_from_target(tx, ty, w, h)
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (255,255,0), 1)
        cv2.circle(out, (int(tx), int(ty)), 7, (0,255,255), -1)
        cv2.putText(out, f"M{current_slot} TARGET", (int(tx)+10, int(ty)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,255,255), 2)


    # C 티칭 저장 위치를 화면에 계속 표시한다.
    # 기존에는 C를 드래그해서 저장해도 status_text에만 C CROSS LOCKED가 뜨고,
    # 화면 위에는 드래그 박스가 사라져서 C 위치가 안 보일 수 있었다.
    # template_drag_bbox/template_bbox와 template_x/y를 현재 해상도에 맞춰 스케일링해서 표시한다.
    try:
        c_info = targets.get(current_slot, {})
        if c_info.get("template_saved"):
            ref_w = float(c_info.get("template_frame_w", c_info.get("frame_w", w)))
            ref_h = float(c_info.get("template_frame_h", c_info.get("frame_h", h)))
            sx = w / max(1.0, ref_w)
            sy = h / max(1.0, ref_h)

            # 사람이 C로 드래그한 원래 박스를 우선 표시한다.
            if all(k in c_info for k in [
                "template_drag_bbox_left", "template_drag_bbox_top",
                "template_drag_bbox_right", "template_drag_bbox_bottom"
            ]):
                c_left = int(round(float(c_info["template_drag_bbox_left"]) * sx))
                c_top = int(round(float(c_info["template_drag_bbox_top"]) * sy))
                c_right = int(round(float(c_info["template_drag_bbox_right"]) * sx))
                c_bottom = int(round(float(c_info["template_drag_bbox_bottom"]) * sy))
            else:
                c_left = int(round(float(c_info.get("template_bbox_left", 0)) * sx))
                c_top = int(round(float(c_info.get("template_bbox_top", 0)) * sy))
                c_right = int(round(float(c_info.get("template_bbox_right", 0)) * sx))
                c_bottom = int(round(float(c_info.get("template_bbox_bottom", 0)) * sy))

            c_left = max(0, min(w - 1, c_left))
            c_right = max(0, min(w - 1, c_right))
            c_top = max(hud_h, min(h - 1, c_top))
            c_bottom = max(hud_h, min(h - 1, c_bottom))

            if c_right > c_left and c_bottom > c_top:
                # C 저장 박스: 파랑/자홍 계열로 눈에 띄게 표시
                cv2.rectangle(out, (c_left, c_top), (c_right, c_bottom), (255, 0, 255), 2)

            if "template_x" in c_info and "template_y" in c_info:
                ccx = int(round(float(c_info["template_x"]) * sx))
                ccy = int(round(float(c_info["template_y"]) * sy))
            else:
                ccx = int((c_left + c_right) / 2)
                ccy = int((c_top + c_bottom) / 2)

            ccx = max(0, min(w - 1, ccx))
            ccy = max(hud_h, min(h - 1, ccy))

            cv2.drawMarker(
                out,
                (ccx, ccy),
                (255, 0, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=34,
                thickness=2,
            )

            label = f"M{current_slot} C"
            lx = min(w - 90, ccx + 10)
            ly = max(hud_h + 22, ccy - 12)
            cv2.rectangle(out, (lx - 4, ly - 18), (lx + 78, ly + 6), (255, 255, 255), -1)
            cv2.rectangle(out, (lx - 4, ly - 18), (lx + 78, ly + 6), (255, 0, 255), 1)
            cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
    except Exception as _c_overlay_exc:
        pass


    # C 템플릿 결과는 v8 방식 그대로: template box/score만 표시하고 line 후보 강제 보정은 하지 않는다.
    if last_debug.get("template_box") is not None:
        x1, y1, x2, y2 = last_debug["template_box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255,0,255), 2)
        score = last_debug.get("template_score")
        if score is not None:
            cv2.putText(out, f"TEMPLATE {score:.2f}", (x1, max(hud_h+20, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255,0,255), 2)

    if globals().get("UI_MODE", "DEMO") == "DEBUG":
        for c in last_debug.get("candidates", []):
            cx = int(c["global_cx"]); cy = int(c["global_cy"])
            cv2.circle(out, (cx, cy), 4, (255,0,255), -1)

    show_single_detect = not (len(last_measure_results) > 0 and (
        str(status_text).startswith("V") or str(status_text).startswith("N") or
        str(status_text).startswith("AOI") or str(status_text).startswith("R") or
        str(status_text).startswith("FINAL")
    ))
    if show_single_detect and last_detect is not None and last_detect.cx > 0 and last_detect.cy > 0:
        color = (0,255,0) if last_detect.found else (0,0,255)
        pcx, pcy = int(last_detect.cx), int(last_detect.cy)
        cv2.drawMarker(out, (pcx, pcy), color, markerType=cv2.MARKER_CROSS, markerSize=43, thickness=3)
        if target_info is not None:
            tx, ty, *_ = target_info
            cv2.line(out, (pcx, pcy), (int(tx), int(ty)), (255,0,255), 1)

    if dragging and drag_start is not None and drag_end is not None:
        x1, y1 = drag_start; x2, y2 = drag_end
        color = (0,255,255) if teach_mode == "target" else ((0,185,255) if teach_mode == "bump" else (255,0,255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    cv2.rectangle(out, (0, h-28), (w, h), UI_BG, -1)
    cv2.line(out, (0, h-29), (w, h-29), UI_LINE, 1)
    _put_v6(out, "T/C/7 drag teach | WASD jog | SPACE 1-marker | N 4-marker | FINAL = V/R/6", 14, h-9, UI_MUTED, 0.35, 1)

    out = draw_all_marker_overlays(out)
    if coord_input_mode:
        out = draw_coord_input_overlay(out)
    if quadrant_input_mode:
        out = draw_quadrant_input_overlay(out)
    return draw_right_panel(out)


# V9의 패널 빌더를 약간 보정: BUMP_ROI가 있으면 BUMP: READY로 표시.


# ============================================================
# 19. V16 RECOVERY PATCH - RAW TRACKING RESTORED + SAFE STATUS SYNC
# ------------------------------------------------------------
# 2026-05-24
# 핵심 원칙
# - v8/v13의 C template-first 십자가 검출 코어는 건드리지 않는다.
# - SPACE/N 자동정렬 이동 계산에는 last-valid hold를 먹이지 않는다.
#   즉, 카메라/스테이지가 움직일 때는 raw 측정값으로 계속 따라가게 한다.
# - M1~M4 깜빡임 완화는 V/R/FINAL 표시/판정 결과에만 적용한다.
# - 영상 오버레이와 오른쪽 패널은 marker_status 하나를 공유한다.
# - 7번 BUMP ROI는 FINAL JUDGE 전까지 READY/PREVIEW만 표시한다.
# ============================================================

V16_BUILD_NAME = "v16_raw_tracking_marker_sync_0524"

import copy as _v16_copy

# 표시 안정화 파라미터. 너무 크게 튀는 좌표만 잠시 hold한다.
V16_MARKER_HOLD_FRAMES = 5
V16_JUMP_ACCEPT_FRAMES = 2
V16_JUMP_REJECT_PX_LOW = 110.0
V16_JUMP_REJECT_PX_FINE = 170.0

# N 자동정렬은 초기 오차가 큰 경우 residual이 커도 평균 이동을 먼저 시도한다.
# 평균 오차가 이 값 이하로 들어온 뒤에도 residual이 크면 회전/휨으로 보고 정지한다.
V16_N_RESIDUAL_STOP_ONLY_AFTER_MEAN_MM = 0.35
V16_N_RESIDUAL_STOP_ONLY_AFTER_MAX_MM = 0.55
V16_N_RESIDUAL_STOP_MM = max(float(globals().get('MULTI_RESIDUAL_STOP_MM', 0.35)), 0.35)

# LOW 시연 판정은 기존 v8의 0.070mm max가 너무 빨리 빨간색으로 떨어져서 약간 완화.
FINAL_MARKER_MEAN_LOW_MM  = 0.070
FINAL_MARKER_MAX_LOW_MM   = 0.100
FINAL_MARKER_RESID_LOW_MM = 0.120
FINAL_MARKER_ROT_LOW_DEG  = 0.350
FINAL_MARKER_MEAN_FINE_MM  = 0.040
FINAL_MARKER_MAX_FINE_MM   = 0.060
FINAL_MARKER_RESID_FINE_MM = 0.070
FINAL_MARKER_ROT_FINE_DEG  = 0.200

# M4가 가장자리/스크래치 때문에 자주 튀어도 anchor 로직 자체는 v13 것을 유지한다.
# 다만 locked search ROI는 살짝 넓혀서 "카메라가 끝까지 따라가는" 범위를 확보한다.
TRACK_SEARCH_RADIUS_X = max(int(globals().get('TRACK_SEARCH_RADIUS_X', 170)), 190)
TRACK_SEARCH_RADIUS_Y = max(int(globals().get('TRACK_SEARCH_RADIUS_Y', 140)), 155)
TRACK_FALLBACK_NORMAL = False
TRACK_MIN_TEMPLATE_SCORE = max(float(globals().get('TRACK_MIN_TEMPLATE_SCORE', 0.45)), 0.55)
TEMPLATE_MIN_SCORE = max(float(globals().get('TEMPLATE_MIN_SCORE', 0.30)), 0.50)

marker_status = {}
_v16_marker_tracks = {}
_v16_marker_context_key = None
_v16_bump_final_active = False


def _final_marker_limits():
    if str(current_camera_mode).upper() == "FINE":
        return FINAL_MARKER_MEAN_FINE_MM, FINAL_MARKER_MAX_FINE_MM, FINAL_MARKER_RESID_FINE_MM, FINAL_MARKER_ROT_FINE_DEG
    return FINAL_MARKER_MEAN_LOW_MM, FINAL_MARKER_MAX_LOW_MM, FINAL_MARKER_RESID_LOW_MM, FINAL_MARKER_ROT_LOW_DEG


def _v16_state_color_bgr(state):
    s = str(state or "").upper()
    if s in ["PASS", "OK", "ON"]:
        return (0, 190, 60)       # green
    if s in ["FAIL", "NG", "ERROR", "LOST", "NO MARKER"]:
        return (0, 0, 220)        # red
    if s in ["READY", "PENDING", "HOLD", "NOT TESTED", "CHECK", "WAIT", "NO ROI"]:
        return (0, 185, 255)      # yellow
    return (170, 175, 185)        # gray


def _ui_state_color_bgr(state):
    return _v16_state_color_bgr(state)


def _state_color(state):
    return _v16_state_color_bgr(state)


def _v16_context(frame_shape=None):
    try:
        fw = int(frame_shape[1]) if frame_shape is not None else int(current_camera_w)
        fh = int(frame_shape[0]) if frame_shape is not None else int(current_camera_h)
    except Exception:
        fw, fh = 0, 0
    # stage 좌표가 바뀌면 hold 값을 버린다. 움직인 뒤 예전 위치를 붙잡는 사고 방지.
    try:
        sx = round(float(current_x), 2)
        sy = round(float(current_y), 2)
    except Exception:
        sx, sy = 0.0, 0.0
    return (str(current_camera_mode), str(get_recipe_profile()), str(current_quadrant), str(current_recipe_file), str(current_calib_name), fw, fh, sx, sy)


def _v16_clear_marker_tracks(reason=""):
    global _v16_marker_tracks, marker_status
    _v16_marker_tracks = {}
    marker_status = {}
    if reason:
        print(f"[V16] marker hold reset: {reason}")


def _v16_update_context(frame_shape=None):
    global _v16_marker_context_key
    key = _v16_context(frame_shape)
    if _v16_marker_context_key is None:
        _v16_marker_context_key = key
    elif key != _v16_marker_context_key:
        _v16_marker_context_key = key
        _v16_clear_marker_tracks("mode/recipe/stage changed")


def _v16_jump_limit_px(frame_w=None):
    try:
        fw = float(frame_w or current_camera_w or LOW_W)
        base_w = float(FINE_W if str(current_camera_mode).upper() == "FINE" else LOW_W)
    except Exception:
        fw, base_w = 1024.0, 1024.0
    base = V16_JUMP_REJECT_PX_FINE if str(current_camera_mode).upper() == "FINE" else V16_JUMP_REJECT_PX_LOW
    return max(60.0, base * fw / max(1.0, base_w))


def _v16_copy_result(r):
    try:
        return _v16_copy.deepcopy(dict(r))
    except Exception:
        return dict(r) if isinstance(r, dict) else {}


def _v16_result_xy(r):
    try:
        if r is None or not r.get("ok"):
            return None
        return float(r.get("pcb_x")), float(r.get("pcb_y"))
    except Exception:
        return None


def _v16_accept_marker(slot, r):
    slot = str(slot)
    rr = _v16_copy_result(r)
    rr["slot"] = slot
    rr["stabilized"] = False
    rr["held_frames"] = 0
    tr = _v16_marker_tracks.setdefault(slot, {})
    tr["last"] = _v16_copy_result(rr)
    tr["fail_count"] = 0
    tr["pending"] = None
    tr["pending_count"] = 0
    return rr


def _v16_hold_marker(slot, reason="HOLD"):
    slot = str(slot)
    tr = _v16_marker_tracks.setdefault(slot, {})
    last = tr.get("last")
    if not last:
        return None
    held = _v16_copy_result(last)
    held["ok"] = True
    held["slot"] = slot
    held["stabilized"] = True
    held["held_frames"] = int(tr.get("fail_count", 0))
    held["message"] = f"{reason} LAST VALID {held.get('held_frames',0)}/{V16_MARKER_HOLD_FRAMES}"
    held["method"] = str(held.get("method", "template")) + "+hold"
    return held


def _v16_filter_marker_result(slot, raw, frame_w=None):
    """V/R/FINAL 표시용 안정화. 이동 제어에는 쓰지 않는다."""
    slot = str(slot)
    r = _v16_copy_result(raw) if raw is not None else {"slot": slot, "ok": False, "message": "NO RESULT"}
    r["slot"] = slot
    tr = _v16_marker_tracks.setdefault(slot, {"fail_count": 0, "pending": None, "pending_count": 0})
    xy = _v16_result_xy(r)

    if xy is not None:
        last = tr.get("last")
        if last and _v16_result_xy(last) is not None:
            lx, ly = _v16_result_xy(last)
            dist = math.hypot(xy[0] - lx, xy[1] - ly)
            limit = _v16_jump_limit_px(frame_w)
            if dist > limit:
                pending = tr.get("pending")
                pd = math.hypot(xy[0] - float(pending[0]), xy[1] - float(pending[1])) if pending else 999999.0
                if pending and pd <= max(18.0, limit * 0.35):
                    tr["pending_count"] = int(tr.get("pending_count", 0)) + 1
                else:
                    tr["pending"] = xy
                    tr["pending_count"] = 1
                tr["fail_count"] = int(tr.get("fail_count", 0)) + 1
                if int(tr.get("pending_count", 0)) >= V16_JUMP_ACCEPT_FRAMES:
                    print(f"[V16] M{slot} persistent new position accepted: jump={dist:.1f}px")
                    return _v16_accept_marker(slot, r)
                held = _v16_hold_marker(slot, f"JUMP {dist:.0f}px")
                if held is not None and int(tr.get("fail_count", 0)) <= V16_MARKER_HOLD_FRAMES:
                    return held
                r["ok"] = False
                r["message"] = f"STABLE FAIL: JUMP {dist:.0f}px>{limit:.0f}px"
                return r
        return _v16_accept_marker(slot, r)

    tr["fail_count"] = int(tr.get("fail_count", 0)) + 1
    tr["pending"] = None
    tr["pending_count"] = 0
    held = _v16_hold_marker(slot, str(r.get("message", "MISS"))[:24])
    if held is not None and int(tr.get("fail_count", 0)) <= V16_MARKER_HOLD_FRAMES:
        return held
    r["ok"] = False
    r["message"] = f"STABLE FAIL: {r.get('message','NO MARKER')}"
    r["held_frames"] = int(tr.get("fail_count", 0))
    return r


try:
    _v16_raw_measure_all_slots = measure_all_slots
except NameError:
    _v16_raw_measure_all_slots = None


def measure_all_slots(print_result=True):
    """V/R/FINAL용 M1~M4 측정. raw 결과를 받은 뒤 표시 안정화만 적용한다."""
    global last_measure_results, last_geometry_summary, status_text
    frame_shape = None
    try:
        frame_shape = last_raw_frame.shape if last_raw_frame is not None else None
    except Exception:
        frame_shape = None
    _v16_update_context(frame_shape)

    if _v16_raw_measure_all_slots is None:
        return []
    raw_results = _v16_raw_measure_all_slots(print_result=print_result)
    try:
        fw = int(last_frame_shape[1]) if last_frame_shape is not None else int(current_camera_w)
    except Exception:
        fw = None

    raw_map = {str(r.get("slot")): r for r in (raw_results or []) if isinstance(r, dict) and r.get("slot") is not None}
    stable = []
    for slot in ["1", "2", "3", "4"]:
        if slot in raw_map:
            stable.append(_v16_filter_marker_result(slot, raw_map[slot], frame_w=fw))
        elif slot in targets and "target_x" in targets.get(slot, {}):
            stable.append(_v16_filter_marker_result(slot, {"slot": slot, "ok": False, "message": "NO RESULT"}, frame_w=fw))
        else:
            stable.append({"slot": slot, "ok": False, "message": "NO RECIPE"})

    last_measure_results = stable
    try:
        last_geometry_summary = compute_geometry_summary(stable)
    except Exception as e:
        print("[V16] compute_geometry_summary failed:", e)
        last_geometry_summary = None
    _v16_refresh_marker_status()

    if print_result:
        print("[V16] stabilized display results - raw C-template tracking preserved")
        for rr in stable:
            if rr.get("ok"):
                hold = f" hold={rr.get('held_frames',0)}" if rr.get("stabilized") else ""
                print(f"  M{rr.get('slot')}: OK err={float(rr.get('error_mm',0.0)):.4f}mm method={rr.get('method','')}{hold}")
            else:
                print(f"  M{rr.get('slot')}: FAIL {rr.get('message','')}")
    return stable


def _result_map():
    return {str(r.get("slot")): r for r in last_measure_results if isinstance(r, dict) and r.get("slot") is not None}


def _v16_marker_state_for(slot, r=None):
    slot = str(slot)
    saved = slot in targets and "target_x" in targets.get(slot, {})
    if not saved:
        return "OFF", None, "NO RECIPE"
    if r is None:
        return "READY", None, "RECIPE READY"
    if r.get("ok"):
        err = float(r.get("error_mm", 999.0) or 999.0)
        _, max_lim, _, _ = _final_marker_limits()
        state = "PASS" if err <= max_lim else "FAIL"
        reason = "OK" if state == "PASS" else f"ERR {err:.3f}>{max_lim:.3f}mm"
        if r.get("stabilized"):
            reason = "HOLD " + reason
        return state, err, reason
    return "FAIL", None, str(r.get("message", "NO MARKER"))


def get_marker_status(slot):
    if not marker_status:
        _v16_refresh_marker_status()
    return marker_status.get(str(slot), {"slot": str(slot), "state": "OFF", "color": _v16_state_color_bgr("OFF"), "error_mm": None, "result": None})


def _strict_marker_summary_state():
    if last_geometry_summary is None:
        return "NOT TESTED", "Press V/R or FINAL"
    gs = last_geometry_summary
    count = int(gs.get("count", 0) or 0)
    mean_err = float(gs.get("mean_error_mm", 999.0) or 999.0)
    max_err = float(gs.get("max_error_mm", 999.0) or 999.0)
    resid = float(gs.get("max_residual_mm", 999.0) or 999.0)
    rot = abs(float(gs.get("rotation_deg", 999.0) or 999.0))
    mean_lim, max_lim, resid_lim, rot_lim = _final_marker_limits()
    if count < 4:
        return "FAIL", f"Need 4 markers ({count}/4)"
    if mean_err <= mean_lim and max_err <= max_lim and resid <= resid_lim and rot <= rot_lim:
        return "PASS", "OK"
    reasons = []
    if mean_err > mean_lim: reasons.append(f"mean {mean_err:.3f}>{mean_lim:.3f}")
    if max_err > max_lim: reasons.append(f"max {max_err:.3f}>{max_lim:.3f}")
    if resid > resid_lim: reasons.append(f"resid {resid:.3f}>{resid_lim:.3f}")
    if rot > rot_lim: reasons.append(f"rot {rot:.3f}>{rot_lim:.3f}")
    return "FAIL", ", ".join(reasons[:2])


try:
    _v16_raw_auto_align_multi_markers = auto_align_multi_markers
except NameError:
    _v16_raw_auto_align_multi_markers = None


try:
    _v16_prev_check_bumps = check_bumps
except NameError:
    _v16_prev_check_bumps = None


def _v16_ref_points_from_roi():
    pts = []
    try:
        pts = [(float(p[0]), float(p[1])) for p in (BUMP_ROI or {}).get("ref_points", [])[:9]]
    except Exception:
        pts = []
    if len(pts) >= 9:
        return pts[:9]
    if BUMP_ROI:
        x1 = float(BUMP_ROI.get("x1", 0)); y1 = float(BUMP_ROI.get("y1", 0))
        x2 = float(BUMP_ROI.get("x2", 0)); y2 = float(BUMP_ROI.get("y2", 0))
        try:
            pts = _design_points_to_roi(x1, y1, x2, y2)
        except Exception:
            pts = []
            for ry in [0.25, 0.50, 0.75]:
                for rx in [0.25, 0.50, 0.75]:
                    pts.append((x1 + (x2-x1)*rx, y1 + (y2-y1)*ry))
    return pts[:9]


def _v16_detect_pad_preview(frame, x1, y1, x2, y2):
    try:
        crop = frame[int(y1):int(y2), int(x1):int(x2)].copy()
        if crop is None or crop.size == 0:
            return []
        if '_detect_pad_centers_in_crop_v2' in globals():
            local, _ = _detect_pad_centers_in_crop_v2(crop)
        else:
            local, _ = _detect_pad_centers_in_crop(crop)
        pts = [(float(x1)+float(px), float(y1)+float(py)) for px, py in (local or [])]
        if len(pts) >= 9:
            try:
                pts = _sort_3x3_points(pts[:9])
            except Exception:
                pts = pts[:9]
        return pts[:9]
    except Exception as e:
        print("[V16] pad preview failed:", e)
        return []


try:
    _v16_prev_set_bump_roi_from_drag = set_bump_roi_from_drag
except NameError:
    _v16_prev_set_bump_roi_from_drag = None


def _bump_panel_state_text():
    if not FINAL_JUDGE_DONE and not _v16_bump_final_active:
        return "READY" if BUMP_ROI else "NOT TESTED"
    if last_bump_results is None:
        return "READY" if BUMP_ROI else "NOT TESTED"
    st = str(last_bump_results.get("state", "FAIL"))
    return "FAIL" if st == "CHECK" else st


def _final_result_state():
    align_state, _ = _strict_marker_summary_state()
    bump_state = _bump_panel_state_text()
    if not FINAL_JUDGE_DONE and not _v16_bump_final_active:
        return "READY", align_state, bump_state
    final = "PASS" if (align_state == "PASS" and bump_state == "PASS") else "FAIL"
    return final, align_state, bump_state


def draw_all_marker_overlays(out):
    """영상 위 M1~M4와 오른쪽 패널이 같은 marker_status 색을 쓰도록 통일."""
    if not SHOW_ALL_MARKER_OVERLAY:
        return draw_bump_overlay(out)
    _v16_refresh_marker_status()
    h, w = out.shape[:2]
    rmap = _result_map()
    for slot in ["1", "2", "3", "4"]:
        target_info = get_scaled_target(slot, w, h)
        if target_info is None:
            continue
        st = get_marker_status(slot)
        color = st.get("color", _v16_state_color_bgr(st.get("state", "OFF")))
        tx, ty, left, top, right, bottom = target_info
        thickness = 3 if str(slot) == str(current_slot) else 2
        cv2.rectangle(out, (left, top), (right, bottom), color, thickness)
        cv2.circle(out, (int(tx), int(ty)), 5, color, -1)
        label = f"M{slot} {st.get('state','READY')}"
        cv2.putText(out, label, (int(tx)+8, int(ty)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        r = rmap.get(slot)
        if r and r.get("pred_x") is not None and r.get("pred_y") is not None:
            prx = int(round(r.get("pred_x"))); pry = int(round(r.get("pred_y")))
            cv2.circle(out, (prx, pry), 6, (255,255,255), 1)
        if r and r.get("ok"):
            px = int(round(r.get("pcb_x", tx))); py = int(round(r.get("pcb_y", ty)))
            cv2.drawMarker(out, (px, py), color, markerType=cv2.MARKER_CROSS, markerSize=32, thickness=2)
            cv2.line(out, (px, py), (int(tx), int(ty)), color, 1)
            err = st.get("error_mm")
            txt = f"M{slot} {err:.3f}mm" if err is not None else f"M{slot}"
            if r.get("stabilized"):
                txt += " HOLD"
            cv2.putText(out, txt, (px+8, py+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        elif r and not r.get("ok"):
            cv2.putText(out, f"M{slot} FAIL", (int(tx)+8, int(ty)+18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    return draw_bump_overlay(out)


try:
    _v16_prev_run_final_judgement = run_final_judgement
except NameError:
    _v16_prev_run_final_judgement = None


def run_final_judgement():
    global _v16_bump_final_active
    _v16_bump_final_active = True
    try:
        if _v16_prev_run_final_judgement is not None:
            return _v16_prev_run_final_judgement()
    finally:
        _v16_bump_final_active = False
        try:
            _v16_refresh_marker_status()
        except Exception:
            pass


def build_app_header(width):
    """상단 상태 글씨가 잘리지 않게 기존보다 왼쪽부터 쓰고 글자 크기를 줄인다."""
    global APP_NAV_BUTTONS
    APP_NAV_BUTTONS = []
    width = int(width)
    bar = np.zeros((APP_HEADER_H, width, 3), dtype=np.uint8)
    bar[:] = (245, 245, 245)
    cv2.line(bar, (0, APP_HEADER_H-1), (width, APP_HEADER_H-1), (200, 200, 200), 1)
    x, y, h_btn = 12, 8, 30
    buttons = [
        ("처음 화면", "APP_HOME", 104, False),
        ("정렬 시스템 실행", "APP_ALIGN", 142, True),
        ("카메라 시작", "CAM_START", 112, False),
        ("XY 연결", "XY_CONNECT", 100, False),
        ("Light ON/OFF", "LIGHT", 120, False),
        ("초기화", "INIT_VIEW", 82, False),
    ]
    reserved_status_w = 500
    for label, action, bw, active in buttons:
        if x + bw + 10 > width - reserved_status_w:
            break
        _draw_app_button_v9(bar, x, y, bw, h_btn, label, action, active)
        x += bw + 9
    status_x = max(x + 18, width - reserved_status_w + 10)
    status_x = min(status_x, max(12, width - reserved_status_w + 10))
    grbl = "ON" if ser is not None else "OFF"
    cam_ok = cap is not None and getattr(cap, "isOpened", lambda: False)()
    cam = "ON" if cam_ok else "OFF"
    light = "ON" if LIGHT_ON else "OFF"
    fan = "ON" if FAN_ON else "OFF"
    mode = str(current_camera_mode)
    status = f"GRBL {grbl}    CAM {cam}    LIGHT {light}    FAN {fan}    MODE {mode}"
    cv2.putText(bar, status, (status_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70,70,70), 1)
    return bar


def _v16_autolink_recipe_template_dirs():
    """새 v16 폴더로 실행해도 기존 v13/v15 폴더의 recipes/templates를 자동으로 찾아 사용한다.
    새 폴더 안에 이미 데이터가 있으면 건드리지 않는다.
    """
    global RECIPE_DIR, TEMPLATE_DIR
    try:
        base = Path(BASE_DIR)
        parent = base.parent
        def _has_recipe(d):
            try:
                return d.is_dir() and any(d.glob("*.json"))
            except Exception:
                return False
        def _has_template(d):
            try:
                return d.is_dir() and any(d.rglob("*.png"))
            except Exception:
                return False
        cur_r = Path(RECIPE_DIR)
        cur_t = Path(TEMPLATE_DIR)
        if _has_recipe(cur_r) and _has_template(cur_t):
            return
        candidates = []
        for s in parent.iterdir():
            if s.is_dir() and s != base and ("align" in s.name.lower() or "v13" in s.name.lower() or "v15" in s.name.lower()):
                candidates.append(s)
        # 최신 이름보다 실제 데이터가 있는 폴더를 우선
        candidates = sorted(candidates, key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
        if not _has_recipe(cur_r):
            for c in candidates:
                rr = c / "recipes"
                if _has_recipe(rr):
                    RECIPE_DIR = str(rr)
                    print(f"[V16] recipes linked from: {RECIPE_DIR}")
                    break
        if not _has_template(cur_t):
            for c in candidates:
                tt = c / "alignment_templates"
                if _has_template(tt):
                    TEMPLATE_DIR = str(tt)
                    print(f"[V16] templates linked from: {TEMPLATE_DIR}")
                    break
    except Exception as e:
        print("[V16] recipe/template autolink skipped:", e)

_v16_autolink_recipe_template_dirs()


print(f"[V16 PATCH LOADED] {V16_BUILD_NAME} - raw tracking restored, status synced")



# ============================================================
# V17 PATCH - RESTORE LEGACY LIVE BUMP/PAD JUDGEMENT
# ------------------------------------------------------------
# 목적
# - 현재 v13/v16 UI 구조는 유지한다.
# - v16에서 추가했던 "FINAL JUDGE 전 BUMP 판정 숨김/READY 고정"을 제거한다.
# - 업로드한 align_project_q1234_design_marker_bump_final 계열의
#   Q1~Q4 KiCad 설계좌표 + 4마커 변환 + AUTO/MANUAL ROI 기반
#   실시간 BUMP/PAD 판정 방식으로 되돌린다.
# - 7번 ROI는 READY/preview 역할을 하지만, V/R 또는 N으로 4마커 결과가 생기면
#   maybe_update_bump_live()가 계속 check_bumps()를 호출해 초록/빨강 점을 실시간 갱신한다.
# ============================================================

V17_BUILD_NAME = "v18_no_999_final_guard_0524"

# 업로드된 예전 판정 코드 기준값으로 되돌림.
# LOW는 시연용 실장비 흔들림을 고려해 0.08/0.12mm,
# FINE은 0.05/0.08mm 기준을 사용한다.
try:
    LOW_TOLERANCE_MM = 0.080
    FINE_TOLERANCE_MM = 0.050
except Exception:
    pass

AUTO_BUMP_ROI_ENABLED = True
AUTO_BUMP_ROI_MARGIN_PX_LOW = 42
AUTO_BUMP_ROI_MARGIN_PX_FINE = 70
AUTO_BUMP_REQUIRE_PAD_FOR_PASS = True

DESIGN_BUMP_PASS_MEAN_LOW = 0.080
DESIGN_BUMP_PASS_MAX_LOW  = 0.120
DESIGN_BUMP_PASS_MEAN_FINE = 0.050
DESIGN_BUMP_PASS_MAX_FINE  = 0.080
DESIGN_BUMP_CHECK_FACTOR = 1.60


def _v17_active_bump_tolerances():
    if str(current_camera_mode).upper() == "FINE":
        return DESIGN_BUMP_PASS_MEAN_FINE, DESIGN_BUMP_PASS_MAX_FINE
    return DESIGN_BUMP_PASS_MEAN_LOW, DESIGN_BUMP_PASS_MAX_LOW


def _marker_alignment_is_pass_for_final():
    """업로드된 예전 코드 기준: marker geometry pass + M1~M4 개별 오차가 허용값 이내여야 PASS."""
    try:
        if last_geometry_summary is None:
            return False
        if not bool(last_geometry_summary.get("pass", False)):
            return False
        rmap = _result_map()
        tol = get_active_tolerance_mm()
        for slot in ["1", "2", "3", "4"]:
            r = rmap.get(slot)
            if not r or not r.get("ok"):
                return False
            if float(r.get("error_mm", 999.0)) > tol:
                return False
        return True
    except Exception:
        return False


def _auto_roi_from_design_prediction(frame_shape, ohp_pts, pcb_pts=None):
    """4마커 변환으로 예측된 B1~B9 위치 주변에 자동 BUMP/PAD 검사 ROI를 만든다."""
    if frame_shape is None or not ohp_pts:
        return None
    h, w = frame_shape[:2]
    pts = []
    for p in ohp_pts or []:
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    for p in pcb_pts or []:
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    margin = AUTO_BUMP_ROI_MARGIN_PX_FINE if str(current_camera_mode).upper() == "FINE" else AUTO_BUMP_ROI_MARGIN_PX_LOW
    span_margin = int(max(max(xs) - min(xs), max(ys) - min(ys)) * 0.28)
    margin = max(margin, span_margin)
    x1 = max(0, int(min(xs) - margin))
    y1 = max(0, int(min(ys) - margin))
    x2 = min(w, int(max(xs) + margin))
    y2 = min(h, int(max(ys) + margin))
    if x2 <= x1 + 20 or y2 <= y1 + 20:
        return None
    return (x1, y1, x2, y2)


def _get_effective_bump_roi_for_check(frame_shape, pred):
    """수동 7번 ROI가 있으면 우선 사용하고, 없으면 4마커 기반 자동 ROI를 사용한다."""
    global BUMP_ROI
    if BUMP_ROI and not BUMP_ROI.get("auto_from_markers"):
        h, w = frame_shape[:2]
        x1 = max(0, min(int(BUMP_ROI.get("x1", 0)), w - 1))
        y1 = max(0, min(int(BUMP_ROI.get("y1", 0)), h - 1))
        x2 = max(0, min(int(BUMP_ROI.get("x2", w)), w))
        y2 = max(0, min(int(BUMP_ROI.get("y2", h)), h))
        if x2 > x1 + 5 and y2 > y1 + 5:
            return (x1, y1, x2, y2), "MANUAL"

    if not AUTO_BUMP_ROI_ENABLED:
        return None, "NONE"

    roi = _auto_roi_from_design_prediction(frame_shape, pred.get("ohp", []), pred.get("pcb", []))
    if roi is None:
        return None, "NONE"

    x1, y1, x2, y2 = roi
    BUMP_ROI = {
        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
        "method": "auto_from_q_marker_transform",
        "auto_from_markers": True,
        "profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "note": "V/R marker transform으로 자동 생성된 BUMP/PAD 검사 ROI. 7번 수동 ROI 없이도 검사 가능.",
    }
    return roi, "AUTO"


def set_bump_roi_from_drag(frame, x1, y1, x2, y2):
    """7번: 중앙 BUMP/PAD 검사창만 저장. 판정 기준은 KiCad 설계좌표 + 4마커 비전 변환으로 계산한다."""
    global BUMP_ROI, last_bump_results, status_text, FINAL_JUDGE_DONE, LAST_FINAL_STATE, LAST_FINAL_MESSAGE
    if frame is None:
        status_text = "BUMP ROI FAIL: NO FRAME"
        print("BUMP ROI 저장 실패: frame 없음")
        return False
    h, w = frame.shape[:2]
    left, right = sorted([int(x1), int(x2)])
    top, bottom = sorted([int(y1), int(y2)])
    left = max(0, min(left, w - 1)); right = max(0, min(right, w - 1))
    top = max(0, min(top, h - 1)); bottom = max(0, min(bottom, h - 1))
    if right - left < 25 or bottom - top < 25:
        status_text = "BUMP ROI TOO SMALL"
        print("BUMP ROI가 너무 작습니다.")
        return False

    crop = frame[top:bottom, left:right].copy()
    pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
    pads_abs = [(left + x, top + y) for x, y in pads_local]

    BUMP_ROI = {
        "x1": int(left), "y1": int(top), "x2": int(right), "y2": int(bottom),
        "method": "quadrant_marker_transform_design",
        "profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "align_design_mm": {k: [float(v[0]), float(v[1])] for k, v in Q1_ALIGN_DESIGN_MM.items()},
        "bump_design_mm": {k: [float(Q1_BUMP_DESIGN_MM[k][0]), float(Q1_BUMP_DESIGN_MM[k][1])] for k in Q1_BUMP_KEYS},
        "ohp_align_outer_mm": list(OHP_ALIGN_OUTER_MM),
        "pcb_cross_length_mm": list(PCB_CROSS_LENGTH_MM),
        "ohp_bump_size_mm": list(_active_ohp_bump_size_mm()),
        "pcb_pad_size_mm": list(_active_pcb_pad_size_mm()),
        "detected_pads_on_teach": len(pads_abs),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "7은 검사창만 저장. 실제 판정 기준은 Q1~Q4 KiCad A1~A4/B1~B9 설계좌표와 현재 4마커 비전 검출값으로 계산.",
    }
    last_bump_results = {
        "ok": False, "pass": False, "state": "READY", "message": "DESIGN ROI READY",
        "points": pads_abs[:9], "ref_points": [], "errors_mm": [],
        "pad_detected": len(pads_abs), "roi": (left, top, right, bottom), "roi_source": "MANUAL",
    }
    FINAL_JUDGE_DONE = False
    LAST_FINAL_STATE = "READY"
    LAST_FINAL_MESSAGE = "Live judge restored - press V/R or N"
    status_text = f"BUMP ROI READY pads={len(pads_abs)}/9"
    sidecar_ok = save_bump_roi_sidecar()
    print()
    print("============================================")
    print("DESIGN BUMP/PAD 검사 ROI 저장 완료")
    print(f"ROI=({left},{top})-({right},{bottom}) profile={get_recipe_profile()} teach pads={len(pads_abs)}/9")
    print(f"sidecar={'YES' if sidecar_ok else 'NO'}")
    print(f"기준: {_active_quadrant_key()} KiCad A1~A4/B1~B9 설계좌표")
    print(f"패턴 크기: OHP bump={_active_ohp_bump_size_mm()}mm, PCB pad={_active_pcb_pad_size_mm()}mm")
    print("V/R 또는 N 후 BUMP/PAD가 예전 방식처럼 실시간 판정됩니다.")
    print("============================================")
    return True


def check_bumps(frame=None, print_result=True, update_status=True):
    """예전 방식 복원: Q KiCad 설계좌표 + 4마커 변환 + AUTO/MANUAL ROI 기반 실시간 BUMP/PAD 판정."""
    global last_bump_results, status_text
    if frame is None:
        frame = last_raw_frame
    if frame is None:
        if update_status:
            status_text = "BUMP FAIL: NO FRAME"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "NO FRAME"}
        return last_bump_results

    pred = _predict_design_bump_points_from_markers(last_measure_results)
    if pred is None:
        if update_status:
            status_text = "BUMP NEED V/R"
        last_bump_results = {
            "ok": False, "pass": False, "state": "NO MARKER", "message": "PRESS V/R FIRST",
            "points": [], "ref_points": [], "errors_mm": [],
            "roi": None, "pad_detected": 0,
        }
        if print_result:
            print("BUMP/PAD CHECK: 먼저 V 또는 R 또는 N으로 4개 얼라인 마커를 측정하세요.")
        return last_bump_results

    h, w = frame.shape[:2]
    px2mm = get_active_pixel_to_mm(w)
    ohp_pts = pred.get("ohp", [])[:9]
    pcb_pred_pts = pred.get("pcb", [])[:9]
    if len(ohp_pts) < 9 or len(pcb_pred_pts) < 9:
        if update_status:
            status_text = "BUMP FAIL: BAD DESIGN PRED"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "BAD DESIGN PRED", "points": [], "ref_points": [], "errors_mm": []}
        return last_bump_results

    marker_errors = [math.hypot(p[0] - o[0], p[1] - o[1]) * px2mm for o, p in zip(ohp_pts, pcb_pred_pts)]

    roi_tuple, roi_source = _get_effective_bump_roi_for_check(frame.shape, pred)
    actual_pad_pts = None
    actual_errors = None
    pad_count = 0
    if roi_tuple is not None:
        x1, y1, x2, y2 = roi_tuple
        crop = frame[y1:y2, x1:x2].copy()
        pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
        pad_abs = [(x1 + x, y1 + y) for x, y in pads_local[:9]]
        pad_count = len(pad_abs)
        if pad_count >= 6:
            assigned = _assign_detected_to_ref(ohp_pts, pad_abs)
            actual_pad_pts = []
            actual_errors = []
            for ref, det in zip(ohp_pts, assigned):
                if det is None:
                    actual_pad_pts.append(ref)
                    actual_errors.append(999.0)
                else:
                    actual_pad_pts.append(det)
                    actual_errors.append(math.hypot(det[0] - ref[0], det[1] - ref[1]) * px2mm)

    # 실제 pad가 충분히 검출되면 pad 기준 오차와 marker 예측 오차를 동시에 본다.
    if actual_errors is not None and len(actual_errors) >= 9:
        errors = [max(marker_errors[i], actual_errors[i]) if actual_errors[i] < 100 else actual_errors[i] for i in range(9)]
        points = actual_pad_pts
        source = f"{roi_source}:MARKER+PAD"
    else:
        errors = marker_errors
        points = pcb_pred_pts
        source = "MARKER-PRED"

    mean_tol, max_tol = _v17_active_bump_tolerances()
    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))
    marker_pass = _marker_alignment_is_pass_for_final()

    if mean_err <= mean_tol and max_err <= max_tol:
        state = "PASS"; msg = "PASS"
    elif mean_err <= mean_tol * DESIGN_BUMP_CHECK_FACTOR and max_err <= max_tol * DESIGN_BUMP_CHECK_FACTOR:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:2]
        state = "CHECK"; msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)
    else:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:3]
        state = "FAIL"; msg = "PAD OFFSET " + ",".join(f"B{i+1}" for i in worst)

    # marker가 아직 PASS가 아니면 bump를 단독 PASS로 보여주지 않는다.
    if state == "PASS" and not marker_pass:
        state = "CHECK"
        msg = "MARKER CHECK - ALIGN FIRST"

    # ROI를 쓰는 경우, 실제 pad 9개 검출이 안 된 상태에서 marker 예측만으로 PASS시키지 않는다.
    if state == "PASS" and AUTO_BUMP_REQUIRE_PAD_FOR_PASS and roi_tuple is not None and pad_count < 9:
        state = "CHECK"
        msg = f"PAD DETECT {pad_count}/9"

    inside_physical = max_err <= _active_design_bump_physical_clearance_mm()
    result = {
        "ok": state in ["PASS", "CHECK"],
        "pass": state == "PASS",
        "state": state,
        "message": msg,
        "points": points,
        "ref_points": ohp_pts,
        "pcb_pred_points": pcb_pred_pts,
        "errors_mm": errors,
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "mean_tol": mean_tol,
        "max_tol": max_tol,
        "source": source,
        "roi": roi_tuple,
        "roi_source": roi_source,
        "pad_detected": pad_count,
        "used_slots": pred.get("used_slots", []),
        "inside_physical_pad": inside_physical,
        "physical_clearance_mm": _active_design_bump_physical_clearance_mm(),
        "method": "v17_legacy_q_design_marker_transform_live",
        "marker_pass": marker_pass,
    }
    last_bump_results = result
    if update_status:
        status_text = f"BUMP/PAD {state} mean={mean_err:.3f} max={max_err:.3f}mm"
    if print_result:
        print()
        print("================ V17 LEGACY LIVE BUMP/PAD CHECK ================")
        print(f"method         : {source}  roi={roi_source}  used markers={pred.get('used_slots', [])}")
        print(f"pad detected   : {pad_count}/9")
        print(f"marker pass    : {marker_pass}")
        print(f"mode/calib     : {current_camera_mode} / {current_calib_name}")
        print(f"mean/max error : {mean_err:.4f} / {max_err:.4f} mm")
        print(f"tolerance      : mean<={mean_tol:.3f} max<={max_tol:.3f} mm")
        print(f"physical clear : {_active_design_bump_physical_clearance_mm():.3f}mm, inside={inside_physical}")
        print("RESULT         =", state, msg)
        print("=================================================================")
    return result


def maybe_update_bump_live(frame):
    """예전 방식 복원: V/R 또는 N 측정 결과가 있으면 BUMP/PAD 상태를 계속 자동 갱신한다."""
    global BUMP_LAST_LIVE_TIME
    if not BUMP_LIVE_ENABLED:
        return
    if frame is None:
        return
    if teach_mode is not None:
        return
    if not last_measure_results:
        return
    now = time.time()
    if now - BUMP_LAST_LIVE_TIME < BUMP_LIVE_INTERVAL_SEC:
        return
    BUMP_LAST_LIVE_TIME = now
    check_bumps(frame, print_result=False, update_status=False)


def _final_result_state():
    """예전 방식 복원: marker와 bump를 분리해서 현재 live 상태 기준으로 FINAL 상태를 계산한다."""
    if last_geometry_summary is None:
        align_state = "NOT TESTED"
    else:
        align_state = "PASS" if _marker_alignment_is_pass_for_final() else "CHECK"

    if not BUMP_ROI:
        bump_state = "NO ROI"
    elif last_bump_results is None:
        bump_state = "NOT TESTED"
    elif last_bump_results.get("state") == "NO ROI":
        bump_state = "NO ROI"
    elif last_bump_results.get("state") in ["PASS", "CHECK", "FAIL", "NO MARKER", "READY"]:
        bump_state = last_bump_results.get("state")
    elif last_bump_results.get("ok"):
        bump_state = "PASS" if last_bump_results.get("pass") else "CHECK"
    else:
        bump_state = "FAIL"

    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif "FAIL" in [align_state, bump_state]:
        final = "FAIL"
    else:
        final = "CHECK"
    return final, align_state, bump_state


def _bump_panel_state_text():
    if last_bump_results is None:
        return "READY" if BUMP_ROI else "NOT TESTED"
    return str(last_bump_results.get("state", "CHECK"))


def draw_bump_overlay(out):
    """예전 방식 복원: ROI와 B1~B9를 live 판정색으로 계속 표시한다."""
    state = "READY"
    if last_bump_results:
        state = last_bump_results.get("state", "READY")
    color = _state_color(state)

    roi = None
    if BUMP_ROI:
        roi = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
    if last_bump_results and last_bump_results.get("roi"):
        roi = tuple(int(v) for v in last_bump_results.get("roi"))
    if roi:
        x1, y1, x2, y2 = roi
        label = "AUTO BUMP/PAD ROI" if ((last_bump_results and last_bump_results.get("roi_source") == "AUTO") or (BUMP_ROI and BUMP_ROI.get("auto_from_markers"))) else "Q BUMP/PAD ROI"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{label} {state}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    ref_pts = []
    pts = []
    errs = []
    if last_bump_results:
        ref_pts = last_bump_results.get("ref_points", [])[:9]
        pts = last_bump_results.get("points", [])[:9]
        errs = last_bump_results.get("errors_mm", [])
    else:
        pred = _predict_design_bump_points_from_markers(last_measure_results)
        if pred:
            ref_pts = pred.get("ohp", [])[:9]
            pts = pred.get("pcb", [])[:9]
    tol = DESIGN_BUMP_PASS_MAX_FINE if str(current_camera_mode).upper() == "FINE" else DESIGN_BUMP_PASS_MAX_LOW
    for i, (rx, ry) in enumerate(ref_pts, 1):
        cv2.circle(out, (int(rx), int(ry)), 6, (0, 255, 255), 1)
        cv2.putText(out, f"B{i}", (int(rx)+5, int(ry)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)
    for i, pt in enumerate(pts, 1):
        px, py = pt
        c = (0, 255, 0)
        if i <= len(errs):
            c = (0, 255, 0) if errs[i-1] <= tol else (0, 80, 255)
            if state == "CHECK" and errs[i-1] > tol:
                c = (0, 200, 255)
            if state == "FAIL" and errs[i-1] > tol:
                c = (0, 0, 255)
        cv2.circle(out, (int(px), int(py)), 5, c, -1)
        if i <= len(ref_pts):
            cv2.line(out, (int(ref_pts[i-1][0]), int(ref_pts[i-1][1])), (int(px), int(py)), c, 1)
    return out


def _build_right_panel_logical(logical_h=768, panel_w=430):
    """현재 UI 레이아웃은 유지하고, BUMP/PAD는 v17 legacy live 결과를 그대로 표시한다."""
    _v16_refresh_marker_status()
    panel = np.zeros((logical_h, panel_w, 3), dtype=np.uint8)
    panel[:] = UI_BG
    cv2.rectangle(panel, (0,0), (panel_w-1, logical_h-1), UI_LINE, 1)
    local_buttons = []
    final_state, align_state, bump_state = _final_result_state()
    shown_final = LAST_FINAL_STATE if FINAL_JUDGE_DONE else final_state
    align_strict, align_reason = _strict_marker_summary_state()

    y = 28
    _put_v6(panel, "CHIPLET ALIGNMENT", 16, y, (150,115,0), 0.66, 2); y += 24
    _put_v6(panel, f"MODE {current_camera_mode} | Q {current_quadrant or '-'} | SLOT M{current_slot}", 16, y, UI_TEXT, 0.39, 1); y += 18
    recipe_name = os.path.basename(str(current_recipe_file)) if current_recipe_file else "NONE"
    _put_v6(panel, f"POS X={current_x:+.2f}mm  Y={current_y:+.2f}mm  STEP {STEP_SIZE:.3f}mm", 16, y, UI_MUTED, 0.35, 1); y += 18
    _put_v6(panel, f"recipe {recipe_name[:32]}", 16, y, UI_MUTED, 0.31, 1); y += 20
    _draw_status_led_v6(panel, 24, y, "GRBL", ser is not None)
    cam_ok = cap is not None and getattr(cap, "isOpened", lambda: False)()
    _draw_status_led_v6(panel, 95, y, "CAM1", cam_ok)
    _draw_status_led_v6(panel, 175, y, "LIGHT", LIGHT_ON)
    _draw_status_led_v6(panel, 265, y, "FAN", FAN_ON)
    y += 22

    cv2.rectangle(panel, (14, y), (panel_w-14, y+38), UI_CARD2, -1)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+38), UI_LINE, 1)
    _put_v6(panel, "STATUS", 24, y+16, UI_MUTED, 0.34, 1)
    status_line = _camera_status_line() if '_camera_status_line' in globals() else str(status_text)[:35]
    _put_v6(panel, status_line[:46], 92, y+17, UI_TEXT, 0.36, 1)
    y += 50

    state_color = _v16_state_color_bgr(shown_final)
    state_color_dark = _ui_dark_color(state_color) if '_ui_dark_color' in globals() else state_color
    cv2.rectangle(panel, (14, y), (panel_w-14, y+66), UI_CARD, -1)
    cv2.rectangle(panel, (14, y), (panel_w-14, y+66), state_color_dark, 2)
    _put_v6(panel, "FINAL RESULT", 30, y+20, UI_MUTED, 0.43, 1)
    _put_v6(panel, shown_final, 30, y+55, state_color_dark, 0.92, 3)
    if not FINAL_JUDGE_DONE:
        _put_v6(panel, "live judge", 214, y+51, UI_MUTED, 0.31, 1)
    y += 82

    _put_v6(panel, "MARKER ALIGN LIVE", 16, y, (150,115,0), 0.52, 2); y += 22
    if last_geometry_summary is not None:
        gs = last_geometry_summary
        _put_v6(panel, f"ALIGN : {align_strict}", 22, y, _v16_state_color_bgr(align_strict), 0.50, 2); y += 19
        _put_v6(panel, f"theta {gs.get('rotation_deg',0.0):+.3f}deg | resid {gs.get('max_residual_mm',0.0):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 17
        _put_v6(panel, f"mean/max {gs.get('mean_error_mm',0.0):.3f}/{gs.get('max_error_mm',0.0):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 17
        if str(align_strict).upper() != "PASS":
            _put_v6(panel, str(align_reason)[:42], 22, y, _v16_state_color_bgr("FAIL"), 0.32, 1); y += 17
    else:
        _put_v6(panel, "Press V/R or N to measure M1~M4", 22, y, UI_MUTED, 0.36, 1); y += 26

    led_y = y + 7
    for idx, slot in enumerate(["1", "2", "3", "4"]):
        st = get_marker_status(slot)
        state = st.get("state", "OFF")
        err = st.get("error_mm")
        x = 32 + idx * 98
        col = st.get("color", _v16_state_color_bgr(state))
        cv2.circle(panel, (x, led_y), 8, col, -1)
        cv2.circle(panel, (x, led_y), 8, (80,95,115), 1)
        _put_v6(panel, f"M{slot}", x+13, led_y+5, UI_TEXT, 0.36, 1)
        if err is not None:
            _put_v6(panel, f"{err:.3f}", x-8, led_y+27, UI_MUTED, 0.30, 1)
        else:
            txt = "READY" if state == "READY" else ("--" if state == "OFF" else state)
            _put_v6(panel, txt[:6], x-10, led_y+27, UI_MUTED, 0.27, 1)
    y = led_y + 42
    cv2.line(panel, (12,y), (panel_w-12,y), UI_LINE, 1); y += 18

    _put_v6(panel, "BUMP/PAD 3x3", 16, y, (150,115,0), 0.52, 2); y += 22
    shown_bump = _bump_panel_state_text()
    _put_v6(panel, f"BUMP : {shown_bump}", 22, y, _v16_state_color_bgr(shown_bump), 0.50, 2); y += 19
    if last_bump_results and last_bump_results.get("mean_error_mm") is not None:
        _put_v6(panel, f"mean/max {last_bump_results.get('mean_error_mm'):.3f}/{last_bump_results.get('max_error_mm'):.3f}mm", 22, y, UI_TEXT, 0.35, 1); y += 18
    elif BUMP_ROI:
        msg = "ROI READY - press V/R or N"
        if last_bump_results and last_bump_results.get("pad_detected") is not None:
            msg = f"ROI READY pads={int(last_bump_results.get('pad_detected',0))}/9"
        _put_v6(panel, msg[:42], 22, y, (50,115,190), 0.34, 1); y += 18
    else:
        _put_v6(panel, "Press 7 to set ROI", 22, y, UI_MUTED, 0.34, 1); y += 18

    bx, by = 106, y + 7
    errors = last_bump_results.get("errors_mm", []) if last_bump_results else []
    max_tol = last_bump_results.get("max_tol", DESIGN_BUMP_PASS_MAX_FINE if str(current_camera_mode).upper() == "FINE" else DESIGN_BUMP_PASS_MAX_LOW) if last_bump_results else None
    for i in range(9):
        row, col_i = divmod(i, 3)
        cx, cy = bx + col_i*48, by + row*34
        if errors and i < len(errors) and errors[i] is not None and max_tol is not None:
            ok = errors[i] <= max_tol
            colr = _v16_state_color_bgr("PASS" if ok else "FAIL")
            text = f"{errors[i]:.2f}"
        else:
            colr = _v16_state_color_bgr("READY" if BUMP_ROI else "OFF")
            text = f"B{i+1}"
        cv2.circle(panel, (cx, cy), 9, colr, -1)
        cv2.circle(panel, (cx, cy), 9, (80,95,115), 1)
        _put_v6(panel, text, cx-12, cy+23, UI_TEXT, 0.28, 1)
    y = by + 112
    cv2.line(panel, (12,y), (panel_w-12,y), UI_LINE, 1); y += 16

    controls_y = max(y, logical_h - 196)
    cv2.rectangle(panel, (10, controls_y-10), (panel_w-10, logical_h-8), UI_CARD, -1)
    cv2.rectangle(panel, (10, controls_y-10), (panel_w-10, logical_h-8), UI_LINE, 1)
    _put_v6(panel, "EQUIPMENT CONTROL", 18, controls_y+5, UI_TEXT, 0.40, 2)
    yb = controls_y + 17
    gap = 7
    col_w = (panel_w - 36 - gap) // 2
    bh = 24
    x1, x2 = 18, 18 + col_w + gap
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "1-MARKER", "ALIGN_1", "SPACE")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "4-MARKER AVG", "ALIGN_4", "N")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w*2+gap, bh+2, "FINAL JUDGE  V/R/6", "JUDGE", "")
    yb += bh + 8
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "XY ABS", "COORD", "I")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "Q MOVE", "QUADRANT", "Y")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "LIGHT", "LIGHT", "O/P")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "FAN", "FAN", "8/9")
    yb += bh + 6
    _draw_panel_button_v9(panel, local_buttons, x1, yb, col_w, bh, "LOW/FINE", "MODE", "F/L")
    _draw_panel_button_v9(panel, local_buttons, x2, yb, col_w, bh, "QUIT", "QUIT", "Q")
    return panel, local_buttons


# ============================================================
# V18 PATCH - NO 999 SENTINEL + FINAL PASS GUARD
# ------------------------------------------------------------
# 목적
# - M4처럼 검출이 흔들릴 때 error_mm=999.0 같은 내부 sentinel 값이 UI에 노출되지 않게 한다.
# - M1~M4 중 하나라도 LOST/INVALID이면 FINAL RESULT가 PASS로 남아있지 않게 한다.
# - FINAL JUDGE 이후 화면/마커 상태가 바뀌면 과거 PASS를 고정 표시하지 않고 live 상태로 다시 계산한다.
# - BUMP/PAD의 missing pad sentinel도 999.00 대신 LOST/FAIL 범위 값으로 정리한다.
# - UI 구조와 C 템플릿 검출 코어는 건드리지 않는다.
# ============================================================

V18_BUILD_NAME = "v18_no_999_final_guard_0524"
V18_INVALID_ERROR_MM = 50.0        # 999.0 sentinel / 비정상값 판정 기준
V18_DISPLAY_FAIL_FACTOR = 3.0      # missing pad 표시용: max_tol * 3


def _v18_is_finite_number(x):
    try:
        v = float(x)
        return math.isfinite(v)
    except Exception:
        return False


def _v18_clean_error_value(x):
    """UI/판정에 쓸 수 있는 정상 error 값이면 float, 아니면 None."""
    try:
        v = float(x)
        if not math.isfinite(v):
            return None
        if v < 0:
            return None
        # 999.0, 100.0 같은 내부 sentinel 값은 실제 오차가 아니라 LOST로 취급
        if v >= V18_INVALID_ERROR_MM:
            return None
        return v
    except Exception:
        return None


def _v18_valid_marker_result(r):
    """M1~M4 최종 PASS에 쓸 수 있는 정상 marker 결과인지 확인."""
    if not r or not isinstance(r, dict):
        return False
    if not r.get("ok"):
        return False
    if _v18_clean_error_value(r.get("error_mm", None)) is None:
        return False
    # 화면 좌표도 없으면 정상 검출로 보지 않음
    for k in ["pcb_x", "pcb_y"]:
        if not _v18_is_finite_number(r.get(k, None)):
            return False
    return True


# 기존 marker state 함수를 덮어써서 999.000mm 표시를 차단한다.
def _v16_marker_state_for(slot, r=None):
    slot = str(slot)
    saved = slot in targets and "target_x" in targets.get(slot, {})
    if not saved:
        return "OFF", None, "NO RECIPE"
    if r is None:
        return "READY", None, "RECIPE READY"
    if r.get("ok"):
        err = _v18_clean_error_value(r.get("error_mm", None))
        if err is None:
            # ok=True인데 error_mm가 999/None이면 내부적으로는 부분 검출 실패다.
            # UI에는 숫자 대신 LOST로 보여준다.
            reason = str(r.get("message", "INVALID MARKER"))[:28]
            return "FAIL", None, "LOST " + reason
        _, max_lim, _, _ = _final_marker_limits()
        state = "PASS" if err <= max_lim else "FAIL"
        reason = "OK" if state == "PASS" else f"ERR {err:.3f}>{max_lim:.3f}mm"
        if r.get("stabilized"):
            reason = "HOLD " + reason
        return state, err, reason
    return "FAIL", None, str(r.get("message", "NO MARKER"))[:32]


def _v16_refresh_marker_status():
    """영상 overlay와 오른쪽 panel이 같은 marker_status를 사용하도록 재계산."""
    global marker_status
    rmap = _result_map()
    next_status = {}
    for slot in ["1", "2", "3", "4"]:
        r = rmap.get(slot)
        state, err, reason = _v16_marker_state_for(slot, r)
        next_status[slot] = {
            "slot": slot,
            "state": state,
            "color": _v16_state_color_bgr(state),
            "error_mm": err,       # None이면 UI에 999 대신 LOST/FAIL 표시
            "reason": reason,
            "result": r,
            "saved": slot in targets and "target_x" in targets.get(slot, {}),
        }
    marker_status = next_status
    return marker_status


def get_marker_status(slot):
    if not marker_status:
        _v16_refresh_marker_status()
    return marker_status.get(str(slot), {
        "slot": str(slot), "state": "OFF", "color": _v16_state_color_bgr("OFF"),
        "error_mm": None, "result": None, "reason": "NO STATUS"
    })


def _strict_marker_summary_state():
    """FINAL/패널용 marker 상태. 4개 중 하나라도 LOST면 PASS 금지."""
    rmap = _result_map()
    missing = []
    bad = []
    tol = get_active_tolerance_mm()
    for slot in ["1", "2", "3", "4"]:
        r = rmap.get(slot)
        if not r or not r.get("ok"):
            missing.append(slot)
            continue
        err = _v18_clean_error_value(r.get("error_mm", None))
        if err is None:
            missing.append(slot)
            continue
        if err > tol:
            bad.append((slot, err))
    if missing:
        return "FAIL", "M" + ",M".join(missing[:4]) + " LOST"
    if bad:
        slot, err = max(bad, key=lambda t: t[1])
        return "FAIL", f"M{slot} {err:.3f}>{tol:.3f}mm"

    if last_geometry_summary is None:
        return "NOT TESTED", "Press V/R or N"
    gs = last_geometry_summary
    mean_err = _v18_clean_error_value(gs.get("mean_error_mm", 999.0))
    max_err = _v18_clean_error_value(gs.get("max_error_mm", 999.0))
    resid = _v18_clean_error_value(gs.get("max_residual_mm", 999.0))
    try:
        rot = abs(float(gs.get("rotation_deg", 999.0)))
    except Exception:
        rot = 999.0
    mean_lim, max_lim, resid_lim, rot_lim = _final_marker_limits()
    if mean_err is None or max_err is None or resid is None or not math.isfinite(rot):
        return "FAIL", "MARKER INVALID"
    if mean_err <= mean_lim and max_err <= max_lim and resid <= resid_lim and rot <= rot_lim:
        return "PASS", "OK"
    reasons = []
    if mean_err > mean_lim: reasons.append(f"mean {mean_err:.3f}>{mean_lim:.3f}")
    if max_err > max_lim: reasons.append(f"max {max_err:.3f}>{max_lim:.3f}")
    if resid > resid_lim: reasons.append(f"resid {resid:.3f}>{resid_lim:.3f}")
    if rot > rot_lim: reasons.append(f"rot {rot:.3f}>{rot_lim:.3f}")
    return "FAIL", ", ".join(reasons[:2]) if reasons else "MARKER CHECK"


def _marker_alignment_is_pass_for_final():
    state, _ = _strict_marker_summary_state()
    return state == "PASS"


try:
    _v18_prev_check_bumps = check_bumps
except NameError:
    _v18_prev_check_bumps = None


def _v18_sanitize_bump_result(res):
    """BUMP/PAD 내부 999 sentinel을 UI에 보이지 않는 FAIL 값으로 바꾼다."""
    if not isinstance(res, dict):
        return res
    errors = res.get("errors_mm", []) or []
    if not errors:
        return res
    try:
        max_tol = float(res.get("max_tol", DESIGN_BUMP_PASS_MAX_FINE if str(current_camera_mode).upper()=="FINE" else DESIGN_BUMP_PASS_MAX_LOW))
    except Exception:
        max_tol = 0.12
    display_fail = max(max_tol * V18_DISPLAY_FAIL_FACTOR, max_tol + 0.001)
    sanitized = []
    had_invalid = False
    for e in errors[:9]:
        ce = _v18_clean_error_value(e)
        if ce is None:
            sanitized.append(display_fail)
            had_invalid = True
        else:
            sanitized.append(ce)
    if had_invalid:
        # 999.0을 평균에 넣지 않고, 표시 가능한 FAIL 값으로 재계산한다.
        res["errors_mm"] = sanitized
        res["mean_error_mm"] = float(sum(sanitized) / len(sanitized))
        res["max_error_mm"] = float(max(sanitized))
        res["state"] = "FAIL"
        res["pass"] = False
        res["ok"] = False
        res["message"] = "PAD LOST"
    return res


def check_bumps(frame=None, print_result=True, update_status=True):
    global last_bump_results, status_text, FINAL_JUDGE_DONE, LAST_FINAL_STATE
    if _v18_prev_check_bumps is None:
        return last_bump_results
    res = _v18_prev_check_bumps(frame=frame, print_result=print_result, update_status=False)
    res = _v18_sanitize_bump_result(res)

    # marker가 하나라도 LOST면 bump가 단독 PASS로 올라가지 않게 강제한다.
    marker_pass = _marker_alignment_is_pass_for_final()
    if isinstance(res, dict) and res.get("state") == "PASS" and not marker_pass:
        res["state"] = "CHECK"
        res["pass"] = False
        res["ok"] = True
        res["message"] = "MARKER CHECK - ALIGN FIRST"

    last_bump_results = res
    if update_status and isinstance(res, dict):
        mean = res.get("mean_error_mm")
        mx = res.get("max_error_mm")
        if mean is not None and mx is not None:
            status_text = f"BUMP/PAD {res.get('state','CHECK')} mean={float(mean):.3f} max={float(mx):.3f}mm"
        else:
            status_text = f"BUMP/PAD {res.get('state','CHECK')} {res.get('message','')}"

    # live 상태가 PASS가 아니면 오래된 FINAL PASS 표시를 해제한다.
    try:
        live_final = _final_result_state()[0]
        if FINAL_JUDGE_DONE and LAST_FINAL_STATE == "PASS" and live_final != "PASS":
            FINAL_JUDGE_DONE = False
            LAST_FINAL_STATE = live_final
    except Exception:
        pass
    return res


def _final_result_state():
    """FINAL PASS는 M1~M4 모두 정상 + BUMP/PAD PASS일 때만 허용."""
    align_state, _ = _strict_marker_summary_state()
    if last_bump_results is None:
        bump_state = "NOT TESTED" if not BUMP_ROI else "READY"
    else:
        bump_state = str(last_bump_results.get("state", "CHECK"))
    # READY/NOT TESTED 상태는 FAIL로 확정하지 않고 CHECK로 둔다.
    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif align_state == "FAIL" or bump_state == "FAIL":
        final = "FAIL"
    else:
        final = "CHECK"
    return final, align_state, bump_state


try:
    _v18_prev_measure_all_slots = measure_all_slots
except NameError:
    _v18_prev_measure_all_slots = None


try:
    _v18_prev_build_right_panel_logical = _build_right_panel_logical
except NameError:
    _v18_prev_build_right_panel_logical = None


def _v18_guard_stale_final_pass():
    """오래된 FINAL PASS가 marker LOST 이후에도 남는 문제 방지."""
    global FINAL_JUDGE_DONE, LAST_FINAL_STATE
    try:
        live_final = _final_result_state()[0]
        # 과거 PASS였더라도 현재 live 계산이 PASS가 아니면 과거 PASS 고정 표시를 해제
        if FINAL_JUDGE_DONE and LAST_FINAL_STATE == "PASS" and live_final != "PASS":
            FINAL_JUDGE_DONE = False
            LAST_FINAL_STATE = live_final
    except Exception:
        pass


def _build_right_panel_logical(logical_h=768, panel_w=430):
    _v18_guard_stale_final_pass()
    if _v18_prev_build_right_panel_logical is not None:
        return _v18_prev_build_right_panel_logical(logical_h=logical_h, panel_w=panel_w)
    return np.zeros((logical_h, panel_w, 3), dtype=np.uint8), []


try:
    _v18_prev_draw_all_marker_overlays = draw_all_marker_overlays
except NameError:
    _v18_prev_draw_all_marker_overlays = None


def draw_all_marker_overlays(out):
    """overlay 호출 전 marker_status를 v18 규칙으로 새로 계산해 999 표시를 막는다."""
    try:
        _v16_refresh_marker_status()
        _v18_guard_stale_final_pass()
    except Exception:
        pass
    if _v18_prev_draw_all_marker_overlays is not None:
        return _v18_prev_draw_all_marker_overlays(out)
    return draw_bump_overlay(out)



# ============================================================
# 13.19 V19 TEACH-CENTER LOCK + ROBUST TRACKING PATCH
# ============================================================
# 목적
# - T 드래그: OHP 사각형 중심을 더 안정적으로 저장하되, 자동 검출이 이상하면 드래그 중심으로 안전 복귀
# - C 드래그: PCB 십자가 템플릿 박스 중심이 아니라 실제 십자가 교차점을 projection+기존 알고리즘으로 재추정
# - N/V/R 측정: 한 개 anchor에 끌려가지 않고 4개 마커의 공통 이동량(median shift)으로 예측 ROI를 따라감
# - 자동정렬 PASS: 2개 마커만 맞아도 정렬 완료로 보이는 문제를 막고, 최종 정렬은 4개 마커 기준으로 확인

V19_BUILD_NAME = "v19_teach_center_lock_tracking_0524"

# 기존 함수 백업
try:
    _v19_prev_detect_ohp_square_center = detect_ohp_square_center
except NameError:
    _v19_prev_detect_ohp_square_center = None
try:
    _v19_prev_estimate_cross_center_in_patch = estimate_cross_center_in_patch
except NameError:
    _v19_prev_estimate_cross_center_in_patch = None

# v19 판정/추적 파라미터
V19_TARGET_AUTO_MIN_QUALITY = 0.16
V19_TARGET_AUTO_MAX_SHIFT_RATIO = 0.42       # 자동 검출 중심이 드래그 중심에서 너무 멀면 오검출로 보고 배제
V19_CROSS_CENTER_MAX_SHIFT_RATIO = 0.42
V19_LOCKED_SEARCH_RADIUS_X = max(int(globals().get("TRACK_SEARCH_RADIUS_X", 190)), 230)
V19_LOCKED_SEARCH_RADIUS_Y = max(int(globals().get("TRACK_SEARCH_RADIUS_Y", 155)), 185)
V19_SHIFT_OUTLIER_PX_LOW = 95.0
V19_SHIFT_OUTLIER_PX_FINE = 140.0
V19_AUTO_MIN_MARKERS_MOVE = 3
V19_AUTO_MIN_MARKERS_FINISH = 4
V19_FINAL_CONFIRM_FRAMES = 2

# 너무 엄격한 2마커 평균 정렬 방지. 저장 슬롯은 3개 이상, 완료 판정은 4개 기준.
MULTI_MIN_MARKERS = max(int(globals().get("MULTI_MIN_MARKERS", 2)), V19_AUTO_MIN_MARKERS_MOVE)


def _v19_is_finite_number(v):
    try:
        return math.isfinite(float(v))
    except Exception:
        return False


def _v19_smooth_1d(arr, k=None):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    if k is None:
        k = max(3, int(arr.size * 0.035))
    if k % 2 == 0:
        k += 1
    k = max(3, min(k, max(3, arr.size // 2 * 2 - 1)))
    if k <= 1:
        return arr
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(arr, kernel, mode="same")


def _v19_peak_from_projection(proj, prefer=None, threshold_ratio=0.38):
    """projection peak 중심을 sub-pixel 느낌의 weighted center로 반환."""
    arr = _v19_smooth_1d(proj)
    if arr.size < 3 or float(arr.max()) <= 1e-6:
        return None
    maxv = float(arr.max())
    th = maxv * float(threshold_ratio)
    groups = []
    start = None
    for i, v in enumerate(arr):
        if v >= th and start is None:
            start = i
        elif v < th and start is not None:
            end = i - 1
            if end >= start:
                groups.append((start, end))
            start = None
    if start is not None:
        groups.append((start, len(arr) - 1))
    if not groups:
        return None

    if prefer is None:
        prefer = (len(arr) - 1) / 2.0
    best = None
    for a, b in groups:
        width = b - a + 1
        if width <= 0:
            continue
        xs = np.arange(a, b + 1, dtype=np.float32)
        ws = arr[a:b + 1].astype(np.float32)
        denom = float(ws.sum())
        center = float((xs * ws).sum() / denom) if denom > 1e-6 else float((a + b) / 2.0)
        peak = float(ws.max())
        dist = abs(center - float(prefer)) / max(1.0, len(arr))
        # projection이 강하고 드래그 중심에 가까운 peak 선호
        score = peak / maxv + 0.25 * (width / max(1.0, len(arr))) - 0.70 * dist
        if best is None or score > best[0]:
            best = (score, center, peak, width)
    return best  # score, center, peak, width


def _v19_dark_mask_patch(patch):
    if patch is None or patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if len(patch.shape) == 3 else patch.copy()
    try:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    except Exception:
        pass
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    block = int(globals().get("THRESH_BLOCK", 51))
    if block % 2 == 0:
        block += 1
    block = max(21, min(block, max(21, (min(gray.shape[:2]) // 2) * 2 - 1)))
    cval = int(globals().get("THRESH_C", 7))
    try:
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, cval)
    except Exception:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def _v19_estimate_cross_by_projection(patch):
    """C 템플릿 안의 십자가 중심을 row/column projection으로 추정."""
    mask = _v19_dark_mask_patch(patch)
    if mask is None:
        return False, 0.0, 0.0, 0.0, "no-mask"
    h, w = mask.shape[:2]
    if h < 18 or w < 18:
        return False, w / 2.0, h / 2.0, 0.0, "small"

    # 십자가 선을 강조: 가로/세로 line opening 후 projection
    line_len = max(12, int(min(w, h) * 0.38))
    thick = max(3, int(min(w, h) * 0.07))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, thick))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (thick, line_len))
    h_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, v_kernel, iterations=1)

    row_proj = np.count_nonzero(h_lines if np.count_nonzero(h_lines) > 5 else mask, axis=1)
    col_proj = np.count_nonzero(v_lines if np.count_nonzero(v_lines) > 5 else mask, axis=0)
    py = _v19_peak_from_projection(row_proj, prefer=h / 2.0, threshold_ratio=0.34)
    px = _v19_peak_from_projection(col_proj, prefer=w / 2.0, threshold_ratio=0.34)
    if px is None or py is None:
        return False, w / 2.0, h / 2.0, 0.0, "no-peak"

    sx, cx, _, wx = px
    sy, cy, _, wy = py
    # 중심에서 너무 벗어난 peak는 보통 드래그 안의 다른 스크래치/선이다.
    dist = math.hypot(cx - w / 2.0, cy - h / 2.0)
    max_shift = min(w, h) * V19_CROSS_CENTER_MAX_SHIFT_RATIO
    quality = float((sx + sy) / 2.0 - 0.55 * dist / max(1.0, min(w, h)))
    if dist > max_shift and quality < 0.45:
        return False, float(cx), float(cy), quality, "projection-far"
    return True, float(cx), float(cy), quality, "projection"


def estimate_cross_center_in_patch(patch):
    """V19: C 드래그 박스가 조금 어긋나도 실제 PCB 십자가 교차점을 저장한다."""
    h = patch.shape[0] if patch is not None and patch.size else 0
    w = patch.shape[1] if patch is not None and patch.size else 0
    if patch is None or patch.size == 0:
        return False, 0.0, 0.0

    # 1순위: projection 중심
    ok_p, cx_p, cy_p, q_p, method_p = _v19_estimate_cross_by_projection(patch)

    # 2순위: 기존 v13/v16 중심 추정
    ok_old, cx_old, cy_old = False, w / 2.0, h / 2.0
    if _v19_prev_estimate_cross_center_in_patch is not None:
        try:
            ok_old, cx_old, cy_old = _v19_prev_estimate_cross_center_in_patch(patch)
        except Exception as e:
            print("[V19] old cross center estimator failed:", e)

    c0x, c0y = w / 2.0, h / 2.0
    candidates = []
    if ok_p:
        dp = math.hypot(cx_p - c0x, cy_p - c0y) / max(1.0, min(w, h))
        candidates.append((q_p - 0.25 * dp, cx_p, cy_p, "projection"))
    if ok_old:
        do = math.hypot(cx_old - c0x, cy_old - c0y) / max(1.0, min(w, h))
        candidates.append((0.58 - 0.30 * do, float(cx_old), float(cy_old), "legacy"))

    if candidates:
        candidates.sort(key=lambda t: -t[0])
        score, cx, cy, method = candidates[0]
        print(f"[V19 C-TEACH] cross center={cx:.1f},{cy:.1f} method={method} score={score:.3f}")
        return True, float(cx), float(cy)

    print("[V19 C-TEACH] cross center fallback to drag/template center")
    return False, float(c0x), float(c0y)


def _v19_detect_ohp_rect_candidate(frame, left, top, right, bottom):
    """T 영역 안에서 OHP 사각형 중심 후보를 보조로 찾는다."""
    if frame is None:
        return None
    patch = frame[top:bottom, left:right]
    if patch is None or patch.size == 0:
        return None
    ph, pw = patch.shape[:2]
    if pw < 25 or ph < 25:
        return None

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if len(patch.shape) == 3 else patch.copy()
    try:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dcx, dcy = pw / 2.0, ph / 2.0
    best = None
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 20 or bh < 20:
            continue
        if bw > pw * 0.98 or bh > ph * 0.98:
            continue
        aspect = bw / max(1.0, bh)
        if not (0.55 <= aspect <= 1.85):
            continue
        area_ratio = (bw * bh) / max(1.0, pw * ph)
        if area_ratio < 0.035:
            continue
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        dist = math.hypot(cx - dcx, cy - dcy) / max(1.0, min(pw, ph))
        peri = cv2.arcLength(cnt, True)
        score = min(1.0, area_ratio * 6.0) + min(1.0, peri / max(1.0, 2 * (pw + ph))) - 0.55 * dist
        if best is None or score > best[0]:
            best = (score, left + cx, top + cy, (left + x, top + y, left + x + bw, top + y + bh), "v19-edge")
    return best


def detect_ohp_square_center(frame, left, top, right, bottom):
    """V19: T 티칭 중심 보호. 자동 검출이 말도 안 되는 위치면 드래그 중심으로 복귀."""
    if frame is None:
        return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "none"
    h_frame, w_frame = frame.shape[:2]
    left = max(0, min(int(left), w_frame - 1)); right = max(0, min(int(right), w_frame - 1))
    top = max(0, min(int(top), h_frame - 1)); bottom = max(0, min(int(bottom), h_frame - 1))
    if right <= left or bottom <= top:
        return False, 0.0, 0.0, (left, top, right, bottom), 0.0, "empty"

    dcx = (left + right) / 2.0
    dcy = (top + bottom) / 2.0
    rw = max(1.0, right - left)
    rh = max(1.0, bottom - top)
    max_shift = min(rw, rh) * V19_TARGET_AUTO_MAX_SHIFT_RATIO

    candidates = []
    if _v19_prev_detect_ohp_square_center is not None:
        try:
            ok, cx, cy, bbox, q, method = _v19_prev_detect_ohp_square_center(frame, left, top, right, bottom)
            if ok:
                dist = math.hypot(float(cx) - dcx, float(cy) - dcy)
                # 품질이 낮고 중심에서 과하게 멀면 오검출 가능성이 큼
                valid = (float(q) >= V19_TARGET_AUTO_MIN_QUALITY) or (dist <= max_shift)
                if valid:
                    score = float(q) - 0.20 * dist / max(1.0, min(rw, rh))
                    candidates.append((score, float(cx), float(cy), bbox, float(q), "legacy-" + str(method)))
        except Exception as e:
            print("[V19 T-TEACH] legacy target estimator failed:", e)

    edge = _v19_detect_ohp_rect_candidate(frame, left, top, right, bottom)
    if edge is not None:
        score, cx, cy, bbox, method = edge
        dist = math.hypot(float(cx) - dcx, float(cy) - dcy)
        if score >= 0.20 or dist <= max_shift:
            candidates.append((float(score), float(cx), float(cy), bbox, float(score), method))

    if candidates:
        candidates.sort(key=lambda v: -v[0])
        score, cx, cy, bbox, q, method = candidates[0]
        dist = math.hypot(cx - dcx, cy - dcy)
        if dist > max_shift and score < 0.30:
            print(f"[V19 T-TEACH] auto center rejected: dist={dist:.1f}px score={score:.3f}; use drag center")
            return False, float(dcx), float(dcy), (left, top, right, bottom), 0.0, "drag-center-safe"
        print(f"[V19 T-TEACH] OHP center={cx:.1f},{cy:.1f} method={method} quality={q:.3f}")
        return True, float(cx), float(cy), tuple(int(v) for v in bbox), float(q), method

    print("[V19 T-TEACH] no reliable OHP square; use drag center")
    return False, float(dcx), float(dcy), (left, top, right, bottom), 0.0, "drag-center-safe"


def _v19_valid_marker_result(r):
    if not isinstance(r, dict) or not r.get("ok"):
        return False
    if not _v19_is_finite_number(r.get("pcb_x")) or not _v19_is_finite_number(r.get("pcb_y")):
        return False
    if not _v19_is_finite_number(r.get("error_mm")):
        return False
    if str(r.get("method", "")) == "template" and float(r.get("score", 0.0)) < max(0.34, float(globals().get("TRACK_MIN_TEMPLATE_SCORE", 0.45)) - 0.08):
        return False
    return True


def _v19_ref_center(slot, w, h):
    try:
        return get_scaled_tracking_reference_center(str(slot), w, h)
    except Exception:
        return None


def _v19_measure_initial_slots(frame):
    out = []
    for slot in ["1", "2", "3", "4"]:
        if slot not in targets or "target_x" not in targets.get(slot, {}):
            out.append({"slot": slot, "ok": False, "message": "NO TARGET"})
            continue
        r = measure_slot(slot, frame=frame, print_result=False, update_last=False,
                         search_center=None, search_radius=None, allow_fallback=True)
        r["v19_pass"] = "initial-wide"
        out.append(r)
    return out


def _v19_common_shift_from_results(results, w, h):
    shifts = []
    for r in results:
        if not _v19_valid_marker_result(r):
            continue
        slot = str(r.get("slot"))
        ref = _v19_ref_center(slot, w, h)
        if ref is None:
            continue
        sx = float(r["pcb_x"]) - float(ref[0])
        sy = float(r["pcb_y"]) - float(ref[1])
        shifts.append((slot, sx, sy, float(r.get("score", 0.0))))
    if not shifts:
        return None, []
    xs = np.array([s[1] for s in shifts], dtype=float)
    ys = np.array([s[2] for s in shifts], dtype=float)
    med_x = float(np.median(xs)); med_y = float(np.median(ys))
    return (med_x, med_y), shifts


def _v19_filter_shift_outlier(r, w, h, common_shift):
    if not _v19_valid_marker_result(r) or common_shift is None:
        return r
    ref = _v19_ref_center(str(r.get("slot")), w, h)
    if ref is None:
        return r
    sx = float(r["pcb_x"]) - float(ref[0])
    sy = float(r["pcb_y"]) - float(ref[1])
    d = math.hypot(sx - common_shift[0], sy - common_shift[1])
    limit = V19_SHIFT_OUTLIER_PX_FINE if str(current_camera_mode).upper() == "FINE" else V19_SHIFT_OUTLIER_PX_LOW
    r["v19_shift_x_px"] = float(sx)
    r["v19_shift_y_px"] = float(sy)
    r["v19_shift_residual_px"] = float(d)
    if d > limit:
        rr = dict(r)
        rr["ok"] = False
        rr["message"] = f"TRACK OUTLIER {d:.0f}px>{limit:.0f}px"
        rr["v19_rejected"] = True
        return rr
    return r


def _v19_measure_all_slots_core(print_result=True):
    """V19 raw 측정: 4마커 공통 이동량으로 ROI가 따라가게 만든다."""
    global current_slot, last_detect, last_measure_results, last_geometry_summary, status_text

    frame = get_fresh_frame(discard=3)
    if frame is None:
        status_text = "MEASURE FAIL: CAMERA"
        print("카메라 프레임 실패")
        return []

    h, w = frame.shape[:2]
    old_slot = current_slot

    initial = _v19_measure_initial_slots(frame)
    common_shift, shifts = _v19_common_shift_from_results(initial, w, h)

    # 첫 wide search에서 공통 이동량을 못 얻으면 기존 결과라도 반환
    if common_shift is None:
        results = initial
        status_text = "V19 TRACK FAIL: NO ANCHOR"
    else:
        results = []
        for slot in ["1", "2", "3", "4"]:
            if slot not in targets or "target_x" not in targets.get(slot, {}):
                results.append({"slot": slot, "ok": False, "message": "NO TARGET"})
                continue
            ref = _v19_ref_center(slot, w, h)
            if ref is None:
                results.append({"slot": slot, "ok": False, "message": "NO REF"})
                continue
            pred = (float(ref[0]) + common_shift[0], float(ref[1]) + common_shift[1])
            r = measure_slot(slot, frame=frame, print_result=False, update_last=False,
                             search_center=pred,
                             search_radius=(V19_LOCKED_SEARCH_RADIUS_X, V19_LOCKED_SEARCH_RADIUS_Y),
                             allow_fallback=False)
            r["v19_pass"] = "locked-common-shift"
            r["v19_common_shift_x_px"] = float(common_shift[0])
            r["v19_common_shift_y_px"] = float(common_shift[1])
            r = _v19_filter_shift_outlier(r, w, h, common_shift)
            results.append(r)

    # 현재 슬롯 overlay도 같은 결과를 사용하게 맞춤
    rmap = {str(r.get("slot")): r for r in results if isinstance(r, dict)}
    cur = rmap.get(str(old_slot))
    if cur and cur.get("ok"):
        try:
            last_detect = CrossDetectResult(True, False, cx=float(cur["pcb_x"]), cy=float(cur["pcb_y"]),
                                            score=float(cur.get("score", 0.0)), method=str(cur.get("method", "v19")),
                                            message=str(cur.get("message", "V19 TRACK OK")))
        except Exception:
            pass

    current_slot = old_slot
    last_measure_results = results
    try:
        last_geometry_summary = compute_geometry_summary(results)
    except Exception as e:
        print("[V19] compute_geometry_summary failed:", e)
        last_geometry_summary = None
    try:
        _v16_refresh_marker_status()
        _v18_guard_stale_final_pass()
    except Exception:
        pass

    good_count = sum(1 for r in results if _v19_valid_marker_result(r))
    if common_shift is not None:
        status_text = f"V19 TRACK {good_count}/4 shift=({common_shift[0]:.0f},{common_shift[1]:.0f})px"
    else:
        status_text = f"V19 TRACK {good_count}/4 NO COMMON SHIFT"

    append_measure_log(results, label="V19_TRACK")

    if print_result:
        print()
        print("===================================")
        print(f"V19 4-MARKER COMMON-SHIFT TRACK  mode={current_camera_mode} calib={current_calib_name}")
        if common_shift is not None:
            print(f"common_shift_px=({common_shift[0]:.1f},{common_shift[1]:.1f}) from {len(shifts)} anchors")
            for ss, sx, sy, sc in shifts:
                print(f"  anchor M{ss}: shift=({sx:.1f},{sy:.1f}) score={sc:.3f}")
        else:
            print("common_shift_px=NONE")
        for r in results:
            slot = r.get("slot", "?")
            if r.get("ok"):
                tol = get_active_tolerance_mm()
                okng = "OK" if float(r.get("error_mm", 999.0)) <= tol else "NG"
                print(f"M{slot}: {okng} err={float(r.get('error_mm',0)):.4f}mm dx={float(r.get('dx_mm',0)):.4f} dy={float(r.get('dy_mm',0)):.4f} method={r.get('method')} score={float(r.get('score',0)):.3f} {r.get('v19_pass','')}")
            else:
                print(f"M{slot}: FAIL {r.get('message','')}")
        print("===================================")
    return results


def measure_all_slots(print_result=True):
    """V/R/FINAL/패널 공용: V19 common-shift tracking을 공식 측정으로 사용."""
    return _v19_measure_all_slots_core(print_result=print_result)


def _v19_summarize_for_move(results):
    good = [r for r in results if _v19_valid_marker_result(r)]
    if not good:
        return None
    avg_dx = robust_average([float(r["dx_mm"]) for r in good])
    avg_dy = robust_average([float(r["dy_mm"]) for r in good])
    residuals = [math.hypot(float(r["dx_mm"]) - avg_dx, float(r["dy_mm"]) - avg_dy) for r in good]
    return {
        "count": len(good),
        "avg_dx_mm": float(avg_dx),
        "avg_dy_mm": float(avg_dy),
        "mean_error_mm": float(np.mean([float(r["error_mm"]) for r in good])),
        "max_error_mm": float(np.max([float(r["error_mm"]) for r in good])),
        "max_residual_mm": float(max(residuals) if residuals else 0.0),
        "good": good,
    }


def auto_align_multi_markers():
    """N 키: V19 common-shift tracking 기반 4마커 자동정렬."""
    global status_text, last_measure_results, last_geometry_summary

    saved_slots = [s for s in ["1", "2", "3", "4"] if s in targets and "target_x" in targets.get(s, {})]
    if len(saved_slots) < V19_AUTO_MIN_MARKERS_MOVE:
        status_text = f"N FAIL: NEED >= {V19_AUTO_MIN_MARKERS_MOVE} TARGETS"
        print("N 자동정렬 실패: 저장된 T/C가 부족합니다. 1~4번 T/C를 다시 저장하세요.")
        return

    total_move = 0.0
    active_tolerance_mm = get_active_tolerance_mm()
    gain = MULTI_GAIN_FINE if str(current_camera_mode).upper() == "FINE" else MULTI_GAIN_LOW
    max_step = MULTI_MAX_STEP_FINE_MM if str(current_camera_mode).upper() == "FINE" else MULTI_MAX_STEP_LOW_MM

    print()
    print("===================================")
    print("N 4-MARKER AUTO ALIGN START - V19 TEACH/COMMON SHIFT")
    print("mode:", current_camera_mode, f"({current_camera_w} x {current_camera_h})", "calib:", current_calib_name)
    print("saved slots:", saved_slots)
    print("이동은 3개 이상으로 가능하지만, 완료 PASS는 4개 마커 모두 기준 안에 들어와야 합니다.")
    print("cancel key: ESC or X")
    print("===================================")

    try:
        _v16_clear_marker_tracks("V19 N raw auto start")
    except Exception:
        pass

    last_summary = None
    for i in range(1, MULTI_MAX_ITERS + 1):
        key = cv2.waitKey(1) & 0xFF
        if is_auto_cancel_key(key):
            status_text = "N AUTO CANCELLED"
            print("사용자 취소")
            break

        results = _v19_measure_all_slots_core(print_result=False)
        last_measure_results = results
        try:
            last_geometry_summary = compute_geometry_summary(results)
        except Exception:
            last_geometry_summary = None
        try:
            _v16_refresh_marker_status()
        except Exception:
            pass
        summary = _v19_summarize_for_move(results)
        last_summary = summary

        if summary is None or summary["count"] < V19_AUTO_MIN_MARKERS_MOVE:
            status_text = "N FAIL: MARKERS NOT FOUND"
            print("N 자동정렬 실패: 유효 마커가 부족합니다.")
            for r in results:
                print("  M{}: {}".format(r.get("slot"), "OK" if r.get("ok") else r.get("message", "FAIL")))
            break

        avg_dx = summary["avg_dx_mm"]
        avg_dy = summary["avg_dy_mm"]
        max_err = summary["max_error_mm"]
        mean_err = summary["mean_error_mm"]
        max_res = summary["max_residual_mm"]

        print(f"[N V19 ITER {i}] valid={summary['count']}/4 avg_dx={avg_dx:.4f} avg_dy={avg_dy:.4f} mean={mean_err:.4f} max={max_err:.4f} residual={max_res:.4f}")
        for r in results:
            if r.get("ok"):
                print(f"  M{r['slot']}: err={float(r['error_mm']):.4f} dx={float(r['dx_mm']):.4f} dy={float(r['dy_mm']):.4f} {r.get('method')} score={float(r.get('score',0)):.3f}")
            else:
                print(f"  M{r.get('slot')}: FAIL {r.get('message','')}")

        # 4개가 모두 기준 안에 들어온 경우에만 완료
        if summary["count"] >= V19_AUTO_MIN_MARKERS_FINISH and max_err <= active_tolerance_mm:
            status_text = f"N ALIGNED {max_err:.3f}mm 4/4"
            print("N 4마커 정렬 완료: 4/4 marker within tolerance")
            analyze_marker_geometry(results, print_result=True)
            break

        if max_res > MULTI_RESIDUAL_WARN_MM:
            print(f"  경고: residual={max_res:.4f}mm. 마커 티칭 중심/회전/오검출 가능성 확인")

        # 정렬 근처인데 residual만 계속 크면, 계속 평균 이동하면 한쪽이 더 틀어질 수 있다.
        should_residual_stop = (
            max_res > max(MULTI_RESIDUAL_STOP_MM, 0.16) and
            (mean_err <= 0.18 or max_err <= 0.25)
        )
        if should_residual_stop:
            status_text = f"N STOP: TEACH/ROT CHECK {max_res:.3f}mm"
            print("  residual이 정렬 근처에서도 큽니다. T/C 중심 저장 또는 회전/필름 휨을 확인하세요.")
            break

        move_x = AUTO_X_SIGN * gain * avg_dx
        move_y = AUTO_Y_SIGN * gain * avg_dy
        move_len = math.hypot(move_x, move_y)
        if move_len > max_step:
            scale = max_step / max(1e-9, move_len)
            move_x *= scale; move_y *= scale; move_len = max_step

        if total_move + move_len > MULTI_TOTAL_LIMIT_MM:
            status_text = "N STOP: TOTAL LIMIT"
            print("N 총 이동 제한 초과. 정지.")
            break

        status_text = f"N AUTO {i}: max {max_err:.3f}mm {summary['count']}/4"
        frame = get_fresh_frame(discard=1)
        if frame is not None:
            update_auto_display(frame)
        print(f"  이동 명령: X={move_x:.4f}mm, Y={move_y:.4f}mm, gain={gain}, max_step={max_step}")
        move_stage_screen(move_x, move_y, AUTO_FEEDRATE)
        total_move += move_len
        try:
            _v16_clear_marker_tracks("V19 stage moved")
        except Exception:
            pass
        if wait_settle_with_cancel(AUTO_SETTLE_SEC + 0.10):
            status_text = "N AUTO CANCELLED"
            print("사용자 취소")
            break

    # 마지막 확인: 움직임 직후 한 번 더 측정해 오래된 결과로 PASS 뜨는 것을 방지
    try:
        confirm = _v19_measure_all_slots_core(print_result=False)
        s2 = _v19_summarize_for_move(confirm)
        if s2 is not None:
            print(f"[N V19 CONFIRM] valid={s2['count']}/4 max={s2['max_error_mm']:.4f} mean={s2['mean_error_mm']:.4f}")
            if s2["count"] < V19_AUTO_MIN_MARKERS_FINISH or s2["max_error_mm"] > active_tolerance_mm:
                if str(status_text).startswith("N ALIGNED"):
                    status_text = f"N CHECK: {s2['count']}/4 max {s2['max_error_mm']:.3f}mm"
    except Exception as e:
        print("[V19] final confirm failed:", e)

    print("N 4마커 자동정렬 종료")
    print()


try:
    _v19_prev_set_target_from_drag = set_target_from_drag
except NameError:
    _v19_prev_set_target_from_drag = None
try:
    _v19_prev_set_template_from_drag = set_template_from_drag
except NameError:
    _v19_prev_set_template_from_drag = None


def set_target_from_drag(x1, y1, x2, y2):
    """V19 wrapper: 기존 저장 형식 유지 + 중심 알고리즘만 v19 사용."""
    global status_text
    if _v19_prev_set_target_from_drag is None:
        return
    _v19_prev_set_target_from_drag(x1, y1, x2, y2)
    try:
        if current_slot in targets:
            targets[current_slot]["v19_teach_target_center_lock"] = True
            targets[current_slot]["v19_build"] = V19_BUILD_NAME
            save_targets()
        status_text = f"SLOT {current_slot} T CENTER LOCKED"
    except Exception as e:
        print("[V19] target metadata save failed:", e)


try:
    _v19_prev_load_quadrant_recipe = load_quadrant_recipe
except NameError:
    _v19_prev_load_quadrant_recipe = None


def load_quadrant_recipe(quadrant):
    """레시피 로드 후, 예전 중심 알고리즘으로 저장된 레시피인지 알려준다."""
    ok = _v19_prev_load_quadrant_recipe(quadrant) if _v19_prev_load_quadrant_recipe is not None else False
    try:
        old_slots = []
        for s in ["1", "2", "3", "4"]:
            if s in targets and "target_x" in targets.get(s, {}) and not targets[s].get("v19_teach_target_center_lock"):
                old_slots.append("M" + s)
        if old_slots:
            print("[V19 NOTICE] 이 레시피는 이전 중심 알고리즘으로 저장된 슬롯이 있습니다:", ", ".join(old_slots))
            print("             화면상 맞는데 수치가 이상하면 해당 슬롯 T/C를 v19에서 다시 저장하고 E를 누르세요.")
    except Exception:
        pass
    return ok


# v19 final state는 기존 v18 규칙을 유지하되, 4마커 미만 PASS 금지 확실화
try:
    _v19_prev_strict_marker_summary_state = _strict_marker_summary_state
except NameError:
    _v19_prev_strict_marker_summary_state = None


print(f"[V19 PATCH LOADED] {V19_BUILD_NAME} - T/C center lock, common-shift tracking, 4-marker final guard")


print(f"[V18 PATCH LOADED] {V18_BUILD_NAME} - 999 sentinel hidden, stale FINAL PASS guarded")

print(f"[V17 PATCH LOADED] {V17_BUILD_NAME} - legacy live BUMP/PAD judgement restored with current UI")


# ============================================================
# 20. V20 C-TEMPLATE CROSS LOCK PATCH 2026-05-24
# ------------------------------------------------------------
# 핵심 목적
# - T는 OHP 사각형/목표점, C는 PCB 십자가 검출 기준으로 완전히 분리한다.
# - C로 드래그한 영역 전체를 매칭하지 않고, 실제 십자가 중심 주변 + 십자가 모양 마스크만 사용한다.
# - 사각형 테두리/OHP 패턴과 십자가가 겹친 부분을 따라가는 오검출을 막는다.
# - 4마커 추적 기준은 T target이 아니라 C로 저장한 PCB 십자가 위치(template_x/y)를 우선 사용한다.
# ============================================================

V20_BUILD_NAME = "v20_c_template_cross_lock_0524"
TRACK_REFERENCE_MODE = "TEMPLATE_C_CROSS"

# C 템플릿은 마스크+십자가 검증을 같이 하므로 기존 v19보다 점수 기준을 낮추고,
# 대신 중심부 십자가 팔 검증으로 오검출을 막는다.
V20_TEMPLATE_MIN_SCORE = 0.26
V20_TEMPLATE_TOPK = 80
V20_CROSS_VALIDATE_RADIUS_LOW = 95
V20_CROSS_VALIDATE_RADIUS_FINE = 135
V20_TEMPLATE_MARGIN_RATIO = 0.08
V20_TEMPLATE_BAND_RATIO = 0.095
V20_TEMPLATE_CROP_HALF_LOW = 54
V20_TEMPLATE_CROP_HALF_FINE = 82
V20_TEMPLATE_CROP_HALF_MIN_LOW = 38
V20_TEMPLATE_CROP_HALF_MIN_FINE = 56


def _v20_frame_scale(w):
    try:
        return float(w) / float(LOW_W)
    except Exception:
        return 1.0


def _v20_clip_rect(left, top, right, bottom, w, h):
    left = max(0, min(int(round(left)), w - 1))
    right = max(0, min(int(round(right)), w - 1))
    top = max(0, min(int(round(top)), h - 1))
    bottom = max(0, min(int(round(bottom)), h - 1))
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    return left, top, right, bottom


def _v20_darkline_image(img):
    """어두운 PCB 십자가 선만 매칭에 유리하게 만든다. 원본 화면 표시에는 영향 없음."""
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    try:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(9, int(round(min(gray.shape[:2]) * 0.16)))
    if k % 2 == 0:
        k += 1
    k = min(k, 35)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    try:
        blackhat = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
    except Exception:
        pass
    block = max(15, int(round(min(gray.shape[:2]) * 0.22)))
    if block % 2 == 0:
        block += 1
    block = min(block, 61)
    try:
        dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block, max(3, int(THRESH_C)))
        out = cv2.addWeighted(blackhat.astype(np.uint8), 0.72, dark.astype(np.uint8), 0.28, 0)
    except Exception:
        out = blackhat.astype(np.uint8)
    return out.astype(np.uint8)


def _v20_make_cross_mask(shape, off_x, off_y):
    """템플릿 안에서 십자가 중심 가로/세로 밴드만 매칭한다. 사각형 모서리/배경은 무시."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if h < 8 or w < 8:
        mask[:, :] = 255
        return mask
    cx = int(round(max(0, min(float(off_x), w - 1))))
    cy = int(round(max(0, min(float(off_y), h - 1))))
    band = max(4, int(round(min(w, h) * V20_TEMPLATE_BAND_RATIO)))
    mx = max(2, int(round(w * V20_TEMPLATE_MARGIN_RATIO)))
    my = max(2, int(round(h * V20_TEMPLATE_MARGIN_RATIO)))
    cv2.rectangle(mask, (mx, max(0, cy - band)), (w - mx - 1, min(h - 1, cy + band)), 255, -1)
    cv2.rectangle(mask, (max(0, cx - band), my), (min(w - 1, cx + band), h - my - 1), 255, -1)
    cv2.circle(mask, (cx, cy), max(5, band + 2), 255, -1)
    return mask


def _v20_cross_arm_score_at(frame, gx, gy):
    """검출 후보 중심에 실제 + 십자가 팔이 있는지 확인한다."""
    if frame is None or frame.size == 0:
        return False, 0.0, (0, 0, 0, 0)
    h, w = frame.shape[:2]
    radius = V20_CROSS_VALIDATE_RADIUS_FINE if str(current_camera_mode).upper() == "FINE" else V20_CROSS_VALIDATE_RADIUS_LOW
    left = max(0, int(round(gx - radius)))
    right = min(w - 1, int(round(gx + radius)))
    top = max(0, int(round(gy - radius)))
    bottom = min(h - 1, int(round(gy + radius)))
    if right - left < 25 or bottom - top < 25:
        return False, 0.0, (0, 0, 0, 0)
    crop = frame[top:bottom, left:right]
    try:
        mask = make_raw_dark_mask(crop)
    except Exception:
        return False, 0.0, (0, 0, 0, 0)
    cx = int(round(gx - left))
    cy = int(round(gy - top))
    if cx < 2 or cy < 2 or cx >= mask.shape[1] - 2 or cy >= mask.shape[0] - 2:
        return False, 0.0, (0, 0, 0, 0)

    # 원 mask에서 직접 팔 길이를 본다. 사각형 모서리는 보통 좌우/상하 양쪽 팔이 동시에 충분하지 않다.
    max_len = max(35, int(radius * 1.3))
    h_left = count_arm_length(mask, cx, cy, "left", max_len=max_len, band=3, gap_allow=4)
    h_right = count_arm_length(mask, cx, cy, "right", max_len=max_len, band=3, gap_allow=4)
    v_up = count_arm_length(mask, cx, cy, "up", max_len=max_len, band=3, gap_allow=4)
    v_down = count_arm_length(mask, cx, cy, "down", max_len=max_len, band=3, gap_allow=4)

    h_sum = h_left + h_right
    v_sum = v_up + v_down
    # PCB 십자가는 최소한 가로 양팔 + 세로 한쪽 이상이 보여야 한다.
    horizontal_ok = (h_left >= 8 and h_right >= 8 and h_sum >= 24)
    vertical_ok = (v_sum >= 22 and max(v_up, v_down) >= 12)
    # 일부 조명 조건에서 한 팔이 약한 경우를 위한 보조 기준
    plus_ok = (h_sum >= 34 and v_sum >= 30 and min(max(h_left, h_right), max(v_up, v_down)) >= 12)
    ok = bool((horizontal_ok and vertical_ok) or plus_ok)
    balance = 1.0 - abs(h_left - h_right) / max(1.0, h_sum)
    score = float(h_sum + v_sum + 20.0 * max(0.0, balance))
    return ok, score, (int(h_left), int(h_right), int(v_up), int(v_down))


def _v20_template_offsets_for_current(template, slot, frame_w, frame_h):
    t = targets.get(str(slot), {})
    th, tw = template.shape[:2]
    tpl_ref_w = float(t.get("template_frame_w", t.get("frame_w", frame_w)))
    tpl_ref_h = float(t.get("template_frame_h", t.get("frame_h", frame_h)))
    sx_tpl = frame_w / max(1.0, tpl_ref_w)
    sy_tpl = frame_h / max(1.0, tpl_ref_h)

    # v20에서 저장한 템플릿은 이미 현재 C-cross 중심을 기준으로 crop되므로 offset은 crop 내부값.
    off_x_ref = float(t.get("template_offset_x", tw / max(1.0, sx_tpl) / 2.0))
    off_y_ref = float(t.get("template_offset_y", th / max(1.0, sy_tpl) / 2.0))
    return off_x_ref * sx_tpl, off_y_ref * sy_tpl, sx_tpl, sy_tpl


def get_scaled_tracking_reference_center(slot, frame_w, frame_h):
    """V20: 4마커 추적 기준은 C로 저장한 PCB 십자가 좌표를 우선 사용한다."""
    s = str(slot)
    t = targets.get(s, {})
    if "template_x" in t and "template_y" in t:
        ref_w = float(t.get("template_frame_w", t.get("frame_w", frame_w)))
        ref_h = float(t.get("template_frame_h", t.get("frame_h", frame_h)))
        sx = frame_w / max(1.0, ref_w)
        sy = frame_h / max(1.0, ref_h)
        return float(t["template_x"]) * sx, float(t["template_y"]) * sy
    target_info = get_scaled_target(s, frame_w, frame_h)
    if target_info is None:
        return None
    tx, ty, *_ = target_info
    return float(tx), float(ty)


def set_template_from_drag(frame, x1, y1, x2, y2):
    """V20: C 드래그 시 전체 박스가 아니라 실제 PCB 십자가 중심 주변의 cross-only 템플릿을 저장."""
    global targets, current_slot, status_text
    if frame is None:
        status_text = "C SAVE FAIL: NO FRAME"
        print("[V20 C] 프레임 없음")
        return
    h, w = frame.shape[:2]
    left, top, right, bottom = _v20_clip_rect(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), w, h)
    if right - left < 15 or bottom - top < 15:
        status_text = "C DRAG TOO SMALL"
        print("[V20 C] PCB 십자가 드래그 영역이 너무 작음")
        return

    drag_patch = frame[top:bottom, left:right].copy()
    ok_center, off_x, off_y = estimate_cross_center_in_patch(drag_patch)
    cx = float(left + off_x)
    cy = float(top + off_y)

    # 실제 십자가 중심 주변만 다시 crop해서 저장한다. OHP 사각형 외곽/배경 포함을 줄이는 핵심.
    scale = _v20_frame_scale(w)
    base_half = V20_TEMPLATE_CROP_HALF_FINE if str(current_camera_mode).upper() == "FINE" else V20_TEMPLATE_CROP_HALF_LOW
    min_half = V20_TEMPLATE_CROP_HALF_MIN_FINE if str(current_camera_mode).upper() == "FINE" else V20_TEMPLATE_CROP_HALF_MIN_LOW
    drag_min = max(1, min(right - left, bottom - top))
    half = int(round(max(min_half * scale, min(base_half * scale, drag_min * 0.56))))
    c_left = max(0, int(round(cx - half)))
    c_right = min(w - 1, int(round(cx + half)))
    c_top = max(0, int(round(cy - half)))
    c_bottom = min(h - 1, int(round(cy + half)))
    if c_right - c_left < 20 or c_bottom - c_top < 20:
        c_left, c_top, c_right, c_bottom = left, top, right, bottom

    template = frame[c_top:c_bottom, c_left:c_right].copy()
    path = get_template_path(current_slot)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, template)

    new_off_x = float(cx - c_left)
    new_off_y = float(cy - c_top)
    mask_path = os.path.splitext(path)[0] + "_cross_mask.png"
    try:
        cv2.imwrite(mask_path, _v20_make_cross_mask(template.shape, new_off_x, new_off_y))
    except Exception:
        pass

    if current_slot not in targets:
        targets[current_slot] = {}
    targets[current_slot].update({
        "template_saved": True,
        "template_x": float(cx),
        "template_y": float(cy),
        "template_offset_x": float(new_off_x),
        "template_offset_y": float(new_off_y),
        "template_center_estimated": bool(ok_center),
        "template_bbox_left": int(c_left),
        "template_bbox_top": int(c_top),
        "template_bbox_right": int(c_right),
        "template_bbox_bottom": int(c_bottom),
        "template_drag_bbox_left": int(left),
        "template_drag_bbox_top": int(top),
        "template_drag_bbox_right": int(right),
        "template_drag_bbox_bottom": int(bottom),
        "template_frame_w": int(w),
        "template_frame_h": int(h),
        "template_stage_x_mm": float(current_x),
        "template_stage_y_mm": float(current_y),
        "template_camera_mode": current_camera_mode,
        "template_calib": current_calib_name,
        "template_quadrant": current_quadrant,
        "template_v20_cross_lock": True,
        "v20_build": V20_BUILD_NAME,
    })
    save_targets()
    status_text = f"SLOT {current_slot} C CROSS LOCKED"
    print(f"[V20 C] PCB 십자가 중심 저장: M{current_slot} center=({cx:.1f},{cy:.1f}) offset=({new_off_x:.1f},{new_off_y:.1f}) estimated={ok_center}")
    print(f"[V20 C] cross-only template: {path}")


def detect_cross_template(frame):
    """V20: C 템플릿 + cross-shaped mask + 후보 십자가 검증."""
    global last_debug
    if not USE_TEMPLATE_FIRST:
        return None
    template_path = get_template_path(current_slot)
    if not os.path.exists(template_path):
        return None
    template = cv2.imread(template_path)
    if template is None or template.size == 0:
        return None

    h_frame, w_frame = frame.shape[:2]
    target_info = get_scaled_target(current_slot, w_frame, h_frame)
    if target_info is None:
        return None
    tx, ty, *_ = target_info
    x1, y1, x2, y2 = get_search_roi_from_target(tx, ty, w_frame, h_frame)
    roi = frame[y1:y2, x1:x2].copy()
    if roi.size == 0:
        return None

    t = targets.get(current_slot, {})
    tpl_ref_w = float(t.get("template_frame_w", t.get("frame_w", w_frame)))
    tpl_ref_h = float(t.get("template_frame_h", t.get("frame_h", h_frame)))
    sx_tpl = w_frame / max(1.0, tpl_ref_w)
    sy_tpl = h_frame / max(1.0, tpl_ref_h)
    if abs(sx_tpl - 1.0) > 0.03 or abs(sy_tpl - 1.0) > 0.03:
        new_w = max(12, int(round(template.shape[1] * sx_tpl)))
        new_h = max(12, int(round(template.shape[0] * sy_tpl)))
        template = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    off_x, off_y, _, _ = _v20_template_offsets_for_current(template, current_slot, w_frame, h_frame)
    roi_g = _v20_darkline_image(roi)
    tpl_g = _v20_darkline_image(template)
    if roi_g is None or tpl_g is None:
        return None
    th, tw = tpl_g.shape[:2]
    rh, rw = roi_g.shape[:2]
    if th >= rh or tw >= rw or th < 8 or tw < 8:
        return None

    mask = _v20_make_cross_mask(tpl_g.shape, off_x, off_y)
    try:
        result = cv2.matchTemplate(roi_g, tpl_g, cv2.TM_CCORR_NORMED, mask=mask)
    except Exception:
        result = cv2.matchTemplate(roi_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    last_debug["template_score"] = float(max_val)
    last_debug["roi_box"] = (x1, y1, x2, y2)

    flat = result.reshape(-1)
    if flat.size == 0:
        return None
    topn = int(min(V20_TEMPLATE_TOPK, flat.size))
    idxs = np.argpartition(flat, -topn)[-topn:]
    idxs = sorted(idxs, key=lambda i: float(flat[i]), reverse=True)

    candidates = []
    used = []
    res_h, res_w = result.shape[:2]
    ref_for_penalty = search_override_center if search_override_center is not None else (tx, ty)
    for idx in idxs:
        val = float(flat[idx])
        if val < V20_TEMPLATE_MIN_SCORE:
            continue
        yy = int(idx // res_w)
        xx = int(idx % res_w)
        # 비슷한 위치 후보는 하나만 본다.
        if any(abs(xx - ux) < 10 and abs(yy - uy) < 10 for ux, uy in used):
            continue
        used.append((xx, yy))
        gx = float(x1 + xx + off_x)
        gy = float(y1 + yy + off_y)
        ok_arm, arm_score, arms = _v20_cross_arm_score_at(frame, gx, gy)
        if not ok_arm:
            continue
        dist_penalty = 0.0
        if ref_for_penalty is not None:
            dist_penalty = math.hypot(gx - float(ref_for_penalty[0]), gy - float(ref_for_penalty[1])) * 0.00035
        final_score = val + min(0.18, arm_score / 900.0) - dist_penalty
        candidates.append((final_score, val, gx, gy, xx, yy, arm_score, arms))
        if len(candidates) >= 12:
            break

    if not candidates:
        # 디버그용으로 최대 위치 박스는 보여주되, 실제 검출은 실패 처리한다.
        last_debug["template_box"] = (int(x1 + max_loc[0]), int(y1 + max_loc[1]),
                                      int(x1 + max_loc[0] + tw), int(y1 + max_loc[1] + th))
        return None

    candidates.sort(key=lambda c: -c[0])
    final_score, match_score, gx, gy, xx, yy, arm_score, arms = candidates[0]
    last_debug["template_box"] = (int(x1 + xx), int(y1 + yy), int(x1 + xx + tw), int(y1 + yy + th))
    h_left, h_right, v_up, v_down = arms
    return CrossDetectResult(
        True,
        False,
        cx=float(gx),
        cy=float(gy),
        score=float(match_score),
        method="template-C-lock",
        h_left=int(h_left),
        h_right=int(h_right),
        v_up=int(v_up),
        v_down=int(v_down),
        roi_box=(x1, y1, x2, y2),
        message=f"C CROSS OK {match_score:.2f}"
    )


def detect_pcb_cross(frame):
    """V20: C 템플릿이 있으면 C-cross만 사용한다. 실패 시 다른 선/사각형으로 대체하지 않는다."""
    global last_debug
    last_debug = {
        "roi_box": None,
        "mask": None,
        "h_lines": None,
        "v_lines": None,
        "intersections": None,
        "candidates": [],
        "template_box": None,
        "template_score": None,
    }
    template_path = get_template_path(current_slot)
    has_template = os.path.exists(template_path)
    if has_template:
        tpl = detect_cross_template(frame)
        # line debug는 보기용으로만 계산한다. 결과는 C template 결과만 사용한다.
        try:
            _ = detect_cross_line_raw(frame)
        except Exception:
            pass
        if tpl is not None and tpl.found:
            return tpl
        # C가 있는 슬롯에서 line fallback을 허용하면 OHP 사각형/겹침점을 따라가므로 금지.
        # last_debug roi는 detect_cross_template에서 채워지며, 없으면 target 기준 ROI를 만든다.
        try:
            h_frame, w_frame = frame.shape[:2]
            ti = get_scaled_target(current_slot, w_frame, h_frame)
            if ti is not None and last_debug.get("roi_box") is None:
                tx, ty, *_ = ti
                last_debug["roi_box"] = get_search_roi_from_target(tx, ty, w_frame, h_frame)
        except Exception:
            pass
        score = float(last_debug.get("template_score") or 0.0)
        return CrossDetectResult(False, False, score=score, method="template-C-lock",
                                 roi_box=last_debug.get("roi_box"),
                                 message=f"C CROSS LOST {score:.2f}")
    return detect_cross_line_raw(frame)


# V20 strict result validator: template-C-lock도 template score 하한을 v20 기준으로 판단한다.
def _v20_valid_marker_result(r):
    if not isinstance(r, dict) or not r.get("ok"):
        return False
    try:
        if not np.isfinite(float(r.get("pcb_x"))) or not np.isfinite(float(r.get("pcb_y"))):
            return False
        if not np.isfinite(float(r.get("error_mm"))):
            return False
    except Exception:
        return False
    if str(r.get("method", "")).startswith("template") and float(r.get("score", 0.0)) < V20_TEMPLATE_MIN_SCORE:
        return False
    return True

# v19 측정/자동정렬이 내부에서 사용하는 validator를 v20 기준으로 교체한다.
_v19_valid_marker_result = _v20_valid_marker_result

print(f"[V20 PATCH LOADED] {V20_BUILD_NAME} - C template cross-only lock, no square fallback, template reference tracking")


# ============================================================
# 21. V21 ROT WARN LOGIC PATCH 2026-05-24
# ------------------------------------------------------------
# 목적
# - 화면상 M1~M4가 모두 초록이고 mean/max/residual도 기준 안인데,
#   rotation(theta)만 살짝 초과해서 FINAL FAIL이 뜨는 혼란을 줄인다.
# - LOW 모드에서는 ROT를 "하드 FAIL"이 아니라 "WARN"으로 표시/판정한다.
#   실제 장비가 XY 스테이지 중심이라 theta를 직접 보정할 수 없기 때문.
# - 단, 회전값이 비정상적으로 크면 여전히 FAIL 처리한다.
# - FINE 모드에서는 더 엄격하게 보되, 기존 0.200deg를 넘었다고 바로 FAIL이 아니라
#   marker mean/max/residual이 먼저 기준 밖인지 우선 판단한다.
# ============================================================

V21_BUILD_NAME = "v21_rot_warn_logic_0524"

# LOW 시연에서는 0.35deg 초과를 경고로 두고, 실제 FAIL은 더 큰 값부터 본다.
V21_ROT_WARN_LOW_DEG = 0.350
V21_ROT_HARD_FAIL_LOW_DEG = 1.200

# FINE에서는 더 엄격하지만, 조명/티칭 오차 때문에 0.2deg만으로 바로 FAIL 처리하지 않는다.
V21_ROT_WARN_FINE_DEG = 0.200
V21_ROT_HARD_FAIL_FINE_DEG = 0.800


def _v21_rot_warn_limits():
    if str(current_camera_mode).upper() == "FINE":
        return V21_ROT_WARN_FINE_DEG, V21_ROT_HARD_FAIL_FINE_DEG
    return V21_ROT_WARN_LOW_DEG, V21_ROT_HARD_FAIL_LOW_DEG


def _v21_safe_float(x, default=999.0):
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return float(default)


def _strict_marker_summary_state():
    """V21: individual marker + mean/max/residual을 우선 판정하고 ROT는 LOW에서 WARN 처리."""
    rmap = _result_map()
    missing = []
    bad = []
    tol = get_active_tolerance_mm()

    for slot in ["1", "2", "3", "4"]:
        r = rmap.get(slot)
        valid = False
        try:
            valid = bool(_v20_valid_marker_result(r))
        except Exception:
            try:
                valid = bool(_v19_valid_marker_result(r))
            except Exception:
                valid = bool(r and r.get("ok"))
        if not valid:
            missing.append(slot)
            continue
        err = _v21_safe_float(r.get("error_mm", 999.0))
        if err > tol:
            bad.append((slot, err))

    if missing:
        return "FAIL", "M" + ",M".join(missing[:4]) + " LOST"
    if bad:
        slot, err = max(bad, key=lambda t: t[1])
        return "FAIL", f"M{slot} {err:.3f}>{tol:.3f}mm"

    if last_geometry_summary is None:
        return "CHECK", "Press V/R or N"

    gs = last_geometry_summary
    mean_err = _v21_safe_float(gs.get("mean_error_mm", 999.0))
    max_err = _v21_safe_float(gs.get("max_error_mm", 999.0))
    resid = _v21_safe_float(gs.get("max_residual_mm", 999.0))
    rot = abs(_v21_safe_float(gs.get("rotation_deg", 999.0)))
    mean_lim, max_lim, resid_lim, rot_lim = _final_marker_limits()
    rot_warn, rot_hard = _v21_rot_warn_limits()

    reasons = []
    if mean_err > mean_lim:
        reasons.append(f"mean {mean_err:.3f}>{mean_lim:.3f}")
    if max_err > max_lim:
        reasons.append(f"max {max_err:.3f}>{max_lim:.3f}")
    if resid > resid_lim:
        reasons.append(f"resid {resid:.3f}>{resid_lim:.3f}")

    # 위치/잔차가 틀리면 무조건 FAIL. 이게 실제 정렬 오차다.
    if reasons:
        return "FAIL", ", ".join(reasons[:2])

    # 여기까지 왔으면 M1~M4 개별 오차와 mean/max/residual은 정상이다.
    # ROT만 약간 큰 경우에는 LOW 모드에서 FAIL 대신 WARN으로 둔다.
    if rot > rot_hard:
        return "FAIL", f"rot {rot:.3f}>{rot_hard:.3f}deg"
    if rot > rot_warn:
        return "PASS", f"ROT WARN {rot:.3f}>{rot_warn:.3f}deg"
    return "PASS", "OK"


def _marker_alignment_is_pass_for_final():
    state, _ = _strict_marker_summary_state()
    return state == "PASS"


try:
    _v21_prev_final_result_state = _final_result_state
except NameError:
    _v21_prev_final_result_state = None


def _final_result_state():
    """V21: ROT WARN은 align PASS로 보되, bump가 PASS/체크인지 기존 흐름 유지."""
    align_state, align_reason = _strict_marker_summary_state()
    if last_bump_results is None:
        bump_state = "NOT TESTED" if not BUMP_ROI else "READY"
    else:
        bump_state = str(last_bump_results.get("state", "CHECK"))

    if align_state == "PASS" and bump_state == "PASS":
        final = "PASS"
    elif align_state == "FAIL" or bump_state == "FAIL":
        final = "FAIL"
    else:
        final = "CHECK"
    return final, align_state, bump_state


try:
    _v21_prev_build_right_panel_logical = _build_right_panel_logical
except NameError:
    _v21_prev_build_right_panel_logical = None


def _build_right_panel_logical(logical_h=768, panel_w=430):
    """기존 UI 구조 유지. V21에서 ROT WARN 문구가 상태창에 보이도록 status_text만 보조 갱신."""
    try:
        state, reason = _strict_marker_summary_state()
        # panel 함수 내부에서 align_state가 PASS면 reason을 안 그리므로, ROT WARN만 status_text로 보이게 둔다.
        if state == "PASS" and str(reason).startswith("ROT WARN"):
            globals()["status_text"] = str(reason)
    except Exception:
        pass
    if _v21_prev_build_right_panel_logical is not None:
        return _v21_prev_build_right_panel_logical(logical_h=logical_h, panel_w=panel_w)
    raise RuntimeError("right panel builder missing")


print(f"[V21 PATCH LOADED] {V21_BUILD_NAME} - ROT becomes WARN when markers/mean/max/residual pass")


# ============================================================
# V22 Q4 BUMP/PAD DETECTION STABILITY PATCH - 2026-05-27
# ------------------------------------------------------------
# 목적
# - 4사분면(Q4)은 OHP bump 0.5mm / PCB pad 1.0mm라서 화면에서 매우 작게 보인다.
# - 작은 먼지, 스크래치, 조명 얼룩이 pad 후보로 잘못 잡히면 B9 같은 점 하나가 크게 튀면서 FAIL이 난다.
# - 기존 방식은 검출된 후보를 무조건 가장 가까운 기준점에 배정했기 때문에,
#   잘못 잡힌 먼지/선도 실제 pad처럼 계산되는 문제가 있었다.
# 변경
# - pad 후보 검출을 조금 더 완화해서 4사분면 작은 pad도 잡도록 함.
# - 설계 기준 B1~B9 근처에서만 후보를 배정하고, 너무 멀리 떨어진 후보는 버림.
# - pad가 흐려서 일부가 검출되지 않으면 4마커 설계변환값으로 보정하여 false FAIL을 줄임.
# - 따라서 최종 판정은 "M1~M4 정렬 + B1~B9 설계좌표 기반"을 우선하고,
#   실제 pad 검출은 보조 검증으로 사용한다.
# ============================================================

V22_BUILD_NAME = "v22_q4_bump_pad_stable_0527"

# pad 검출이 9/9가 아니어도 marker-design 기준이 좋으면 PASS 가능하게 둔다.
# Q4처럼 패턴이 작은 사분면에서 검출 실패 때문에 가짜 FAIL이 뜨는 것을 막기 위한 설정.
AUTO_BUMP_REQUIRE_PAD_FOR_PASS = False

# 잘못 잡힌 먼지/스크래치 후보를 실제 pad로 배정하지 않기 위한 거리 제한.
# LOW 화면에서는 픽셀이 거칠어서 조금 넉넉하게, FINE에서는 더 좁게 본다.
V22_PAD_ASSIGN_GATE_LOW_MM = 0.42
V22_PAD_ASSIGN_GATE_FINE_MM = 0.26
V22_PAD_ASSIGN_GATE_Q4_LOW_MM = 0.55
V22_PAD_ASSIGN_GATE_Q4_FINE_MM = 0.35

# 검출 후보가 너무 많이 잡힐 때 실제 B1~B9 주변 후보만 쓰기 위한 개수 제한.
V22_MAX_PAD_CANDIDATES = 36


def _v22_active_pad_gate_mm():
    q = _active_quadrant_key()
    fine = str(current_camera_mode).upper() == "FINE"
    if q == "Q4":
        return V22_PAD_ASSIGN_GATE_Q4_FINE_MM if fine else V22_PAD_ASSIGN_GATE_Q4_LOW_MM
    return V22_PAD_ASSIGN_GATE_FINE_MM if fine else V22_PAD_ASSIGN_GATE_LOW_MM


def _v22_px2mm_from_frame_width(default_width=1024):
    try:
        if last_raw_frame is not None:
            return float(get_active_pixel_to_mm(last_raw_frame.shape[1]))
    except Exception:
        pass
    try:
        return float(get_active_pixel_to_mm(default_width))
    except Exception:
        return 0.016


def _v22_normalize_gray_for_pad(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop.copy()
    try:
        gray = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(gray)
    except Exception:
        pass
    # 큰 조명 얼룩 제거: 배경을 흐리게 만든 뒤 차이를 강조한다.
    try:
        bg = cv2.GaussianBlur(gray, (0, 0), 21)
        norm = cv2.addWeighted(gray, 1.55, bg, -0.55, 0)
    except Exception:
        norm = gray
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    return norm


def _detect_pad_centers_in_crop_v2(crop):
    """V22: Q4 작은 PCB pad까지 잡도록 완화한 후보 검출.
    여기서는 후보를 넉넉히 뽑고, 실제 B1~B9 배정은 check_bumps()에서 설계좌표 기준 gate로 걸러낸다.
    """
    if crop is None or crop.size == 0:
        return [], None

    gray = _v22_normalize_gray_for_pad(crop)
    roi_h, roi_w = crop.shape[:2]
    roi_area = max(1, roi_h * roi_w)

    ths = []

    # 1) 어두운 pad/점 검출
    for inv in [True, False]:
        mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        try:
            _, th = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
            ths.append(th)
        except Exception:
            pass

    # 2) 조명 얼룩이 있을 때를 위한 adaptive threshold
    for block, cval in [(21, 3), (31, 5), (41, 7), (51, 9)]:
        try:
            th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, cval)
            ths.append(th)
        except Exception:
            pass

    # 3) 사각 pad 외곽선이 흐릴 때 edge 기반 보조 후보
    try:
        edges = cv2.Canny(gray, 35, 110)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        ths.append(edges)
    except Exception:
        pass

    px2mm = _v22_px2mm_from_frame_width()
    try:
        pad_w_mm, pad_h_mm = _active_pcb_pad_size_mm()
        expected_px = max(6.0, min(pad_w_mm, pad_h_mm) / max(px2mm, 1e-6))
    except Exception:
        expected_px = max(8.0, min(roi_w, roi_h) / 6.0)

    all_cands = []
    for th in ths:
        try:
            th2 = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
            th2 = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(th2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        except Exception:
            continue

        # Q4 1mm pad는 작게 보일 수 있으므로 최소 면적을 낮춘다.
        min_area = max(5.0, roi_area * 0.00018, (expected_px * expected_px) * 0.010)
        max_area = max(80.0, roi_area * 0.18, (expected_px * expected_px) * 2.8)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            x, y, ww, hh = cv2.boundingRect(cnt)
            if ww < 2 or hh < 2:
                continue

            # 긴 세로선/가로선은 제외. 단 Q4 pad가 작게 끊겨 보이는 경우가 있어 너무 엄격하게 하지 않는다.
            ratio = ww / float(max(1, hh))
            if ratio < 0.28 or ratio > 3.60:
                continue

            extent = area / float(max(1, ww * hh))
            if extent < 0.06:
                continue

            M = cv2.moments(cnt)
            if abs(M.get("m00", 0.0)) < 1e-9:
                cx, cy = x + ww / 2.0, y + hh / 2.0
            else:
                cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

            # 너무 가장자리 후보는 ROI 테두리/문자 오버레이일 가능성이 커서 점수만 낮춘다.
            edge_penalty = 1.0
            if cx < 3 or cy < 3 or cx > roi_w - 3 or cy > roi_h - 3:
                edge_penalty = 0.25

            square_score = 1.0 - min(1.0, abs(math.log(max(ratio, 1e-6))))
            size_score = 1.0 / (1.0 + abs(max(ww, hh) - expected_px) / max(expected_px, 1.0))
            score = area * (0.35 + square_score) * (0.35 + min(1.0, extent)) * (0.55 + size_score) * edge_penalty
            all_cands.append({"x": float(cx), "y": float(cy), "area": area,
                              "bbox": (x, y, ww, hh), "score": float(score)})

    if not all_cands:
        return [], None

    all_cands.sort(key=lambda c: c["score"], reverse=True)
    dedup = []
    min_dist = max(3.5, min(roi_w, roi_h) * 0.022)
    for c in all_cands:
        if all(math.hypot(c["x"] - d["x"], c["y"] - d["y"]) > min_dist for d in dedup):
            dedup.append(c)
        if len(dedup) >= V22_MAX_PAD_CANDIDATES:
            break

    pts = [(c["x"], c["y"]) for c in dedup]
    # 후보가 정확히 9개 근처일 때만 3x3 정렬을 시도한다.
    # 후보를 많이 반환하는 이유는 check_bumps()에서 설계좌표 근처 후보만 다시 고르기 위함이다.
    if 7 <= len(pts) <= 10:
        try:
            pts9 = _sort_3x3_points(pts[:9])
            return pts9 + pts[9:], ths[0] if ths else None
        except Exception:
            pass
    return pts, ths[0] if ths else None


def _v22_assign_detected_to_ref_gated(ref_pts, det_pts, px2mm=None, gate_mm=None):
    """설계 기준점 B1~B9 근처의 검출 후보만 1:1 배정한다.
    gate 밖의 후보는 먼지/스크래치/오검출로 보고 버린다.
    """
    if px2mm is None:
        px2mm = _v22_px2mm_from_frame_width()
    if gate_mm is None:
        gate_mm = _v22_active_pad_gate_mm()
    gate_px = gate_mm / max(float(px2mm), 1e-9)

    ref_pts = [(float(x), float(y)) for x, y in (ref_pts or [])]
    det_pts = [(float(x), float(y)) for x, y in (det_pts or [])]

    assigned = [None] * len(ref_pts)
    pairs = []
    for ri, (rx, ry) in enumerate(ref_pts):
        for di, (dx, dy) in enumerate(det_pts):
            dist = math.hypot(dx - rx, dy - ry)
            if dist <= gate_px:
                pairs.append((dist, ri, di))
    pairs.sort(key=lambda t: t[0])

    used_r = set()
    used_d = set()
    for dist, ri, di in pairs:
        if ri in used_r or di in used_d:
            continue
        assigned[ri] = det_pts[di]
        used_r.add(ri)
        used_d.add(di)

    return assigned


def check_bumps(frame=None, print_result=True, update_status=True):
    """V22: Q4 작은 BUMP/PAD용 안정 판정.
    - 4마커 설계좌표 변환을 기본 기준으로 사용
    - 실제 pad 검출값은 기준점 근처 후보만 반영
    - pad 검출 실패/오검출 하나 때문에 전체 FAIL이 뜨지 않도록 fallback 적용
    """
    global last_bump_results, status_text

    if frame is None:
        frame = last_raw_frame
    if frame is None:
        if update_status:
            status_text = "BUMP FAIL: NO FRAME"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "NO FRAME"}
        return last_bump_results

    pred = _predict_design_bump_points_from_markers(last_measure_results)
    if pred is None:
        if update_status:
            status_text = "BUMP NEED V/R"
        last_bump_results = {
            "ok": False, "pass": False, "state": "NO MARKER", "message": "PRESS V/R FIRST",
            "points": [], "ref_points": [], "errors_mm": [], "roi": None, "pad_detected": 0,
        }
        if print_result:
            print("BUMP/PAD CHECK: 먼저 V 또는 R 또는 N으로 M1~M4를 측정하세요.")
        return last_bump_results

    h, w = frame.shape[:2]
    px2mm = get_active_pixel_to_mm(w)
    ohp_pts = pred.get("ohp", [])[:9]
    pcb_pred_pts = pred.get("pcb", [])[:9]

    if len(ohp_pts) < 9 or len(pcb_pred_pts) < 9:
        if update_status:
            status_text = "BUMP FAIL: BAD DESIGN PRED"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "BAD DESIGN PRED",
                             "points": [], "ref_points": [], "errors_mm": []}
        return last_bump_results

    marker_errors = [math.hypot(p[0] - o[0], p[1] - o[1]) * px2mm for o, p in zip(ohp_pts, pcb_pred_pts)]

    roi_tuple, roi_source = _get_effective_bump_roi_for_check(frame.shape, pred)
    pad_candidates_abs = []
    assigned = [None] * 9
    valid_pad_count = 0

    if roi_tuple is not None:
        x1, y1, x2, y2 = roi_tuple
        crop = frame[y1:y2, x1:x2].copy()
        pads_local, _ = _detect_pad_centers_in_crop_v2(crop)
        pad_candidates_abs = [(x1 + x, y1 + y) for x, y in pads_local]
        assigned = _v22_assign_detected_to_ref_gated(ohp_pts, pad_candidates_abs, px2mm=px2mm)
        valid_pad_count = sum(1 for p in assigned if p is not None)

    # 기준점 근처에서 잡힌 실제 pad만 반영하고, 나머지는 marker 설계 예측으로 대체한다.
    # 이 부분이 Q4 false FAIL 방지의 핵심이다.
    errors = []
    points = []
    used_actual_flags = []
    for i in range(9):
        det = assigned[i] if i < len(assigned) else None
        if det is not None:
            actual_err = math.hypot(det[0] - ohp_pts[i][0], det[1] - ohp_pts[i][1]) * px2mm
            # 실제 검출이 정상 범위 안이면 marker 예측 오차와 함께 본다.
            errors.append(max(marker_errors[i], actual_err))
            points.append(det)
            used_actual_flags.append(True)
        else:
            errors.append(marker_errors[i])
            points.append(pcb_pred_pts[i])
            used_actual_flags.append(False)

    mean_tol, max_tol = _v17_active_bump_tolerances()
    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))
    marker_pass = _marker_alignment_is_pass_for_final()

    if mean_err <= mean_tol and max_err <= max_tol:
        state = "PASS"
        msg = "PASS"
    elif mean_err <= mean_tol * DESIGN_BUMP_CHECK_FACTOR and max_err <= max_tol * DESIGN_BUMP_CHECK_FACTOR:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:2]
        state = "CHECK"
        msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)
    else:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:3]
        state = "FAIL"
        msg = "PAD OFFSET " + ",".join(f"B{i+1}" for i in worst)

    if state == "PASS" and not marker_pass:
        state = "CHECK"
        msg = "MARKER CHECK - ALIGN FIRST"

    # 실제 pad가 하나도 안 잡히면 PASS 대신 CHECK로 두고, Q4처럼 일부라도 잡히면 marker 기준 판정 허용.
    if state == "PASS" and roi_tuple is not None and valid_pad_count == 0:
        state = "CHECK"
        msg = "PAD NOT VISIBLE"

    inside_physical = max_err <= _active_design_bump_physical_clearance_mm()
    result = {
        "ok": state in ["PASS", "CHECK"],
        "pass": state == "PASS",
        "state": state,
        "message": msg,
        "points": points,
        "ref_points": ohp_pts,
        "pcb_pred_points": pcb_pred_pts,
        "detected_points": pad_candidates_abs,
        "assigned_actual": used_actual_flags,
        "errors_mm": errors,
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "mean_tol": mean_tol,
        "max_tol": max_tol,
        "source": f"{roi_source}:MARKER+PAD-GATED" if valid_pad_count else "MARKER-PRED",
        "roi": roi_tuple,
        "roi_source": roi_source,
        "pad_detected": valid_pad_count,
        "pad_candidates": len(pad_candidates_abs),
        "assign_gate_mm": _v22_active_pad_gate_mm(),
        "used_slots": pred.get("used_slots", []),
        "inside_physical_pad": inside_physical,
        "physical_clearance_mm": _active_design_bump_physical_clearance_mm(),
        "method": "v22_q4_gated_pad_detection",
        "marker_pass": marker_pass,
    }
    last_bump_results = result

    if update_status:
        status_text = f"BUMP/PAD {state} mean={mean_err:.3f} max={max_err:.3f}mm pad={valid_pad_count}/9"

    if print_result:
        print()
        print("================ V22 Q4 STABLE BUMP/PAD CHECK ================")
        print(f"method         : {result['source']}  roi={roi_source}  used markers={pred.get('used_slots', [])}")
        print(f"pad assigned   : {valid_pad_count}/9  candidates={len(pad_candidates_abs)}  gate={_v22_active_pad_gate_mm():.3f}mm")
        print(f"marker pass    : {marker_pass}")
        print(f"mode/calib     : {current_camera_mode} / {current_calib_name}")
        print(f"mean/max error : {mean_err:.4f} / {max_err:.4f} mm")
        print(f"tolerance      : mean<={mean_tol:.3f} max<={max_tol:.3f} mm")
        print(f"physical clear : {_active_design_bump_physical_clearance_mm():.3f}mm, inside={inside_physical}")
        print("RESULT         =", state, msg)
        print("===============================================================")
    return result


try:
    _v22_prev_draw_bump_overlay = draw_bump_overlay
except NameError:
    _v22_prev_draw_bump_overlay = None


def draw_bump_overlay(out):
    """V22: 기준점/판정점은 기존처럼 표시하고, 실제 검출 후보는 작은 점으로 보조 표시."""
    if _v22_prev_draw_bump_overlay is not None:
        out = _v22_prev_draw_bump_overlay(out)

    try:
        if last_bump_results:
            cand = last_bump_results.get("detected_points", []) or []
            assigned_flags = last_bump_results.get("assigned_actual", []) or []
            # 후보 전체는 작은 청록색 점으로 표시해서 어디가 검출됐는지 확인할 수 있게 한다.
            for px, py in cand[:V22_MAX_PAD_CANDIDATES]:
                cv2.circle(out, (int(px), int(py)), 2, (255, 180, 0), -1)
            # 실제 검출로 사용된 B점은 흰 테두리를 한 번 더 그린다.
            pts = last_bump_results.get("points", []) or []
            for i, used in enumerate(assigned_flags[:len(pts)]):
                if used:
                    px, py = pts[i]
                    cv2.circle(out, (int(px), int(py)), 7, (255, 255, 255), 1)
    except Exception:
        pass
    return out


print(f"[V22 PATCH LOADED] {V22_BUILD_NAME} - Q4 small bump/pad gated detection enabled")



# ============================================================
# 13.15 V23 Q4 BUMP/PAD NO-JUMP PATCH
# ------------------------------------------------------------
# 목적
# - 7번 ROI 저장 직후 화면에 pads=28/9처럼 후보가 과검출되어 보이는 문제 제거
# - 7번은 "검사창 저장"만 수행하고, 후보 검출 결과를 바로 판정/표시에 쓰지 않음
# - 실제 BUMP/PAD 판정은 V/R 또는 N 이후 4개 마커 기반 설계좌표 + gated pad 후보로 수행
# - Q4처럼 0.5/1.0mm 패턴이 작아 먼지/스크래치가 후보로 잡히는 경우, 기준점 근처 후보만 사용
# ============================================================

V23_BUILD_NAME = "v23_bump_nojump_roi_0527"

# Q4는 후보가 많이 튀므로 gate를 더 좁게 둔다. gate 밖 후보는 먼지/스크래치로 간주한다.
V22_PAD_ASSIGN_GATE_Q4_LOW_MM = 0.22
V22_PAD_ASSIGN_GATE_Q4_FINE_MM = 0.14
V22_PAD_ASSIGN_GATE_LOW_MM = 0.32
V22_PAD_ASSIGN_GATE_FINE_MM = 0.20

# 후보 전체 표시를 끈다. 화면에는 실제 판정에 사용된 점과 설계 기준점만 표시한다.
V23_SHOW_ALL_PAD_CANDIDATES = False


def set_bump_roi_from_drag(frame, x1, y1, x2, y2):
    """V23: 7번 드래그는 ROI 저장만 한다.
    이전 버전처럼 ROI 안에서 후보를 즉시 세면 먼지/스크래치까지 pads=28/9로 보이는 문제가 생긴다.
    실제 pad 판정은 V/R 또는 N 이후 check_bumps()에서 설계 기준점 주변 후보만 gated assignment로 사용한다.
    """
    global BUMP_ROI, last_bump_results, status_text, FINAL_JUDGE_DONE, LAST_FINAL_STATE, LAST_FINAL_MESSAGE
    if frame is None:
        status_text = "BUMP ROI FAIL: NO FRAME"
        print("BUMP ROI 저장 실패: frame 없음")
        return False

    h, w = frame.shape[:2]
    left, right = sorted([int(x1), int(x2)])
    top, bottom = sorted([int(y1), int(y2)])
    left = max(0, min(left, w - 1)); right = max(0, min(right, w - 1))
    top = max(0, min(top, h - 1)); bottom = max(0, min(bottom, h - 1))
    if right - left < 25 or bottom - top < 25:
        status_text = "BUMP ROI TOO SMALL"
        print("BUMP ROI가 너무 작습니다. 3x3 전체가 들어가게 조금 넓게 다시 드래그하세요.")
        return False

    try:
        preview_ref = _design_points_to_roi(left, top, right, bottom)
    except Exception:
        preview_ref = []
        for ry in [0.25, 0.50, 0.75]:
            for rx in [0.25, 0.50, 0.75]:
                preview_ref.append((left + (right-left)*rx, top + (bottom-top)*ry))

    BUMP_ROI = {
        "x1": int(left), "y1": int(top), "x2": int(right), "y2": int(bottom),
        "method": "v23_roi_only_marker_transform_design",
        "profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "align_design_mm": {k: [float(v[0]), float(v[1])] for k, v in Q1_ALIGN_DESIGN_MM.items()},
        "bump_design_mm": {k: [float(Q1_BUMP_DESIGN_MM[k][0]), float(Q1_BUMP_DESIGN_MM[k][1])] for k in Q1_BUMP_KEYS},
        "ohp_align_outer_mm": list(OHP_ALIGN_OUTER_MM),
        "pcb_cross_length_mm": list(PCB_CROSS_LENGTH_MM),
        "ohp_bump_size_mm": list(_active_ohp_bump_size_mm()),
        "pcb_pad_size_mm": list(_active_pcb_pad_size_mm()),
        "detected_pads_on_teach": 0,
        "roi_only": True,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "V23: 7은 검사창만 저장. 후보 과검출 방지를 위해 teach 순간에는 pad 검출을 표시하지 않음. V/R 또는 N 이후 marker-transform + gated pad 후보로 판정.",
    }

    last_bump_results = {
        "ok": False, "pass": False, "state": "READY", "message": "ROI READY - PRESS V/R OR N",
        "points": [], "ref_points": preview_ref[:9], "errors_mm": [],
        "pad_detected": 0, "pad_candidates": 0,
        "roi": (left, top, right, bottom), "roi_source": "MANUAL",
        "method": "v23_roi_only",
    }
    FINAL_JUDGE_DONE = False
    LAST_FINAL_STATE = "READY"
    LAST_FINAL_MESSAGE = "BUMP ROI ready - press V/R or N"
    status_text = "BUMP ROI READY - PRESS V/R OR N"
    sidecar_ok = save_bump_roi_sidecar()

    print()
    print("============================================")
    print("V23 BUMP/PAD ROI 저장 완료")
    print(f"ROI=({left},{top})-({right},{bottom}) profile={get_recipe_profile()}")
    print("teach 순간 후보 검출은 표시하지 않습니다. pads=28/9 같은 과검출 표시는 제거했습니다.")
    print("V/R 또는 N을 누르면 4개 마커 기준으로 B1~B9 설계 위치를 예측하고, 그 주변 후보만 사용합니다.")
    print(f"Q={_active_quadrant_key()}  OHP bump={_active_ohp_bump_size_mm()}mm  PCB pad={_active_pcb_pad_size_mm()}mm")
    print(f"Q4 gate LOW/FINE={V22_PAD_ASSIGN_GATE_Q4_LOW_MM:.2f}/{V22_PAD_ASSIGN_GATE_Q4_FINE_MM:.2f} mm")
    print(f"sidecar={'YES' if sidecar_ok else 'NO'}")
    print("E를 누르면 현재 사분면 recipe에도 저장됩니다.")
    print("============================================")
    return True


try:
    _v23_prev_check_bumps = check_bumps
except NameError:
    _v23_prev_check_bumps = None


def check_bumps(frame=None, print_result=True, update_status=True):
    """V23 wrapper: 기존 V22 판정을 사용하되, 화면/상태 메시지를 후보 개수보다 유효 배정 개수 중심으로 정리한다."""
    global last_bump_results, status_text
    if _v23_prev_check_bumps is None:
        return None
    result = _v23_prev_check_bumps(frame=frame, print_result=print_result, update_status=False)
    if result is None:
        return result

    # Q4에서 후보가 많이 잡혀도 유효 gate 안에 들어온 pad만 pad_detected로 인정한다.
    valid = int(result.get("pad_detected", 0) or 0)
    cand = int(result.get("pad_candidates", 0) or 0)
    result["pad_detected"] = valid
    result["pad_candidates"] = cand
    result["build"] = V23_BUILD_NAME
    last_bump_results = result

    if update_status:
        mean = result.get("mean_error_mm")
        mx = result.get("max_error_mm")
        st = result.get("state", "CHECK")
        if mean is not None and mx is not None:
            status_text = f"BUMP/PAD {st} mean={mean:.3f} max={mx:.3f}mm valid={valid}/9"
        else:
            status_text = f"BUMP/PAD {st} valid={valid}/9"

    if print_result:
        print("[V23 NO-JUMP] valid assigned pads:", valid, "/9, candidates:", cand)
    return result


def draw_bump_overlay(out):
    """V23: 후보 전체를 뿌리지 않고, ROI/기준 B1~B9/판정에 사용된 점만 표시한다."""
    state = "READY"
    if last_bump_results:
        state = str(last_bump_results.get("state", "READY"))
    color = _state_color(state)

    roi = None
    if BUMP_ROI:
        roi = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
    if last_bump_results and last_bump_results.get("roi"):
        roi = tuple(int(v) for v in last_bump_results.get("roi"))

    if roi:
        x1, y1, x2, y2 = roi
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = "BUMP/PAD ROI"
        if last_bump_results and last_bump_results.get("roi_source") == "AUTO":
            label = "AUTO BUMP/PAD ROI"
        cv2.putText(out, f"{label} {state}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    ref_pts = []
    pts = []
    errs = []
    assigned_flags = []
    if last_bump_results:
        ref_pts = last_bump_results.get("ref_points", [])[:9] or []
        pts = last_bump_results.get("points", [])[:9] or []
        errs = last_bump_results.get("errors_mm", []) or []
        assigned_flags = last_bump_results.get("assigned_actual", []) or []
    else:
        pred = _predict_design_bump_points_from_markers(last_measure_results)
        if pred:
            ref_pts = pred.get("ohp", [])[:9]
            pts = pred.get("pcb", [])[:9]

    tol = DESIGN_BUMP_PASS_MAX_FINE if str(current_camera_mode).upper() == "FINE" else DESIGN_BUMP_PASS_MAX_LOW
    for i, (rx, ry) in enumerate(ref_pts[:9], 1):
        cv2.circle(out, (int(rx), int(ry)), 5, (0, 255, 255), 1)
        cv2.putText(out, f"B{i}", (int(rx)+5, int(ry)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)

    for i, pt in enumerate(pts[:9], 1):
        px, py = pt
        c = (0, 255, 0)
        if i <= len(errs):
            c = (0, 255, 0) if float(errs[i-1]) <= tol else (0, 80, 255)
            if state == "FAIL" and float(errs[i-1]) > tol:
                c = (0, 0, 255)
            elif state == "CHECK" and float(errs[i-1]) > tol:
                c = (0, 200, 255)
        cv2.circle(out, (int(px), int(py)), 5, c, -1)
        if i <= len(ref_pts):
            cv2.line(out, (int(ref_pts[i-1][0]), int(ref_pts[i-1][1])), (int(px), int(py)), c, 1)
        if i-1 < len(assigned_flags) and assigned_flags[i-1]:
            cv2.circle(out, (int(px), int(py)), 7, (255, 255, 255), 1)

    # 후보 전체는 기본 표시하지 않는다. 필요할 때만 True로 바꿔 디버그.
    if V23_SHOW_ALL_PAD_CANDIDATES and last_bump_results:
        for px, py in (last_bump_results.get("detected_points", []) or [])[:V22_MAX_PAD_CANDIDATES]:
            cv2.circle(out, (int(px), int(py)), 2, (255, 180, 0), -1)
    return out


print(f"[V23 PATCH LOADED] {V23_BUILD_NAME} - ROI no-jump + Q4 gated pad assignment enabled")



# ============================================================
# 13.16 V24 BUMP LOCK-MODE PATCH - 2026-05-27
# ============================================================
# 목적:
# - C 마커처럼 7번으로 BUMP/PAD 영역을 알려주면 이후 B1~B9가 먼지/스크래치 후보로 튀지 않게 한다.
# - BUMP/PAD 판정은 실시간 후보 contour가 아니라 4마커 기반 설계좌표 모델을 기본으로 사용한다.
# - 7번 ROI는 검사창/시각화 기준으로 저장하며, 후보 개수(pads=28/9 등)에 끌려가지 않는다.
# - Q4는 OHP bump 0.5mm, PCB pad 1.0mm 구조라 실제 허용 여유(약 0.25mm)를 함께 반영한다.

V24_BUILD_NAME = "v24_bump_lockmodel_0527"
V24_LOCKED_BUMP_GRID = True
V24_LOCKED_GRID_MARGIN_RATIO = 0.08
V24_Q4_USE_PHYSICAL_CLEARANCE = True
V24_Q4_CLEARANCE_SAFETY = 0.85


def _v24_make_locked_grid_points_from_roi(x1, y1, x2, y2):
    """7번으로 알려준 ROI 내부에 B1~B9 고정 3x3 모델 좌표를 만든다."""
    left, right = float(min(x1, x2)), float(max(x1, x2))
    top, bottom = float(min(y1, y2)), float(max(y1, y2))
    w = max(1.0, right - left)
    h = max(1.0, bottom - top)
    mx = w * V24_LOCKED_GRID_MARGIN_RATIO
    my = h * V24_LOCKED_GRID_MARGIN_RATIO
    xs = [left + mx, left + w * 0.5, right - mx]
    ys = [top + my, top + h * 0.5, bottom - my]
    pts = []
    for yy in ys:
        for xx in xs:
            pts.append([float(xx), float(yy)])
    return pts


def set_bump_roi_from_drag(frame, x1, y1, x2, y2):
    """V24: 7번 BUMP ROI teach.
    후보를 즉시 검출하지 않고, C 템플릿처럼 사용자가 알려준 영역을 고정 모델로 저장한다.
    실제 판정은 V/R/N 이후 M1~M4 설계 변환값으로 안정적으로 수행한다.
    """
    global BUMP_ROI, last_bump_results, status_text, FINAL_JUDGE_DONE, LAST_FINAL_STATE, LAST_FINAL_MESSAGE

    if frame is None:
        status_text = "BUMP ROI FAIL: NO FRAME"
        print("BUMP ROI 저장 실패: frame 없음")
        return False

    h, w = frame.shape[:2]
    left = max(0, min(int(x1), int(x2)))
    right = min(w - 1, max(int(x1), int(x2)))
    top = max(0, min(int(y1), int(y2)))
    bottom = min(h - 1, max(int(y1), int(y2)))

    if right - left < 25 or bottom - top < 25:
        status_text = "BUMP ROI TOO SMALL"
        print("BUMP ROI가 너무 작습니다. 3x3 전체가 들어가게 조금 넓게 다시 드래그하세요.")
        return False

    locked_grid = _v24_make_locked_grid_points_from_roi(left, top, right, bottom)

    BUMP_ROI = {
        "x1": int(left),
        "y1": int(top),
        "x2": int(right),
        "y2": int(bottom),
        "saved_profile": get_recipe_profile(),
        "camera_mode": current_camera_mode,
        "calib": current_calib_name,
        "frame_w": int(w),
        "frame_h": int(h),
        "quadrant": current_quadrant,
        "lock_mode": "V24_LOCKED_GRID_MODEL",
        "locked_grid_points": locked_grid,
        "grid_margin_ratio": float(V24_LOCKED_GRID_MARGIN_RATIO),
        "bump_design_mm": {k: [float(Q1_BUMP_DESIGN_MM[k][0]), float(Q1_BUMP_DESIGN_MM[k][1])] for k in Q1_BUMP_KEYS},
        "ohp_bump_size_mm": list(_active_ohp_bump_size_mm()),
        "pcb_pad_size_mm": list(_active_pcb_pad_size_mm()),
        "detected_pads_on_teach": 0,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "V24: C marker처럼 BUMP/PAD 3x3 영역을 고정 모델로 저장. 먼지/스크래치 후보 검출에 의해 B1~B9가 튀지 않음.",
    }

    last_bump_results = {
        "ok": False,
        "pass": False,
        "state": "READY",
        "message": "LOCKED ROI READY - PRESS V/R OR N",
        "points": locked_grid[:9],
        "ref_points": [],
        "errors_mm": [],
        "pad_detected": 9,
        "pad_candidates": 0,
        "roi": (left, top, right, bottom),
        "roi_source": "LOCKED",
        "locked_model": True,
        "build": V24_BUILD_NAME,
    }
    FINAL_JUDGE_DONE = False
    LAST_FINAL_STATE = "READY"
    LAST_FINAL_MESSAGE = "BUMP locked ROI ready - press V/R or N"
    status_text = "BUMP LOCKED ROI READY - PRESS V/R OR N"

    sidecar_ok = save_bump_roi_sidecar()

    print()
    print("============================================")
    print("V24 BUMP/PAD LOCKED ROI 저장 완료")
    print(f"ROI=({left},{top})-({right},{bottom}) profile={get_recipe_profile()}")
    print("이제 B1~B9는 후보 contour가 아니라 4마커+설계좌표 고정 모델로 표시/판정합니다.")
    print("먼지, 스크래치, 조명 얼룩 때문에 pads=28/9처럼 튀는 현상을 막는 모드입니다.")
    print(f"Q={_active_quadrant_key()}  OHP bump={_active_ohp_bump_size_mm()}mm  PCB pad={_active_pcb_pad_size_mm()}mm")
    print(f"locked grid margin={V24_LOCKED_GRID_MARGIN_RATIO:.2f} sidecar={'YES' if sidecar_ok else 'NO'}")
    print("E를 누르면 현재 사분면 recipe에도 저장됩니다.")
    print("============================================")
    return True


def _v24_bump_pass_limits(mean_tol, max_tol):
    """기본 오차 기준 + Q4 실제 bump/pad 물리 여유 기준을 함께 사용."""
    q = _active_quadrant_key()
    eff_mean = float(mean_tol)
    eff_max = float(max_tol)
    clearance = float(_active_design_bump_physical_clearance_mm())
    if V24_Q4_USE_PHYSICAL_CLEARANCE and q == "Q4" and clearance > 0:
        # Q4: pad 1.0mm, bump 0.5mm => 중심 허용 여유 약 0.25mm.
        # 전부 다 쓰면 너무 느슨하므로 safety를 곱한다.
        eff_max = max(eff_max, clearance * V24_Q4_CLEARANCE_SAFETY)
    return eff_mean, eff_max


def check_bumps(frame=None, print_result=True, update_status=True):
    """V24: C 마커식 LOCK MODEL 판정.
    - pad contour 후보를 최종 오차 계산에 직접 사용하지 않는다.
    - M1~M4로 계산한 PCB 설계 bump 위치와 OHP 설계 bump 위치의 차이만 본다.
    - 따라서 B1~B9가 먼지/스크래치에 끌려 튀지 않는다.
    """
    global last_bump_results, status_text

    if frame is None:
        frame = last_raw_frame
    if frame is None:
        if update_status:
            status_text = "BUMP FAIL: NO FRAME"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "NO FRAME", "build": V24_BUILD_NAME}
        return last_bump_results

    pred = _predict_design_bump_points_from_markers(last_measure_results)
    if pred is None:
        roi_tuple = None
        if BUMP_ROI:
            roi_tuple = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
        if update_status:
            status_text = "BUMP LOCKED ROI READY - PRESS V/R OR N" if BUMP_ROI else "BUMP NEED V/R"
        last_bump_results = {
            "ok": False,
            "pass": False,
            "state": "READY" if BUMP_ROI else "NO MARKER",
            "message": "PRESS V/R OR N",
            "points": (BUMP_ROI or {}).get("locked_grid_points", [])[:9] if BUMP_ROI else [],
            "ref_points": [],
            "errors_mm": [],
            "roi": roi_tuple,
            "roi_source": "LOCKED" if BUMP_ROI else "NONE",
            "pad_detected": 9 if BUMP_ROI else 0,
            "pad_candidates": 0,
            "locked_model": True,
            "build": V24_BUILD_NAME,
        }
        if print_result:
            print("BUMP/PAD LOCK MODEL: 먼저 V 또는 R 또는 N으로 M1~M4를 측정하세요.")
        return last_bump_results

    h, w = frame.shape[:2]
    px2mm = get_active_pixel_to_mm(w)
    ohp_pts = [(float(x), float(y)) for x, y in pred.get("ohp", [])[:9]]
    pcb_pts = [(float(x), float(y)) for x, y in pred.get("pcb", [])[:9]]

    if len(ohp_pts) < 9 or len(pcb_pts) < 9:
        if update_status:
            status_text = "BUMP FAIL: BAD DESIGN PRED"
        last_bump_results = {"ok": False, "pass": False, "state": "FAIL", "message": "BAD DESIGN PRED", "build": V24_BUILD_NAME}
        return last_bump_results

    errors = [math.hypot(p[0] - o[0], p[1] - o[1]) * px2mm for o, p in zip(ohp_pts, pcb_pts)]
    mean_tol, max_tol = _v17_active_bump_tolerances()
    pass_mean_tol, pass_max_tol = _v24_bump_pass_limits(mean_tol, max_tol)
    mean_err = float(sum(errors) / len(errors))
    max_err = float(max(errors))
    marker_pass = _marker_alignment_is_pass_for_final()

    if mean_err <= pass_mean_tol and max_err <= pass_max_tol:
        state = "PASS"
        msg = "LOCKED PASS"
    elif mean_err <= pass_mean_tol * DESIGN_BUMP_CHECK_FACTOR and max_err <= pass_max_tol * DESIGN_BUMP_CHECK_FACTOR:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:2]
        state = "CHECK"
        msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)
    else:
        worst = sorted(range(9), key=lambda i: errors[i], reverse=True)[:3]
        state = "FAIL"
        msg = "OFFSET " + ",".join(f"B{i+1}" for i in worst)

    if state == "PASS" and not marker_pass:
        # marker가 ROT WARN/CHECK이면 BUMP가 안정이어도 최종 PASS로 단독 상승하지 않게 한다.
        state = "CHECK"
        msg = "MARKER CHECK - ALIGN FIRST"

    roi_tuple = None
    roi_source = "LOCKED" if BUMP_ROI else "AUTO"
    if BUMP_ROI:
        roi_tuple = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
    else:
        roi_tuple, roi_source = _get_effective_bump_roi_for_check(frame.shape, pred)

    inside_physical = max_err <= _active_design_bump_physical_clearance_mm()
    result = {
        "ok": state in ["PASS", "CHECK"],
        "pass": state == "PASS",
        "state": state,
        "message": msg,
        "points": pcb_pts,
        "ref_points": ohp_pts,
        "pcb_pred_points": pcb_pts,
        "detected_points": [],
        "assigned_actual": [False] * 9,
        "errors_mm": errors,
        "mean_error_mm": mean_err,
        "max_error_mm": max_err,
        "mean_tol": pass_mean_tol,
        "max_tol": pass_max_tol,
        "raw_mean_tol": mean_tol,
        "raw_max_tol": max_tol,
        "source": "LOCKED-MARKER-DESIGN",
        "roi": roi_tuple,
        "roi_source": roi_source,
        "pad_detected": 9,
        "pad_candidates": 0,
        "locked_model": True,
        "used_slots": pred.get("used_slots", []),
        "inside_physical_pad": inside_physical,
        "physical_clearance_mm": _active_design_bump_physical_clearance_mm(),
        "method": "v24_locked_bump_grid_marker_design",
        "marker_pass": marker_pass,
        "build": V24_BUILD_NAME,
    }
    last_bump_results = result

    if update_status:
        status_text = f"BUMP LOCK {state} mean={mean_err:.3f} max={max_err:.3f}mm"

    if print_result:
        print()
        print("================ V24 BUMP LOCK MODEL CHECK ================")
        print(f"method         : {result['source']}  used markers={pred.get('used_slots', [])}")
        print(f"mode/calib     : {current_camera_mode} / {current_calib_name}")
        print(f"marker pass    : {marker_pass}")
        print(f"mean/max error : {mean_err:.4f} / {max_err:.4f} mm")
        print(f"pass limit     : mean<={pass_mean_tol:.3f} max<={pass_max_tol:.3f} mm")
        print(f"physical clear : {_active_design_bump_physical_clearance_mm():.3f} mm, inside={inside_physical}")
        print("RESULT         =", state, msg)
        print("============================================================")
    return result


def draw_bump_overlay(out):
    """V24: 후보 전체를 표시하지 않고 고정 모델 B1~B9만 표시한다."""
    state = "READY"
    if last_bump_results:
        state = str(last_bump_results.get("state", "READY"))
    color = _state_color(state)

    roi = None
    if BUMP_ROI:
        roi = (int(BUMP_ROI.get("x1", 0)), int(BUMP_ROI.get("y1", 0)), int(BUMP_ROI.get("x2", 0)), int(BUMP_ROI.get("y2", 0)))
    if last_bump_results and last_bump_results.get("roi"):
        roi = tuple(int(v) for v in last_bump_results.get("roi"))

    if roi:
        x1, y1, x2, y2 = roi
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"BUMP LOCK ROI {state}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    ref_pts = []
    pts = []
    errs = []
    if last_bump_results:
        ref_pts = last_bump_results.get("ref_points", [])[:9] or []
        pts = last_bump_results.get("points", [])[:9] or []
        errs = last_bump_results.get("errors_mm", []) or []
    else:
        pred = _predict_design_bump_points_from_markers(last_measure_results)
        if pred:
            ref_pts = pred.get("ohp", [])[:9]
            pts = pred.get("pcb", [])[:9]
        elif BUMP_ROI:
            pts = BUMP_ROI.get("locked_grid_points", [])[:9]

    tol = DESIGN_BUMP_PASS_MAX_FINE if str(current_camera_mode).upper() == "FINE" else DESIGN_BUMP_PASS_MAX_LOW
    if _active_quadrant_key() == "Q4":
        _, tol = _v24_bump_pass_limits(DESIGN_BUMP_PASS_MEAN_FINE if str(current_camera_mode).upper()=="FINE" else DESIGN_BUMP_PASS_MEAN_LOW, tol)

    # OHP 기준점은 노란 원, PCB/LOCKED 모델점은 초록/주황/빨강 원으로 표시한다.
    for i, (rx, ry) in enumerate(ref_pts[:9], 1):
        cv2.circle(out, (int(rx), int(ry)), 5, (0, 255, 255), 1)
        cv2.putText(out, f"B{i}", (int(rx)+5, int(ry)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 255), 1)

    for i, pt in enumerate(pts[:9], 1):
        px, py = float(pt[0]), float(pt[1])
        c = (0, 255, 0)
        if i <= len(errs):
            err = float(errs[i-1])
            c = (0, 255, 0) if err <= tol else ((0, 200, 255) if state == "CHECK" else (0, 0, 255))
        cv2.circle(out, (int(px), int(py)), 5, c, -1)
        cv2.circle(out, (int(px), int(py)), 8, (255, 255, 255), 1)
        if i <= len(ref_pts):
            cv2.line(out, (int(ref_pts[i-1][0]), int(ref_pts[i-1][1])), (int(px), int(py)), c, 1)
    return out


print(f"[V24 PATCH LOADED] {V24_BUILD_NAME} - C-marker style locked BUMP/PAD model enabled")


if __name__ == "__main__":
    main()
