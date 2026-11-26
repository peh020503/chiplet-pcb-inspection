from dataclasses import dataclass
import os
from pathlib import Path

# 경로 설정
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
APP_DIR = PROJECT_DIR
WORK_DIR = PROJECT_DIR / "work"
RESULTS_DIR = PROJECT_DIR / "results"
CAPTURED_DIR = PROJECT_DIR / "captured"
SAMPLES_DIR = PROJECT_DIR / "samples"
EXTERNAL_DIR = PROJECT_DIR / "external"

# ==========================================
# V24 SAFE CLEAN 기준 정렬 및 모션 제어 설정
# ==========================================
PORT = os.environ.get("PCB_MOTION_PORT", "COM3")
BAUD = 115200
CAM_ID = int(os.environ.get("PCB_CAMERA_ID", "1"))

LIGHT_POWER = 1000
FAN_POWER = 1000

# ==========================================
# V24 카메라 설정
# ==========================================
CAMERA_REQUEST_FPS = 15
START_EXPOSURE = -4
LOW_W, LOW_H = 1024, 768
FINE_W, FINE_H = 1600, 1200
LOW_UNDISTORT_DEFAULT = False
FINE_UNDISTORT_DEFAULT = True

# ==========================================
# V24 모터/JOG 설정
# ==========================================
FAST_JOG_COMMAND_MODE = True
JOG_COMMAND_WAIT_SEC = 0.005
JOG_COMMAND_READ_SEC = 0.015

MOTOR_X_SIGN = -1
MOTOR_Y_SIGN = 1
AUTO_X_SIGN = -1
AUTO_Y_SIGN = -1

STEP_SIZE = 0.2
JOG_STEP_PRESETS = [0.05, 0.2, 1.0, 3.0]
FAST_JOG_MULT = 5.0

JOG_FEEDRATE = 150
JOG_FEEDRATE_FAST = 500
AUTO_FEEDRATE = 120

# 자동정렬
LOW_TOLERANCE_MM = 0.120
FINE_TOLERANCE_MM = 0.050
TOLERANCE_MM = LOW_TOLERANCE_MM
TOLERANCE_PX = 3.0

AUTO_ALIGN_UNTIL_OK = True
LOW_AUTO_MAX_ITERS = 20
FINE_AUTO_MAX_ITERS = 5
AUTO_HARD_MAX_ITERS = 200
AUTO_MAX_ITERS = LOW_AUTO_MAX_ITERS
AUTO_TOTAL_LIMIT_MM = 0.60
AUTO_SETTLE_SEC = 0.20

ERROR_INCREASE_STOP_RATIO = 1.25
ERROR_INCREASE_MAX_COUNT = 2

COARSE_ERROR_MM = 0.15
COARSE_GAIN = 0.60
COARSE_MAX_STEP_MM = 0.050

MID_ERROR_MM = 0.05
MID_GAIN = 0.45
MID_MAX_STEP_MM = 0.020

FINE_GAIN = 0.28
FINE_MAX_STEP_MM = 0.008

# 4마커 평균 자동정렬
MULTI_MIN_MARKERS = 2
MULTI_GAIN_LOW = 0.55
MULTI_GAIN_FINE = 0.35
MULTI_MAX_STEP_LOW_MM = 0.080
MULTI_MAX_STEP_FINE_MM = 0.025
MULTI_MAX_ITERS = 40
MULTI_TOTAL_LIMIT_MM = 1.20
MULTI_RESIDUAL_WARN_MM = 0.150
MULTI_RESIDUAL_STOP_MM = 0.350

# pixel -> mm
PIXEL_TO_MM_LOW = 0.01613
PIXEL_TO_MM_FINE = PIXEL_TO_MM_LOW * (LOW_W / FINE_W)
PIXEL_TO_MM_LIVE = PIXEL_TO_MM_LOW

# 검출 설정
SEARCH_RADIUS_X = 360
SEARCH_RADIUS_Y = 280
THRESH_BLOCK = 51
THRESH_C = 7
CROSS_LINE_LEN = 35
CROSS_LINE_THICKNESS = 5
INTERSECTION_DILATE = 9
MIN_HORIZONTAL_ARM_PX = 18
MIN_VERTICAL_TOTAL_PX = 28
MIN_VERTICAL_ONE_ARM_PX = 12
MAX_TARGET_DIST_PX = 520
USE_TEMPLATE_FIRST = True
TEMPLATE_MIN_SCORE = 0.30

# 시작 상태
START_WITH_EMPTY_SESSION = True
STAGE_STATE_AUTOSAVE = False

# 사분면 좌표
QUADRANT_OFFSET_MM = 15.0
QUADRANT_HOME_COORDS = {
    "Q1": ( QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q2": (-QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q3": (-QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
    "Q4": ( QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
}

QUADRANT_START_OFFSET_MM = 0.30
QUADRANT_START_OFFSETS = {
    "Q1": ( QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q2": (-QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q3": (-QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
    "Q4": ( QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# ============================================================
# V24 compatibility paths / missing constants
# ============================================================
ALIGN_DIR = PROJECT_DIR / "external" / "alignment"
BASE_DIR = str(ALIGN_DIR)

REFERENCE_FILE = str(ALIGN_DIR / "alignment_targets_coordinate.json")
TEMPLATE_DIR = str(ALIGN_DIR / "alignment_templates")
DEBUG_DIR = str(ALIGN_DIR / "alignment_debug_coordinate")
MEASURE_LOG_FILE = str(ALIGN_DIR / "alignment_measure_log.csv")
STAGE_STATE_FILE = str(ALIGN_DIR / "stage_state.json")
RECIPE_DIR = str(ALIGN_DIR / "recipes")

CALIB_DIR = str(ALIGN_DIR / "calib")
CALIB_FILE_LOW = str(ALIGN_DIR / "calib" / "calib_20260526_scaled_default_1024x768.npz")
CALIB_FILE_FINE = str(ALIGN_DIR / "calib" / "calib_20260526_scaled_default_1600x1200.npz")

SHOW_RIGHT_PANEL = False
RIGHT_PANEL_W = 390
SHOW_ALL_MARKER_OVERLAY = True

TRACK_SEARCH_RADIUS_X = 170
TRACK_SEARCH_RADIUS_Y = 140
TRACK_FALLBACK_NORMAL = False
TRACK_REFERENCE_MODE = "TARGET"
TRACK_MIN_TEMPLATE_SCORE = 0.45

COORD_MOVE_MAX_MM = 50.0
COORD_MOVE_SETTLE_SEC = 0.35

BUMP_MIN_BLOB_AREA = 5
BUMP_MAX_BLOB_AREA = 5000

CAMERA_AUTO_RECONNECT = True
CAMERA_FAIL_RECONNECT_COUNT = 12
CAMERA_BLACK_MEAN_THRESHOLD = 3.0
CAMERA_BLACK_STD_THRESHOLD = 3.0
CAMERA_RECONNECT_COOLDOWN_SEC = 2.0

def get_active_tolerance_mm(mode=None):
    if mode is None:
        return TOLERANCE_MM
    if str(mode).upper() == "FINE":
        return FINE_TOLERANCE_MM
    return LOW_TOLERANCE_MM

def get_active_max_iters(mode=None):
    if mode is None:
        return AUTO_MAX_ITERS
    if str(mode).upper() == "FINE":
        return FINE_AUTO_MAX_ITERS
    return LOW_AUTO_MAX_ITERS

def get_active_pixel_to_mm(frame_w=None, mode=None):
    if frame_w is None:
        frame_w = FINE_W if str(mode).upper() == "FINE" else LOW_W
    return PIXEL_TO_MM_LOW * (LOW_W / max(1, int(frame_w)))

def path_from_env_or_default(env_name, default_path):
    raw = os.environ.get(env_name)
    return Path(raw) if raw else Path(default_path)

STAGE2_DIR = path_from_env_or_default("PCB_STAGE2_DIR", EXTERNAL_DIR / "stage2")
RULEBASED_DIR = path_from_env_or_default("PCB_RULEBASED_DIR", EXTERNAL_DIR / "rule_based")
CD_TOOL_PATH = path_from_env_or_default("PCB_CD_TOOL_PATH", EXTERNAL_DIR / "cd_tool" / "cd.py")
CALIBRATION_NPZ_PATH = path_from_env_or_default("PCB_CALIBRATION_NPZ", EXTERNAL_DIR / "calibration" / "camera_calibration.npz")

def ensure_runtime_dirs():
    for path in (WORK_DIR, RESULTS_DIR, CAPTURED_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)

def check_external_paths():
    return {
        "AI stage2 folder": STAGE2_DIR.exists(),
        "Rule-based folder": RULEBASED_DIR.exists(),
        "CD tool": CD_TOOL_PATH.exists(),
        "Camera calibration npz": CALIBRATION_NPZ_PATH.exists(),
    }


# ============================================================
# V24 data class compatibility
# core.detect / core.align 쪽에서 config.CrossDetectResult를 참조하는 경우 대응
# ============================================================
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

