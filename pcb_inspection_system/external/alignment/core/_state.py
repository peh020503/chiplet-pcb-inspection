# core/_state.py
"""
모든 모듈에서 공유하는 전역 상태(State) 변수 모음.
사용법: from . import _state 후 _state.current_x 형태로 접근
"""

# 하드웨어 및 카메라 객체
ser = None
cap = None
active_camera_id = None
active_camera_backend = None
active_camera_backend_name = None
camera_fail_count = 0
last_camera_reconnect_time = 0.0

# 런타임 토글/조절 가능한 변수들
USE_UNDISTORT = False
STEP_SIZE = 0.2
THRESH_C = 7
LIGHT_ON = False
FAN_ON = False

# 왜곡 보정 맵 및 상태
camera_K = None
camera_dist = None
map1 = None
map2 = None
current_calib_name = "NONE"

# 카메라 현재 상태
current_camera_mode = "LOW"  # LOW / FINE
current_camera_w = 1024
current_camera_h = 768

# 스테이지 및 목표 상태
current_x = 0.0
current_y = 0.0
current_slot = "1"
targets = {}
current_quadrant = None
current_quadrant_mode = "NONE"
current_recipe_file = "NONE"

# UI 및 마우스 상태
teach_mode = None
dragging = False
drag_start = None
drag_end = None
last_raw_frame = None
display_scale = 1.0
last_frame_shape = None
status_text = "READY"
display_mode = "raw"
click_move_mode = False

# 검출 및 결과 저장용
last_detect = None
last_debug = {
    "roi_box": None, "mask": None, "h_lines": None, "v_lines": None,
    "intersections": None, "candidates": [], "template_box": None, "template_score": None,
}
last_measure_results = []
last_geometry_summary = None

# 트래킹 관련
search_override_center = None
search_override_radius = None
search_override_label = ""

# 입력 모드 버퍼
coord_input_mode = False
coord_input_buffer = ""
quadrant_input_mode = False
quadrant_input_buffer = ""
step_input_mode = False
step_input_buffer = ""

# UI 패널/범프 관련 확장 변수
UI_MODE = "DEMO"
BUMP_ROI = None
last_bump_results = None
bump_teach_mode = False
BUMP_LAST_LIVE_TIME = 0.0
FINAL_JUDGE_DONE = False
FINAL_CLEAN_UNTIL = 0.0
LAST_FINAL_STATE = "READY"
LAST_FINAL_MESSAGE = "Press FINAL JUDGE"

# UI 툴바 버튼
TOOLBAR_BUTTONS = []
PENDING_TOOLBAR_ACTION = None
APP_NAV_BUTTONS = []
marker_status = {}