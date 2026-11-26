import json
import os
from pathlib import Path
import serial.tools.list_ports
import cv2

# 디렉토리 기본 경로 설정
PROJECT_DIR = Path(__file__).resolve().parent
if PROJECT_DIR.name == "core":
    PROJECT_DIR = PROJECT_DIR.parent.parent.parent

APP_DIR = PROJECT_DIR
WORK_DIR = PROJECT_DIR / "work"
RESULTS_DIR = PROJECT_DIR / "results"
CAPTURED_DIR = PROJECT_DIR / "captured"
SAMPLES_DIR = PROJECT_DIR / "samples"
EXTERNAL_DIR = PROJECT_DIR / "external"
SETTINGS_FILE = PROJECT_DIR / "settings.json"

# [자동 하드웨어 설정]
def auto_detect_hardware():
    ports = list(serial.tools.list_ports.comports())
    detected_com = ports[0].device if ports else "COM3"
    detected_cam = 0
    for i in range(3):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            detected_cam = i
            cap.release()
            break
    return {"COM_PORT": detected_com, "CAM_ID": detected_cam}

if not SETTINGS_FILE.exists():
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(auto_detect_hardware(), f, indent=4)

with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
    user_config = json.load(f)

# 설정값들
COM_PORT = user_config.get("COM_PORT", "COM3")
CAM_ID = user_config.get("CAM_ID", 0)
JOG_COMMAND_WAIT_SEC = 0.05
JOG_COMMAND_READ_SEC = 0.05
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# [경로 설정]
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