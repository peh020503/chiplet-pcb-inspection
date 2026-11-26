# -*- coding: utf-8 -*-
"""
quality/motion_controller.py

Arduino/GRBL XY stage + light controller.

Keys used from quality_view.py:
- W/A/S/D : manual jog
- L       : light on/off
- Z       : set current position as software origin
- H       : go to software origin
- Y then 1q/2q/3q/4q + Enter : move to quadrant HOME
- Y then 1s/2s/3s/4s + Enter : move to quadrant START
"""

import os
import json
import time
from dataclasses import dataclass

try:
    import serial
except ImportError:
    serial = None


DEFAULT_PORT = os.environ.get("PCB_MOTION_PORT", "COM3")
DEFAULT_BAUD = int(os.environ.get("PCB_MOTION_BAUD", "115200"))
DEFAULT_FEEDRATE = float(os.environ.get("PCB_MOTION_FEEDRATE", "200"))
DEFAULT_STEP_SIZE = float(os.environ.get("PCB_MOTION_STEP", "1.0"))

STAGE_STATE_PATH = os.environ.get(
    "PCB_STAGE_STATE_PATH",
    r"C:\jun\pcb_inspection_system\stage_state.json",
)

QUADRANT_OFFSET_MM = float(os.environ.get("PCB_QUADRANT_OFFSET_MM", "15.0"))

QUADRANT_HOME_COORDS = {
    # Swapped mapping:
    # 1q -> old Q2
    # 2q -> old Q1
    # 3q -> old Q4
    # 4q -> old Q3
    "Q1": (-QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q2": ( QUADRANT_OFFSET_MM,  QUADRANT_OFFSET_MM),
    "Q3": ( QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
    "Q4": (-QUADRANT_OFFSET_MM, -QUADRANT_OFFSET_MM),
}

QUADRANT_START_OFFSET_MM = float(os.environ.get("PCB_QUADRANT_START_OFFSET_MM", "0.30"))

QUADRANT_START_OFFSETS = {
    "Q1": (-QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q2": ( QUADRANT_START_OFFSET_MM, -QUADRANT_START_OFFSET_MM),
    "Q3": ( QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
    "Q4": (-QUADRANT_START_OFFSET_MM,  QUADRANT_START_OFFSET_MM),
}

@dataclass
class MotionState:
    connected: bool = False
    light_on: bool = False
    step_size: float = DEFAULT_STEP_SIZE
    feedrate: float = DEFAULT_FEEDRATE
    port: str = DEFAULT_PORT
    baud: int = DEFAULT_BAUD
    current_x: float = 0.0
    current_y: float = 0.0
    current_quadrant: str | None = None
    current_quadrant_mode: str = "NONE"


class MotionController:
    def __init__(
        self,
        port: str = DEFAULT_PORT,
        baud: int = DEFAULT_BAUD,
        feedrate: float = DEFAULT_FEEDRATE,
        step_size: float = DEFAULT_STEP_SIZE,
        log_func=print,
    ):
        self.port = port
        self.baud = int(baud)
        self.feedrate = float(feedrate)
        self.step_size = float(step_size)
        self.log = log_func
        self.ser = None
        self.light_on = False

        self.current_x = 0.0
        self.current_y = 0.0
        self.current_quadrant = None
        self.current_quadrant_mode = "NONE"

        self._load_stage_state()

    @property
    def connected(self) -> bool:
        return self.ser is not None

    def state(self) -> MotionState:
        return MotionState(
            connected=self.connected,
            light_on=self.light_on,
            step_size=self.step_size,
            feedrate=self.feedrate,
            port=self.port,
            baud=self.baud,
            current_x=self.current_x,
            current_y=self.current_y,
            current_quadrant=self.current_quadrant,
            current_quadrant_mode=self.current_quadrant_mode,
        )

    def connect(self) -> bool:
        if self.connected:
            self.log(f"[MOTION] already connected: {self.port}")
            return True

        if serial is None:
            self.log("[MOTION][ERROR] pyserial is not installed. Run: pip install pyserial")
            return False

        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(4.0)

            self.ser.reset_input_buffer()
            self.ser.write(b"\r\n\r\n")
            time.sleep(1.0)
            self.ser.reset_input_buffer()

            self.log(f"[MOTION] Arduino connected: {self.port}, baud={self.baud}")

            self.send_cmd("$X")
            self.send_cmd("G91")
            self.send_cmd("G21")
            self.light(True)

            return True

        except Exception as exc:
            self.log(f"[MOTION][ERROR] connect failed: {exc}")
            self.ser = None
            return False

    def disconnect(self) -> None:
        if self.ser is None:
            return

        try:
            self.light(False)
            self.ser.close()
            self.log("[MOTION] disconnected")
        except Exception as exc:
            self.log(f"[MOTION][WARN] disconnect error: {exc}")
        finally:
            self.ser = None

    def send_cmd(self, cmd: str) -> None:
        clean = str(cmd).strip()
        if not clean:
            return

        if not self.connected:
            self.log("[MOTION][WARN] Arduino is not connected")
            return

        try:
            self.ser.write((clean + "\r\n").encode("ascii", errors="ignore"))
            self.log(f"[MOTION] TX: {clean}")
            time.sleep(0.03)
        except Exception as exc:
            self.log(f"[MOTION][ERROR] send failed: {exc}")

    def unlock(self) -> None:
        self.send_cmd("$X")

    def light(self, on: bool | None = None) -> None:
        if on is None:
            on = not self.light_on

        if on:
            self.send_cmd("M3 S1000")
            self.light_on = True
            self.log("[MOTION] Light ON")
        else:
            self.send_cmd("M5")
            self.light_on = False
            self.log("[MOTION] Light OFF")

    def set_step(self, value: float) -> None:
        value = float(value)
        if value <= 0:
            raise ValueError("step size must be positive")
        self.step_size = value
        self.log(f"[MOTION] Step size = {self.step_size:.3f} mm")

    def set_feedrate(self, value: float) -> None:
        value = float(value)
        if value <= 0:
            raise ValueError("feedrate must be positive")
        self.feedrate = value
        self.log(f"[MOTION] Feedrate = {self.feedrate:.1f}")

    def _save_stage_state(self, reason: str = "") -> None:
        data = {
            "current_x": float(self.current_x),
            "current_y": float(self.current_y),
            "current_quadrant": self.current_quadrant,
            "current_quadrant_mode": self.current_quadrant_mode,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
            "port": self.port,
        }

        try:
            with open(STAGE_STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            self.log(f"[MOTION][WARN] state save failed: {exc}")

    def _load_stage_state(self) -> None:
        if not os.path.exists(STAGE_STATE_PATH):
            return

        try:
            with open(STAGE_STATE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.current_x = float(data.get("current_x", 0.0))
            self.current_y = float(data.get("current_y", 0.0))
            self.current_quadrant = data.get("current_quadrant", None)
            self.current_quadrant_mode = data.get("current_quadrant_mode", "NONE")

            self.log(
                f"[MOTION] state loaded: X={self.current_x:.3f}, "
                f"Y={self.current_y:.3f}, Q={self.current_quadrant}, "
                f"mode={self.current_quadrant_mode}"
            )

        except Exception as exc:
            self.log(f"[MOTION][WARN] state load failed: {exc}")
            self.current_x = 0.0
            self.current_y = 0.0
            self.current_quadrant = None
            self.current_quadrant_mode = "NONE"

    def set_origin(self) -> None:
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_quadrant = None
        self.current_quadrant_mode = "ORIGIN"
        self._save_stage_state(reason="set_origin_Z")
        self.log("[MOTION] origin set: X=0.000, Y=0.000")

    def move_relative(self, dx_mm: float, dy_mm: float, reason: str = "move") -> None:
        dx_mm = float(dx_mm)
        dy_mm = float(dy_mm)

        if self.connected:
            self.send_cmd("G91")
            self.send_cmd("G21")
            self.send_cmd(f"G0 X{dx_mm:.3f} Y{dy_mm:.3f} F{self.feedrate:.0f}")

        self.current_x += dx_mm
        self.current_y += dy_mm
        self._save_stage_state(reason=reason)

        self.log(f"[MOTION] pos: X={self.current_x:.3f}, Y={self.current_y:.3f}")

    def go_to_coordinate(self, target_x: float, target_y: float) -> None:
        target_x = float(target_x)
        target_y = float(target_y)

        dx = target_x - self.current_x
        dy = target_y - self.current_y

        self.log(
            f"[MOTION] go coord: current=({self.current_x:.3f},{self.current_y:.3f}) "
            f"target=({target_x:.3f},{target_y:.3f}) "
            f"move=({dx:.3f},{dy:.3f})"
        )

        self.move_relative(dx, dy, reason="go_to_coordinate")

    def go_origin(self) -> None:
        self.go_to_coordinate(0.0, 0.0)
        self.current_quadrant = None
        self.current_quadrant_mode = "ORIGIN"
        self._save_stage_state(reason="go_origin_H")
        self.log("[MOTION] origin reached")

    def parse_quadrant_input(self, text_value: str):
        s = str(text_value).strip().lower().replace(" ", "")
        if not s:
            raise ValueError("empty quadrant input")

        if s.startswith("q") and len(s) >= 2:
            qnum = s[1]
            kind_char = "q"
        else:
            qnum = s[0]
            kind_char = "s" if "s" in s else "q"

        if qnum not in "1234":
            raise ValueError("Use 1q/2q/3q/4q or 1s/2s/3s/4s")

        quadrant = f"Q{qnum}"
        hx, hy = QUADRANT_HOME_COORDS[quadrant]

        if kind_char == "s":
            ox, oy = QUADRANT_START_OFFSETS[quadrant]
            return hx + ox, hy + oy, quadrant, "START", f"{quadrant}_START"

        return hx, hy, quadrant, "HOME", f"{quadrant}_HOME"

    def move_to_quadrant(self, text_value: str):
        tx, ty, quadrant, qmode, label = self.parse_quadrant_input(text_value)

        self.current_quadrant = quadrant
        self.current_quadrant_mode = qmode

        self.log(f"[MOTION] quadrant move: {label} -> X={tx:.3f}, Y={ty:.3f}")
        self.go_to_coordinate(tx, ty)

        self.current_quadrant = quadrant
        self.current_quadrant_mode = qmode
        self._save_stage_state(reason=f"move_{label}")

        return tx, ty, quadrant, qmode, label

    def move_x(self, dx_mm: float) -> None:
        self.move_relative(dx_mm, 0.0, reason="jog_x")

    def move_y(self, dy_mm: float) -> None:
        self.move_relative(0.0, dy_mm, reason="jog_y")

    def move_left(self) -> None:
        self.move_x(-self.step_size)

    def move_right(self) -> None:
        self.move_x(self.step_size)

    def move_up(self) -> None:
        self.move_y(-self.step_size)

    def move_down(self) -> None:
        self.move_y(self.step_size)

    # =========================================================
    # 신규 추가된 수동 이동(jog) 컨트롤 메서드
    # =========================================================
    def jog(self, key: str, fast: bool = False) -> None:
        k = str(key).lower()
        step = self.step_size
        
        # 'W/A/S/D' 대문자로 누르거나 fast=True인 경우 더 멀리 이동
        if fast:
            step *= 5.0  

        dx = 0.0
        dy = 0.0

        if k == "w" or k == "up":
            dy = step
        elif k == "s" or k == "down":
            dy = -step
        elif k == "a" or k == "left":
            dx = step     
        elif k == "d" or k == "right":
            dx = -step    
        else:
            return

        # move_relative를 이용해 실제 아두이노로 G-code 전송
        self.move_relative(dx, dy, reason=f"jog_{k}")