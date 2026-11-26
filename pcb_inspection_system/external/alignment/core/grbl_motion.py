# core/grbl_motion.py
# V24 SAFE CLEAN 기준 GRBL 모션 모듈
# - connect_grbl(): serial 객체 또는 None 반환
# - move_stage_screen(): $J 사용 금지, G91 G21 G0 한 줄 전송

import time
import serial
from . import _state
from . import config


def connect_grbl():
    try:
        if _state.ser is not None and getattr(_state.ser, "is_open", False):
            _state.ser.close()

        s = serial.Serial(config.PORT, config.BAUD, timeout=1)
        _state.ser = s

        print("GRBL 부팅 대기 4초...")
        time.sleep(4.0)

        try:
            s.reset_input_buffer()
            s.write(b"\r\n\r\n")
            s.flush()
            time.sleep(1.0)
        except Exception:
            pass

        print("GRBL 연결 성공")
        return s

    except Exception as e:
        print(f"[GRBL] Connection failed on {config.PORT}: {e}")
        _state.ser = None
        return None


def read_grbl(s=None, max_time=0.15, show=True):
    if s is None:
        s = _state.ser

    if s is None or not getattr(s, "is_open", False) or max_time <= 0:
        return ""

    text = ""
    try:
        start = time.time()
        while time.time() - start < max_time:
            while getattr(s, "in_waiting", 0):
                line = s.readline().decode(errors="ignore").strip()
                if line:
                    if show:
                        print("  응답:", line)
                    text += line + "\n"
            time.sleep(0.003)
    except Exception as e:
        print("응답 읽기 오류:", e)

    return text


def send_cmd(cmd, wait=None, show=True, read_time=None):
    s = _state.ser
    if s is None or not getattr(s, "is_open", False):
        return False

    if wait is None:
        wait = config.JOG_COMMAND_WAIT_SEC
    if read_time is None:
        read_time = config.JOG_COMMAND_READ_SEC

    try:
        if show:
            print("[CMD]", cmd)

        s.write((cmd + "\r\n").encode("ascii", errors="ignore"))
        s.flush()

        if wait and wait > 0:
            time.sleep(wait)

        read_grbl(s, max_time=read_time, show=show)
        return True

    except Exception as e:
        print("명령 전송 실패:", e)
        return False


def init_grbl():
    send_cmd("$X", wait=0.5, show=True, read_time=0.2)
    send_cmd("G91", wait=0.2, show=True, read_time=0.1)
    send_cmd("G21", wait=0.2, show=True, read_time=0.1)
    send_cmd(f"M3 S{config.LIGHT_POWER}", wait=0.5, show=True, read_time=0.2)

    _state.LIGHT_ON = True

    send_cmd("M9", wait=0.2, show=False, read_time=0.1)
    _state.FAN_ON = False

    print("GRBL 초기화 완료 / 조명 ON / 팬 OFF")


def turn_light_on():
    ok = send_cmd(f"M3 S{config.LIGHT_POWER}", wait=0.3, show=True, read_time=0.15)
    if ok:
        _state.LIGHT_ON = True
        print("LIGHT ON  (M3)")
    return ok


def turn_light_off():
    ok = send_cmd("M5", wait=0.2, show=True, read_time=0.15)
    if ok:
        _state.LIGHT_ON = False
        print("LIGHT OFF (M5)")
    return ok


def turn_fan_on():
    ok = send_cmd("M8", wait=0.3, show=True, read_time=0.15)
    if ok:
        _state.FAN_ON = True
        print("COOLING FAN ON  (M8)")
    return ok


def turn_fan_off():
    ok = send_cmd("M9", wait=0.3, show=True, read_time=0.15)
    if ok:
        _state.FAN_ON = False
        print("COOLING FAN OFF (M9)")
    return ok


def move_stage_screen(dx_screen_mm, dy_screen_mm, feedrate):
    if _state.ser is None or not getattr(_state.ser, "is_open", False):
        print("[GRBL] move failed: not connected")
        return False

    cmd_x = config.MOTOR_X_SIGN * float(dx_screen_mm)
    cmd_y = config.MOTOR_Y_SIGN * float(dy_screen_mm)

    if getattr(config, "FAST_JOG_COMMAND_MODE", True):
        cmd = f"G91 G21 G0 X{cmd_x:.4f} Y{cmd_y:.4f} F{int(feedrate)}"
        ok = send_cmd(
            cmd,
            wait=config.JOG_COMMAND_WAIT_SEC,
            show=True,
            read_time=config.JOG_COMMAND_READ_SEC,
        )
    else:
        send_cmd("G91", wait=0.02, show=False, read_time=0.03)
        send_cmd("G21", wait=0.02, show=False, read_time=0.03)
        cmd = f"G0 X{cmd_x:.4f} Y{cmd_y:.4f} F{int(feedrate)}"
        ok = send_cmd(cmd, wait=0.05, show=True, read_time=0.15)

    if ok:
        # UI 표시 좌표는 화면 기준으로 갱신
        _state.current_x = float(getattr(_state, "current_x", 0.0)) + float(dx_screen_mm)
        _state.current_y = float(getattr(_state, "current_y", 0.0)) + float(dy_screen_mm)

        try:
            save_stage_state = getattr(_state, "save_stage_state", None)
            if callable(save_stage_state):
                save_stage_state(reason="move")
        except Exception:
            pass

    return ok
