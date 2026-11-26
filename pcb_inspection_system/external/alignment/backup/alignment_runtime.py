# -*- coding: utf-8 -*-
"""
external/alignment/alignment_runtime.py

팀원의 alignment_core.py를 동적으로 import해서 외부에서 안전하게 호출하는 wrapper.

원본 코드는 OpenCV 메인 루프를 main() 함수가 통째로 돌리지만,
이 wrapper는 별도 스레드에서 main()을 실행하고
_request_toolbar_action() 함수로 UI 버튼 이벤트를 큐에 넣어준다.

사용 예시:
    from external.alignment.alignment_runtime import AlignmentRuntime
    
    runtime = AlignmentRuntime()
    runtime.start()              # alignment_core 메인 루프 시작
    
    # 버튼 클릭 시
    runtime.request_action("ALIGN_1")
    runtime.request_action("LIGHT")
    
    # 종료
    runtime.stop()
"""

import os
import sys
import time
import threading
import importlib.util
from pathlib import Path


class AlignmentRuntime:
    """alignment_core.py를 통째로 import해서 별도 스레드에서 실행."""

    # 액션 이름 상수 (UI 버튼에서 사용)
    ACTION_ALIGN_1 = "ALIGN_1"
    ACTION_ALIGN_4 = "ALIGN_4"
    ACTION_JUDGE = "JUDGE"
    ACTION_COORD = "COORD"
    ACTION_QUAD = "QUAD"
    ACTION_LIGHT = "LIGHT"
    ACTION_FAN = "FAN"
    ACTION_MODE = "MODE"
    ACTION_CAM_RESET = "CAM_RESET"
    ACTION_QUIT = "QUIT"

    def __init__(self, core_path=None, log_fn=None):
        if core_path is None:
            here = Path(__file__).resolve().parent
            self.core_path = here / "alignment_core.py"
        else:
            self.core_path = Path(core_path)

        self.log = log_fn or (lambda msg: print(msg))
        self.mod = None
        self.thread = None
        self.started = False
        self._stopping = False

    def _import_module(self):
        if self.mod is not None:
            return True

        if not self.core_path.exists():
            self.log(f"[ALIGN][ERROR] file not found: {self.core_path}")
            return False

        old_cwd = os.getcwd()
        old_path = list(sys.path)

        try:
            target_dir = str(self.core_path.parent)
            os.chdir(target_dir)
            if target_dir not in sys.path:
                sys.path.insert(0, target_dir)

            unique_name = "embedded_alignment_core_runtime"
            spec = importlib.util.spec_from_file_location(
                unique_name, str(self.core_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            self.mod = mod
            self.log(f"[ALIGN] import OK: {self.core_path.name}")
            return True

        except Exception as e:
            self.log(f"[ALIGN][ERROR] import failed: {e}")
            import traceback
            self.log(traceback.format_exc())
            return False
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_path

    def start(self):
        if self.started:
            self.log("[ALIGN] already running")
            return False

        if not self._import_module():
            return False

        self._stopping = False
        self.thread = threading.Thread(
            target=self._run_main, daemon=True, name="alignment_main")
        self.thread.start()
        self.started = True
        self.log("[ALIGN] main loop thread started")
        return True

    def _run_main(self):
        try:
            target_dir = str(self.core_path.parent)
            old_cwd = os.getcwd()
            os.chdir(target_dir)
            self.mod.main()
            os.chdir(old_cwd)
            self.log("[ALIGN] main loop exit")
        except Exception as e:
            self.log(f"[ALIGN][ERROR] main() error: {e}")
            import traceback
            self.log(traceback.format_exc())
        finally:
            self.started = False

    def stop(self):
        if not self.started:
            return
        self._stopping = True
        self.request_action(self.ACTION_QUIT)
        self.log("[ALIGN] stop requested")

    def is_alive(self):
        return self.started and self.thread is not None and self.thread.is_alive()

    def request_action(self, action):
        if self.mod is None:
            self.log(f"[ALIGN][WARN] not loaded - action ignored: {action}")
            return False

        fn = getattr(self.mod, "_request_toolbar_action", None)
        if fn is None:
            self.log("[ALIGN][ERROR] _request_toolbar_action not found")
            return False

        try:
            fn(action)
            self.log(f"[ALIGN] action: {action}")
            return True
        except Exception as e:
            self.log(f"[ALIGN][ERROR] action failed: {e}")
            return False

    def call(self, func_name, *args, **kwargs):
        if self.mod is None:
            return None
        fn = getattr(self.mod, func_name, None)
        if fn is None or not callable(fn):
            self.log(f"[ALIGN][WARN] func not found: {func_name}")
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            self.log(f"[ALIGN][ERROR] {func_name} failed: {e}")
            return None

    def get(self, name, default=None):
        if self.mod is None:
            return default
        return getattr(self.mod, name, default)

    def set(self, name, value):
        if self.mod is None:
            return False
        try:
            setattr(self.mod, name, value)
            return True
        except Exception:
            return False

    # 편의 메서드
    def align_single(self):
        return self.request_action(self.ACTION_ALIGN_1)

    def align_multi(self):
        return self.request_action(self.ACTION_ALIGN_4)

    def final_judge(self):
        return self.request_action(self.ACTION_JUDGE)

    def toggle_light(self):
        return self.request_action(self.ACTION_LIGHT)

    def toggle_fan(self):
        return self.request_action(self.ACTION_FAN)

    def toggle_mode(self):
        return self.request_action(self.ACTION_MODE)

    def reconnect_camera(self):
        return self.request_action(self.ACTION_CAM_RESET)

    def open_coord_popup(self):
        return self.request_action(self.ACTION_COORD)

    def open_quadrant_popup(self):
        return self.request_action(self.ACTION_QUAD)

    def get_status(self):
        if self.mod is None:
            return {"loaded": False, "alive": False}
        return {
            "loaded": True,
            "alive": self.is_alive(),
            "current_x": self.get("current_x", 0.0),
            "current_y": self.get("current_y", 0.0),
            "step_size": self.get("STEP_SIZE", 0.2),
            "current_slot": self.get("current_slot", "1"),
            "current_quadrant": self.get("current_quadrant", None),
            "current_quadrant_mode": self.get("current_quadrant_mode", "NONE"),
            "current_recipe_file": self.get("current_recipe_file", "NONE"),
            "camera_mode": self.get("current_camera_mode", "LOW"),
            "camera_w": self.get("current_camera_w", 0),
            "camera_h": self.get("current_camera_h", 0),
            "use_undistort": self.get("USE_UNDISTORT", False),
            "grbl_connected": self.get("ser", None) is not None,
            "camera_connected": (
                self.get("cap", None) is not None
                and getattr(self.get("cap", None), "isOpened", lambda: False)()
            ),
            "light_on": self.get("LIGHT_ON", False),
            "fan_on": self.get("FAN_ON", False),
            "status_text": self.get("status_text", "READY"),
        }


if __name__ == "__main__":
    print("[TEST] AlignmentRuntime")
    rt = AlignmentRuntime()
    if rt._import_module():
        print("[TEST] import OK")
        for name in ["auto_align", "auto_align_multi_markers",
                     "turn_light_on", "_request_toolbar_action"]:
            exists = hasattr(rt.mod, name)
            print(f"  - {name}: {'OK' if exists else 'MISSING'}")
    else:
        print("[TEST] import failed")
