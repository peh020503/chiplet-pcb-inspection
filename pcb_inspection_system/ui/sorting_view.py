# -*- coding: utf-8 -*-
import os
import sys
import time
import threading
import importlib.util
from pathlib import Path
import tkinter as tk
from tkinter import ttk

try:
    import cv2
except Exception:
    cv2 = None

try:
    from PIL import Image, ImageTk
except Exception:
    Image = None
    ImageTk = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 실제 정렬 코드는 external/alignment가 아니라 external/align 폴더에 있음.
# 통합 UI에서도 이 단일 V24 파일을 불러와야 C/T 티칭, 렌더링, recipe 동작이 동일하게 유지됨.
ALIGN_DIR = PROJECT_ROOT / "external" / "align"

ALIGN_CANDIDATES = [
    ALIGN_DIR / "align_v24_dshow_undistort_bump_lockmodel_0527.py",
    ALIGN_DIR / "align_auto_equipment_button_full_v24_clean_fresh_fastjog_exp4_0525.py",
]

ALIGN_GLOB_PATTERNS = [
    "align_v24*.py",
    "align_auto_equipment_button_full_v24*.py",
    "*v24*.py",
]


class AlignmentBackend:
    def __init__(self, view):
        self.view = view
        self.mod = None
        self.started = False
        self.busy = False
        self._jog_busy = False
        self._last_jog_time = 0.0

    def log(self, msg):
        self.view.log(msg)


    def _patch_runtime_exports(self, mod):
        """
        modular core 구조일 때만 core 함수들을 runtime 최상위에 붙인다.
        현재 배포 구조는 external/align 단일 V24 파일이므로 보통 이 함수는 건너뛴다.
        """
        import importlib

        core_dir = ALIGN_DIR / "core"
        if not core_dir.exists():
            return

        if str(ALIGN_DIR) not in sys.path:
            sys.path.insert(0, str(ALIGN_DIR))

        try:
            core_state = importlib.import_module("core._state")
            core_config = importlib.import_module("core.config")

            mod._state = core_state
            mod.config = core_config

            for name in [
                "ser", "cap",
                "LIGHT_ON", "FAN_ON",
                "current_x", "current_y",
                "current_slot", "current_quadrant",
                "teach_mode", "dragging", "drag_start", "drag_end",
                "last_raw_frame", "last_frame_shape",
                "status_text", "display_mode",
                "click_move_mode",
            ]:
                if hasattr(core_state, name):
                    try:
                        setattr(mod, name, getattr(core_state, name))
                    except Exception:
                        pass

        except Exception as exc:
            self.log(f"[ALIGN][WARN] core state/config patch failed: {exc}")

        module_names = [
            "grbl_motion",
            "camera",
            "detect",
            "render",
            "measure",
            "align",
            "bump_pad",
            "ui_input",
        ]

        export_names = [
            "connect_grbl", "read_grbl", "send_cmd", "init_grbl",
            "turn_light_on", "turn_light_off",
            "turn_fan_on", "turn_fan_off",
            "move_stage_screen",

            "open_camera_auto", "get_fresh_frame", "set_camera_mode",
            "switch_camera_mode", "reconnect_camera", "force_camera_exposure",

            "build_debug_view", "mouse_callback",
            "toggle_undistort", "load_calibration",

            "load_targets", "save_targets",
            "set_target_from_drag", "set_template_from_drag",
            "get_template_path",

            "auto_align", "auto_align_multi_markers",
            "measure_current_slot", "measure_all_slots",
            "analyze_marker_geometry", "run_final_judgement",

            "start_bump_teach_mode", "set_bump_roi_from_drag",
            "check_bumps",

            "set_soft_origin", "go_soft_origin",
            "move_to_quadrant_target", "save_quadrant_recipe",
            "run_coord_popup", "run_quadrant_popup",
            "start_coord_input_mode", "start_quadrant_input_mode",
        ]

        for module_name in module_names:
            try:
                m = importlib.import_module(f"core.{module_name}")
            except Exception as exc:
                self.log(f"[ALIGN][WARN] import core.{module_name} failed: {exc}")
                continue

            for name in export_names:
                if hasattr(m, name) and not hasattr(mod, name):
                    try:
                        setattr(mod, name, getattr(m, name))
                    except Exception:
                        pass

        try:
            core_config = importlib.import_module("core.config")
            for name in dir(core_config):
                if name.isupper() and not hasattr(mod, name):
                    try:
                        setattr(mod, name, getattr(core_config, name))
                    except Exception:
                        pass
        except Exception:
            pass


    def _find_alignment_target(self):
        """
        external/align 안에서 실제 실행할 V24 정렬 파일을 찾는다.
        """
        if not ALIGN_DIR.exists():
            raise FileNotFoundError(f"alignment folder not found: {ALIGN_DIR}")

        for p in ALIGN_CANDIDATES:
            if p.exists():
                return p

        for pattern in ALIGN_GLOB_PATTERNS:
            found = sorted(ALIGN_DIR.glob(pattern))
            if found:
                return found[0]

        raise FileNotFoundError(
            "alignment file not found in external/align\n"
            f"checked folder: {ALIGN_DIR}"
        )

    def load_module(self):
        if self.mod is not None:
            return self.mod

        target = self._find_alignment_target()

        old_cwd = os.getcwd()
        old_path = list(sys.path)

        os.chdir(str(ALIGN_DIR))
        if str(ALIGN_DIR) not in sys.path:
            sys.path.insert(0, str(ALIGN_DIR))

        self.log(f"[ALIGN] using file: {target}")

        spec = importlib.util.spec_from_file_location("embedded_alignment_runtime", str(target))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        os.chdir(old_cwd)
        sys.path[:] = old_path

        # OpenCV 독립창은 막되, V24 내부 렌더링 함수는 그대로 사용한다.
        try:
            mod.cv2.imshow = lambda *a, **k: None
            mod.cv2.namedWindow = lambda *a, **k: None
            mod.cv2.resizeWindow = lambda *a, **k: None
            mod.cv2.destroyAllWindows = lambda *a, **k: None
            mod.cv2.waitKey = lambda delay=1: 255
        except Exception:
            pass

        # 통합 UI 오른쪽 패널이 이미 있으므로 카메라 화면에는 오른쪽 패널 중복 표시 금지.
        # 단, V24의 상단 상태문구/드래그 박스/검출 오버레이는 build_debug_view에서 그대로 표시된다.
        try:
            mod.SHOW_RIGHT_PANEL = False
        except Exception:
            pass

        self._patch_runtime_exports(mod)

        self.mod = mod
        return mod

    def _get_runtime_func(self, name):
        """
        embedded_alignment_runtime에 함수가 직접 없을 때,
        core 하위 모듈에서 동적으로 찾아 반환한다.
        """
        if self.mod is not None and hasattr(self.mod, name):
            return getattr(self.mod, name)

        # external/align 단일 V24 파일에서는 함수가 mod에 직접 있어야 정상이다.
        # core 폴더가 있는 modular 구조일 때만 core 하위 모듈을 검색한다.
        core_dir = ALIGN_DIR / "core"
        if not core_dir.exists():
            return None

        import importlib
        for module_name in [
            "measure", "align", "detect", "render", "bump_pad",
            "ui_input", "camera", "grbl_motion"
        ]:
            try:
                m = importlib.import_module(f"core.{module_name}")
                if hasattr(m, name):
                    fn = getattr(m, name)
                    try:
                        setattr(self.mod, name, fn)
                    except Exception:
                        pass
                    return fn
            except Exception as exc:
                self.log(f"[ALIGN][WARN] find {name} in core.{module_name} failed: {exc}")
        return None


    def _ensure_grbl(self):
        a = self.load_module()
        if getattr(a, "ser", None) is not None:
            return True

        try:
            s = a.connect_grbl()
            if s is not True:
                a.ser = s

            if getattr(a, "ser", None) is not None and hasattr(a, "init_grbl"):
                a.init_grbl()

            return getattr(a, "ser", None) is not None
        except Exception as exc:
            self.log(f"[ALIGN][ERROR] GRBL connect failed: {exc}")
            try:
                a.ser = None
            except Exception:
                pass
            return False

    def start(self):
        if self.started:
            self.log("[ALIGN] already running")
            return True

        try:
            a = self.load_module()
        except Exception as exc:
            self.log(f"[ALIGN][ERROR] module load failed: {exc}")
            return False

        self.log("[ALIGN] internal start")

        try:
            if hasattr(a, "load_calibration"):
                a.load_calibration()
            if hasattr(a, "load_targets"):
                a.load_targets()
            if hasattr(a, "load_stage_state"):
                a.load_stage_state()
        except Exception as exc:
            self.log(f"[ALIGN][WARN] load state: {exc}")

        if self._ensure_grbl():
            self.log("[ALIGN] GRBL connected")
        else:
            self.log("[ALIGN][WARN] GRBL connect failed, camera only")

        # 핵심 변경:
        # CameraCapture 래퍼 대신 V24 원본 open_camera_auto()를 직접 사용.
        # 즉 cv2.VideoCapture(CAM_ID, cv2.CAP_DSHOW), MJPG, START_EXPOSURE=-4 흐름을 그대로 탄다.
        try:
            if getattr(a, "cap", None) is not None:
                try:
                    a.cap.release()
                except Exception:
                    pass
                a.cap = None

            if hasattr(a, "open_camera_auto"):
                cam_result = a.open_camera_auto()

                # V24 단일 코드에서는 open_camera_auto()가 cv2.VideoCapture 객체를 반환한다.
                # 쪼개진 core 버전에서는 open_camera_auto()가 True/False를 반환하고,
                # 실제 cap은 a.cap 또는 core._state.cap에 저장될 수 있다.
                if hasattr(cam_result, "isOpened"):
                    a.cap = cam_result
                elif cam_result is True:
                    # 이미 a.cap에 들어간 경우는 그대로 사용
                    if getattr(a, "cap", None) is None:
                        try:
                            # modular core 구조 대응
                            st = getattr(a, "_state", None)
                            if st is not None and getattr(st, "cap", None) is not None:
                                a.cap = st.cap
                        except Exception:
                            pass
                elif cam_result is False or cam_result is None:
                    # None은 V24 단일 코드에서 실패 의미일 수 있음.
                    # 단, 함수 내부에서 a.cap을 세팅한 경우가 있을 수 있으니 아래에서 최종 확인.
                    pass
            else:
                # fallback: V24 방식 직접 오픈
                a.cap = cv2.VideoCapture(getattr(a, "CAM_ID", 1), cv2.CAP_DSHOW)
                a.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                a.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)
                a.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 768)
                a.cap.set(cv2.CAP_PROP_FPS, 15)
                a.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                a.cap.set(cv2.CAP_PROP_EXPOSURE, -4)

            # bool에는 isOpened가 없으므로 반드시 방어적으로 검사한다.
            # 현재 쪼개진 core에서는 open_camera_auto()가 True를 반환하면서
            # 내부 _state.cap으로 카메라를 관리할 수 있다.
            cap_obj = getattr(a, "cap", None)
            cam_ok = False

            if hasattr(cap_obj, "isOpened") and cap_obj.isOpened():
                cam_ok = True

            elif isinstance(cap_obj, bool):
                # a.cap=True가 들어간 경우, 실패로 보지 말고 _state.cap 복구를 먼저 시도
                try:
                    st = getattr(a, "_state", None)
                    if st is not None and getattr(st, "cap", None) is not None:
                        a.cap = st.cap
                        cap_obj = a.cap
                        if hasattr(cap_obj, "isOpened") and cap_obj.isOpened():
                            cam_ok = True
                except Exception:
                    pass

                # 그래도 VideoCapture 객체를 못 찾으면 a.cap은 None으로 비워둔다.
                # 단, cam_result=True이면 open_camera_auto() 자체는 성공한 것이므로
                # get_fresh_frame()에서 내부 상태를 통해 프레임을 읽게 한다.
                if not cam_ok:
                    a.cap = None

            elif cap_obj is None:
                try:
                    st = getattr(a, "_state", None)
                    if st is not None and getattr(st, "cap", None) is not None:
                        a.cap = st.cap
                        cap_obj = a.cap
                        if hasattr(cap_obj, "isOpened") and cap_obj.isOpened():
                            cam_ok = True
                except Exception:
                    pass

            # 핵심: cam_result=True면 카메라는 열린 것으로 인정한다.
            # 로그에 [CAM] Opened ID 1 (1024x768)가 찍히는 현재 구조가 이 경우다.
            if cam_result is True:
                cam_ok = True

            if not cam_ok:
                self.log("[ALIGN][ERROR] V24 OpenCV camera open failed")
                return False

            try:
                if hasattr(a, "set_camera_mode"):
                    a.set_camera_mode(getattr(a, "LOW_W", 1024), getattr(a, "LOW_H", 768))
                a.current_camera_mode = "LOW"
                a.current_camera_w = getattr(a, "LOW_W", 1024)
                a.current_camera_h = getattr(a, "LOW_H", 768)
                a.SHOW_RIGHT_PANEL = False
            except Exception:
                pass

            self.started = True

            try:
                self.force_light_on()
            except Exception as exc:
                self.log(f"[ALIGN][WARN] force light after camera failed: {exc}")

            self.log("[ALIGN] camera started by V24 OpenCV open_camera_auto()")
            return True

        except Exception as exc:
            self.log(f"[ALIGN][ERROR] camera start failed: {exc}")
            return False

    def stop(self):
        if self.mod is None:
            return

        a = self.mod

        try:
            if hasattr(a, "save_stage_state"):
                a.save_stage_state(reason="ui_stop")
        except Exception:
            pass

        try:
            if getattr(a, "cap", None) is not None:
                a.cap.release()
                a.cap = None
        except Exception:
            pass

        try:
            if getattr(a, "ser", None) is not None:
                try:
                    if hasattr(a, "turn_fan_off"):
                        a.turn_fan_off()
                    if hasattr(a, "turn_light_off"):
                        a.turn_light_off()
                except Exception:
                    pass
                a.ser.close()
                a.ser = None
        except Exception:
            pass

        self.started = False
        self.log("[ALIGN] stopped")

    def force_light_on(self):
        try:
            a = self.load_module()

            if getattr(a, "ser", None) is None:
                if not self._ensure_grbl():
                    self.log("[ALIGN][WARN] light failed: GRBL not connected")
                    return False

            try:
                if hasattr(a, "turn_light_on"):
                    ok = a.turn_light_on()
                elif hasattr(a, "send_cmd"):
                    ok = a.send_cmd("M3 S1000", wait=0.2)
                else:
                    ok = False
            except Exception as exc:
                self.log(f"[ALIGN][WARN] turn_light_on failed: {exc}")
                ok = False

            try:
                a.LIGHT_ON = True
            except Exception:
                pass

            self.log("[ALIGN] LIGHT ON")
            return bool(ok)

        except Exception as exc:
            self.log(f"[ALIGN][ERROR] force_light_on failed: {exc}")
            return False

    def connect_stage_only(self):
        if self._ensure_grbl():
            self.log("[ALIGN] XY connected")
        else:
            self.log("[ALIGN][ERROR] XY connect failed")

    def toggle_light(self):
        try:
            a = self.load_module()

            if getattr(a, "ser", None) is None:
                if not self._ensure_grbl():
                    self.log("[ALIGN][WARN] light toggle failed: GRBL not connected")
                    return

            if bool(getattr(a, "LIGHT_ON", False)):
                if hasattr(a, "turn_light_off"):
                    a.turn_light_off()
                elif hasattr(a, "send_cmd"):
                    a.send_cmd("M5", wait=0.2)
                try:
                    a.LIGHT_ON = False
                except Exception:
                    pass
                self.log("[ALIGN] LIGHT OFF")
            else:
                self.force_light_on()

        except Exception as exc:
            self.log(f"[ALIGN][WARN] light toggle failed: {exc}")

    def toggle_fan(self):
        try:
            a = self.load_module()
            if getattr(a, "ser", None) is None:
                if not self._ensure_grbl():
                    self.log("[ALIGN][WARN] fan toggle failed: GRBL not connected")
                    return

            if bool(getattr(a, "FAN_ON", False)):
                if hasattr(a, "turn_fan_off"):
                    a.turn_fan_off()
                elif hasattr(a, "send_cmd"):
                    a.send_cmd("M9", wait=0.2)
                try:
                    a.FAN_ON = False
                except Exception:
                    pass
                self.log("[ALIGN] FAN OFF")
            else:
                if hasattr(a, "turn_fan_on"):
                    a.turn_fan_on()
                elif hasattr(a, "send_cmd"):
                    a.send_cmd("M8", wait=0.2)
                try:
                    a.FAN_ON = True
                except Exception:
                    pass
                self.log("[ALIGN] FAN ON")
        except Exception as exc:
            self.log(f"[ALIGN][WARN] fan toggle failed: {exc}")

    def get_frame(self):
        if not self.started:
            return None

        try:
            a = self.mod

            frame = None

            if getattr(self, "busy", False):
                frame = getattr(a, "last_raw_frame", None)
                if frame is not None:
                    frame = frame.copy()

            if frame is None:
                if hasattr(a, "get_fresh_frame"):
                    frame = a.get_fresh_frame(discard=1)
                elif getattr(a, "cap", None) is not None:
                    ok, frame = a.cap.read()
                    if not ok or frame is None:
                        return None
                else:
                    return None

            if frame is None:
                return None

            try:
                a.last_raw_frame = frame.copy()
                a.last_frame_shape = frame.shape
                a.SHOW_RIGHT_PANEL = False
            except Exception:
                pass

            try:
                show = a.build_debug_view(frame)
            except Exception:
                show = frame

            # SHOW_RIGHT_PANEL=False인데도 오른쪽 패널이 붙은 경우만 제거
            try:
                cam_w = frame.shape[1]
                if getattr(a, "SHOW_RIGHT_PANEL", False) is False and show.shape[1] > cam_w + 20:
                    show = show[:, :cam_w].copy()
            except Exception:
                pass

            return show

        except Exception as exc:
            self.log(f"[ALIGN][WARN] get_frame failed: {exc}")
            return None

    def run_async(self, name, func, *args):
        if self.mod is None:
            self.log("[ALIGN][WARN] start first")
            return
        if self.busy:
            self.log("[ALIGN][WARN] busy")
            return

        def worker():
            self.busy = True
            self.log(f"[ALIGN] {name} start")
            try:
                func(*args)
                self.log(f"[ALIGN] {name} done")
            except Exception as exc:
                self.log(f"[ALIGN][ERROR] {name}: {exc}")
            finally:
                self.busy = False

        threading.Thread(target=worker, daemon=True).start()

    def command(self, cmd):
        if cmd in ["auto", "multi_auto", "measure", "measure4", "judge", "coord", "quad"] and not self.started:
            if not self.start():
                return

        a = self.mod
        if a is None:
            self.log("[ALIGN][WARN] backend not loaded")
            return

        try:
            if cmd == "auto":
                fn = self._get_runtime_func("auto_align")
                if fn is None:
                    self.log("[ALIGN][ERROR] auto_align not found")
                else:
                    self.run_async("auto_align", fn)

            elif cmd == "multi_auto":
                fn = self._get_runtime_func("auto_align_multi_markers")
                if fn is None:
                    self.log("[ALIGN][ERROR] auto_align_multi_markers not found")
                else:
                    self.run_async("multi_auto", fn)

            elif cmd == "measure":
                fn = self._get_runtime_func("measure_current_slot")
                if fn is None:
                    self.log("[ALIGN][ERROR] measure_current_slot not found")
                else:
                    self.run_async("measure", fn)

            elif cmd == "measure4":
                fn = self._get_runtime_func("measure_all_slots")
                if fn is None:
                    self.log("[ALIGN][ERROR] measure_all_slots not found")
                else:
                    self.run_async("measure4", fn, True)

            elif cmd == "judge":
                final_fn = self._get_runtime_func("run_final_judgement")
                measure4_fn = self._get_runtime_func("measure_all_slots")
                geom_fn = self._get_runtime_func("analyze_marker_geometry")
                bump_fn = self._get_runtime_func("check_bumps")

                if final_fn is not None:
                    self.run_async("judge", final_fn)
                elif measure4_fn is not None:
                    def judge_job():
                        results = measure4_fn(print_result=True)
                        if geom_fn is not None:
                            geom_fn(results, print_result=True)
                        if bump_fn is not None:
                            bump_fn(getattr(a, "last_raw_frame", None), print_result=True, update_status=True)
                    self.run_async("judge", judge_job)
                else:
                    self.log("[ALIGN][ERROR] judge failed: measure_all_slots not found")

            elif cmd == "coord":
                self.view.open_xy_abs()

            elif cmd == "quad":
                self.view.open_qmove()

            elif cmd in ["1q", "2q", "3q", "4q", "1s", "2s", "3s", "4s"]:
                if hasattr(a, "move_to_quadrant_target"):
                    self.run_async(f"move {cmd}", a.move_to_quadrant_target, cmd)

            elif cmd.startswith("slot"):
                a.current_slot = str(cmd[-1])
                a.status_text = f"SLOT {cmd[-1]} SELECTED"

            elif cmd == "origin":
                if hasattr(a, "set_soft_origin"):
                    a.set_soft_origin()

            elif cmd == "home":
                if hasattr(a, "go_soft_origin"):
                    self.run_async("home", a.go_soft_origin)

            elif cmd == "target_teach":
                a.display_mode = "raw"
                a.teach_mode = "target"
                a.status_text = "TEACH TARGET: drag OHP square"
                self.log("[ALIGN] T teach target mode")

            elif cmd == "template_teach":
                a.display_mode = "raw"
                a.teach_mode = "template"
                a.status_text = "TEACH TEMPLATE: drag PCB cross"
                self.log("[ALIGN] C teach template mode")

            elif cmd == "bump_teach":
                if hasattr(a, "start_bump_teach_mode"):
                    a.start_bump_teach_mode()
                else:
                    a.teach_mode = "bump"
                    a.status_text = "TEACH BUMP ROI"
                self.log("[ALIGN] 7 bump ROI teach mode")

            elif cmd == "save_recipe":
                if hasattr(a, "save_quadrant_recipe"):
                    self.run_async("save_recipe", a.save_quadrant_recipe)

            elif cmd == "low":
                if hasattr(a, "switch_camera_mode"):
                    a.switch_camera_mode("LOW")

            elif cmd == "fine":
                if hasattr(a, "switch_camera_mode"):
                    a.switch_camera_mode("FINE")

            elif cmd == "calib":
                if hasattr(a, "toggle_undistort"):
                    a.toggle_undistort()

            elif cmd == "display":
                modes = ["raw", "mask", "lines"]
                cur = getattr(a, "display_mode", "raw")
                idx = modes.index(cur) if cur in modes else 0
                a.display_mode = modes[(idx + 1) % len(modes)]

            elif cmd == "unlock":
                if hasattr(a, "send_cmd"):
                    a.send_cmd("$X", wait=0.3)

            elif cmd == "cam_reset":
                if hasattr(a, "reconnect_camera"):
                    self.run_async("camera_reset", a.reconnect_camera, "ui_button")

        except Exception as exc:
            self.log(f"[ALIGN][ERROR] command {cmd}: {exc}")

    def jog(self, key, fast=False):
        if self.mod is None:
            try:
                if not self.start():
                    return
            except Exception:
                return

        now = time.monotonic()
        if now - getattr(self, "_last_jog_time", 0.0) < 0.08:
            return
        self._last_jog_time = now

        if getattr(self, "_jog_busy", False):
            return

        def worker():
            self._jog_busy = True
            a = self.mod

            try:
                if getattr(a, "ser", None) is None:
                    if not self._ensure_grbl():
                        self.log("[ALIGN][ERROR] JOG failed: GRBL not connected")
                        return

                step = float(getattr(a, "STEP_SIZE", 0.2))
                if fast:
                    step *= float(getattr(a, "FAST_JOG_MULT", 5.0))

                feed = int(getattr(a, "JOG_FEEDRATE_FAST", 500) if fast else getattr(a, "JOG_FEEDRATE", 150))
                k = str(key).lower()

                if k == "w":
                    a.move_stage_screen(0.0, step, feed)
                elif k == "s":
                    a.move_stage_screen(0.0, -step, feed)
                elif k == "a":
                    a.move_stage_screen(-step, 0.0, feed)
                elif k == "d":
                    a.move_stage_screen(step, 0.0, feed)
                else:
                    return

                tlog = time.monotonic()
                if tlog - getattr(self, "_last_jog_log_time", 0.0) > 1.2:
                    self._last_jog_log_time = tlog
                    self.log(f"[ALIGN] JOG {k.upper()} step={step:.3f}mm")

            except Exception as exc:
                self.log(f"[ALIGN][ERROR] jog failed: {exc}")

            finally:
                self._jog_busy = False

        threading.Thread(target=worker, daemon=True).start()

    def mouse(self, event_type, x, y, flags=0):
        if self.mod is None:
            return
        try:
            self.mod.mouse_callback(event_type, int(x), int(y), flags, None)
        except Exception as exc:
            self.log(f"[ALIGN][WARN] mouse failed: {exc}")


class SortingView(tk.Frame):
    def __init__(self, master, go_home_callback=None, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.go_home_callback = go_home_callback
        self.backend = AlignmentBackend(self)

        self._frame_running = False
        self._photo = None
        self._display_scale = 1.0
        self._last_panel_update = 0.0
        self._drag_preview_active = False
        self._drag_preview_start = None
        self._drag_preview_end = None

        self.configure(bg="#f0f0f0")
        self._build_ui()
        self._bind_keys()

    def _build_ui(self):
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)

        top = ttk.Frame(self, padding=6)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(10, weight=1)

        ttk.Button(top, text="처음 화면", command=self._go_home).grid(row=0, column=0, padx=3)
        ttk.Button(top, text="정렬 시스템 실행", command=self.start_alignment).grid(row=0, column=1, padx=3)
        ttk.Button(top, text="카메라 시작", command=self.start_alignment).grid(row=0, column=2, padx=3)
        ttk.Button(top, text="XY 연결", command=self.backend.connect_stage_only).grid(row=0, column=3, padx=3)
        ttk.Button(top, text="Light ON/OFF", command=self.backend.toggle_light).grid(row=0, column=4, padx=3)
        ttk.Button(top, text="초기화", command=self.reset).grid(row=0, column=5, padx=3)

        main = tk.Frame(self, bg="#f0f0f0")
        main.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 0))
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        self.camera_frame = ttk.LabelFrame(main, text="실시간 카메라 / 정렬 대상", padding=3)
        self.camera_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.camera_frame.rowconfigure(0, weight=1)
        self.camera_frame.columnconfigure(0, weight=1)

        self.camera_label = tk.Label(
            self.camera_frame,
            text="정렬 시작을 누르면 이 영역에 카메라가 표시됩니다",
            bg="black",
            fg="white",
            anchor="nw",
            font=("맑은 고딕", 14),
        )
        self.camera_label.grid(row=0, column=0, sticky="nsew")
        self.camera_label.bind("<ButtonPress-1>", lambda e: self._mouse("down", e))
        self.camera_label.bind("<B1-Motion>", lambda e: self._mouse("move", e))
        self.camera_label.bind("<ButtonRelease-1>", lambda e: self._mouse("up", e))

        self.right_panel = tk.Frame(main, bg="#eeeeee", width=470)
        self.right_panel.grid(row=0, column=1, sticky="ns")
        self.right_panel.grid_propagate(False)
        self.right_panel.configure(width=470)

        self._build_right_panel()

        # 이전 UI 유지: 로그 Text는 내부적으로만 존재하고 화면에는 grid하지 않음
        log_box = ttk.LabelFrame(self, text="로그", padding=6)
        log_box.columnconfigure(0, weight=1)

        self.log_text = tk.Text(
            log_box,
            height=6,
            bg="#111111",
            fg="#dddddd",
            insertbackground="#dddddd",
            wrap="word",
            font=("Consolas", 10),
        )
        self.log_text.grid(row=0, column=0, sticky="ew")

        scr = ttk.Scrollbar(log_box, command=self.log_text.yview)
        scr.grid(row=0, column=1, sticky="ns")
        self.log_text.config(yscrollcommand=scr.set)

        self.log("정렬 UI 로드 완료")
        self.log("V24 OpenCV camera mode: open_camera_auto()")

    def _lab(self, parent, text="", fg="#222222", bg="#ffffff", font=("Consolas", 8), anchor="w"):
        return tk.Label(parent, text=text, fg=fg, bg=bg, font=font, anchor=anchor, padx=0, pady=0)

    def _led(self, parent, name, row, col, key):
        dot = tk.Canvas(parent, width=13, height=13, bg="#ffffff", highlightthickness=0)
        dot.grid(row=row, column=col, sticky="w", padx=(0, 4), pady=2)
        oid = dot.create_oval(2, 2, 11, 11, fill="#d91e1e", outline="#d0d0d0")

        txt = self._lab(parent, name, font=("Consolas", 8), anchor="w")
        txt.grid(row=row, column=col + 1, sticky="w", padx=(0, 12), pady=2)

        self.leds[key] = (dot, oid)

    def _btn(self, parent, text, bg, command, row, col, colspan=1):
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
            font=("Consolas", 8, "bold"),
            anchor="w",
            padx=6,
            pady=4,
        )
        btn.grid(row=row, column=col, columnspan=colspan, sticky="ew", padx=2, pady=3)
        return btn

    def _build_right_panel(self):
        self.leds = {}
        self.bump_dots = []

        p = self.right_panel
        for c in range(4):
            p.columnconfigure(c, weight=1)

        row = 0

        self._lab(p, "CHIPLET ALIGNMENT", fg="#0087a5", font=("Consolas", 15, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(5, 2)
        )
        row += 1

        tk.Frame(p, height=1, bg="#e6e6e6").grid(row=row, column=0, columnspan=4, sticky="ew")
        row += 1

        self.mode_label = self._lab(p, "MODE LOW | Q - | SLOT 1", font=("Consolas", 8))
        self.mode_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self.pos_label = self._lab(p, "POS X=+0.00mm  Y=+0.00mm   STEP 0.200mm", fg="#555555", font=("Consolas", 8))
        self.pos_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self.recipe_label = self._lab(p, "recipe NONE", fg="#777777", font=("Consolas", 8))
        self.recipe_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        row += 1

        led_box = tk.Frame(p, bg="#ffffff")
        led_box.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        for c in range(8):
            led_box.columnconfigure(c, weight=1)

        self._led(led_box, "GRBL", 0, 0, "grbl")
        self._led(led_box, "CAM1", 0, 2, "cam")
        self._led(led_box, "LIGHT", 0, 4, "light")
        self._led(led_box, "FAN", 0, 6, "fan")
        row += 1

        status = tk.Frame(p, bg="#fbf8f4", highlightbackground="#eaded5", highlightthickness=1)
        status.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        status.columnconfigure(1, weight=1)
        self._lab(status, "STATUS", fg="#555555", bg="#fbf8f4", font=("Consolas", 9)).grid(
            row=0, column=0, sticky="w", padx=(8, 18), pady=8
        )
        self.status_label = self._lab(status, "READY", bg="#fbf8f4", font=("Consolas", 8, "bold"))
        self.status_label.grid(row=0, column=1, sticky="w", pady=5)
        row += 1

        self.final_box = tk.Frame(p, bg="#ffffff", highlightthickness=2, highlightbackground="#31c447")
        self.final_box.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 5))
        self.final_box.configure(height=88)
        self.final_box.grid_propagate(False)

        self._lab(self.final_box, "FINAL RESULT", fg="#777777", font=("Consolas", 8)).place(x=10, y=7)
        self.final_label = self._lab(self.final_box, "READY", fg="#1fbf3a", font=("Consolas", 22, "bold"))
        self.final_label.place(x=10, y=35)
        self._lab(self.final_box, "live judge", fg="#777777", font=("Consolas", 7)).place(x=165, y=54)
        row += 1

        self._lab(p, "MARKER ALIGN LIVE", fg="#0087a5", font=("Consolas", 10, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6
        )
        row += 1

        self.align_label = self._lab(p, "ALIGN : -", fg="#d91e1e", font=("Consolas", 10, "bold"))
        self.align_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self._lab(p, "Press V/R or N to measure M1~M4", fg="#555555", font=("Consolas", 8)).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6
        )
        row += 1

        marker_leds = tk.Frame(p, bg="#ffffff")
        marker_leds.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(3, 0))
        for c in range(8):
            marker_leds.columnconfigure(c, weight=1)

        self._led(marker_leds, "M1", 0, 0, "m1")
        self._led(marker_leds, "M2", 0, 2, "m2")
        self._led(marker_leds, "M3", 0, 4, "m3")
        self._led(marker_leds, "M4", 0, 6, "m4")
        row += 1

        self.marker_detail = self._lab(p, "—                 —                 —                 —", fg="#555555", font=("Consolas", 8))
        self.marker_detail.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 3))
        row += 1

        tk.Frame(p, height=1, bg="#eaded5").grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 3))
        row += 1

        self._lab(p, "BUMP/PAD 3x3", fg="#0087a5", font=("Consolas", 10, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6
        )
        row += 1

        self.bump_label = self._lab(p, "BUMP : NOT TESTED", fg="#e0a000", font=("Consolas", 10, "bold"))
        self.bump_label.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6)
        row += 1

        self._lab(p, "Press 7 to set ROI", fg="#555555", font=("Consolas", 8)).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6
        )
        row += 1

        bump_grid = tk.Frame(p, bg="#ffffff")
        bump_grid.grid(row=row, column=0, columnspan=4, sticky="", padx=6, pady=(2, 3))

        for r in range(3):
            for c in range(3):
                cell = tk.Frame(bump_grid, bg="#ffffff")
                cell.grid(row=r, column=c, padx=6, pady=0)

                dot = tk.Canvas(cell, width=20, height=20, bg="#ffffff", highlightthickness=0)
                dot.pack()
                oid = dot.create_oval(4, 4, 16, 16, fill="#d91e1e", outline="#d0d0d0")

                self._lab(cell, f"B{r*3+c+1}", font=("Consolas", 7), anchor="center").pack()
                self.bump_dots.append((dot, oid))
        row += 1

        tk.Frame(p, height=1, bg="#eaded5").grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(2, 2))
        row += 1

        self._lab(p, "EQUIPMENT CONTROL", fg="#222222", font=("Consolas", 10, "bold")).grid(
            row=row, column=0, columnspan=4, sticky="ew", padx=6
        )
        row += 1

        btn_frame = tk.Frame(p, bg="#ffffff")
        btn_frame.grid(row=row, column=0, columnspan=4, sticky="ew", padx=6, pady=(0, 0))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        blue = "#2f80c9"
        green = "#2ca64a"
        orange = "#d8792a"

        self._btn(btn_frame, "SPACE  1-MARKER", blue, lambda: self.backend.command("auto"), 0, 0)
        self._btn(btn_frame, "N  4-MARKER AVG", blue, lambda: self.backend.command("multi_auto"), 0, 1)
        self._btn(btn_frame, "FINAL JUDGE  V/R/6", green, lambda: self.backend.command("judge"), 1, 0, colspan=2)
        self._btn(btn_frame, "I  XY ABS", blue, lambda: self.open_xy_abs(), 2, 0)
        self._btn(btn_frame, "Y  Q MOVE", blue, lambda: self.open_qmove(), 2, 1)
        self._btn(btn_frame, "O/P  LIGHT", orange, self.backend.toggle_light, 3, 0)
        self._btn(btn_frame, "8/9  FAN", green, self.backend.toggle_fan, 3, 1)

    def _state_color(self, state):
        s = str(state or "").upper()
        if s in ["ON", "PASS", "OK", "READY", "STATE LOADED"]:
            return "#25b83f"
        if s in ["WARN", "CHECK", "NOT TESTED", "NO ROI"]:
            return "#d59a00"
        if s in ["OFF", "FAIL", "NG", "ERROR"]:
            return "#d91e1e"
        return "#9a8f86"

    def _set_led(self, key, state):
        if key not in self.leds:
            return
        canvas, oid = self.leds[key]
        canvas.itemconfig(oid, fill=self._state_color(state))

    def _go_home(self):
        self.stop_loop()
        if self.go_home_callback:
            self.go_home_callback()

    def log(self, message):
        msg = str(message)
        try:
            print(msg)
        except Exception:
            pass
        try:
            if hasattr(self, "log_text"):
                self.log_text.insert("end", msg + "\n")
                self.log_text.see("end")
        except Exception:
            pass

    def start_alignment(self):
        ok = self.backend.start()
        if not ok:
            self.log("[ALIGN][ERROR] start failed")
            return

        self._frame_running = True
        self.update_frame_loop()
        self.update_panel_loop()

    def stop_loop(self):
        self._frame_running = False
        self.backend.stop()

    def reset(self):
        self.stop_loop()
        self.camera_label.configure(image="", text="정렬 시작을 누르면 이 영역에 카메라가 표시됩니다")
        self.final_label.configure(text="READY", fg="#25b83f")
        self.final_box.configure(highlightbackground="#31c447")
        self.align_label.configure(text="ALIGN : -", fg="#d91e1e")
        self.bump_label.configure(text="BUMP : NOT TESTED", fg="#d59a00")
        self.status_label.configure(text="READY")
        try:
            self.log_text.delete("1.0", "end")
        except Exception:
            pass
        self.log("정렬 UI 초기화")


    def _get_alignment_targets(self):
        """
        현재 정렬 runtime의 targets dict를 가져온다.
        external/align 단일 V24 파일에서는 보통 mod.targets에 있다.
        """
        a = self.backend.mod
        if a is None:
            return {}

        try:
            targets = getattr(a, "targets", None)
            if isinstance(targets, dict):
                return targets
        except Exception:
            pass

        try:
            st = getattr(a, "_state", None)
            targets = getattr(st, "targets", None)
            if isinstance(targets, dict):
                return targets
        except Exception:
            pass

        return {}

    def _draw_saved_c_template_overlay(self, frame):
        """
        C 티칭 저장 후 화면에 C 위치를 계속 표시한다.
        단독 정렬 파일의 build_debug_view에서 표시하지 못하는 경우를 대비한 통합 UI 보강.
        """
        if frame is None or cv2 is None:
            return frame

        a = self.backend.mod
        if a is None:
            return frame

        targets = self._get_alignment_targets()
        if not isinstance(targets, dict) or not targets:
            return frame

        try:
            slot = str(getattr(a, "current_slot", "1") or "1")
        except Exception:
            slot = "1"

        c_info = None
        for key in [slot, int(slot) if str(slot).isdigit() else slot, f"M{slot}", f"slot{slot}"]:
            try:
                if key in targets:
                    c_info = targets[key]
                    break
            except Exception:
                pass

        if not isinstance(c_info, dict):
            return frame

        if not bool(c_info.get("template_saved", False)):
            return frame

        try:
            out = frame.copy()
            h, w = out.shape[:2]

            ref_w = float(c_info.get("template_frame_w", c_info.get("frame_w", w)))
            ref_h = float(c_info.get("template_frame_h", c_info.get("frame_h", h)))
            sx = w / max(1.0, ref_w)
            sy = h / max(1.0, ref_h)

            if all(k in c_info for k in [
                "template_drag_bbox_left", "template_drag_bbox_top",
                "template_drag_bbox_right", "template_drag_bbox_bottom"
            ]):
                left = int(round(float(c_info["template_drag_bbox_left"]) * sx))
                top = int(round(float(c_info["template_drag_bbox_top"]) * sy))
                right = int(round(float(c_info["template_drag_bbox_right"]) * sx))
                bottom = int(round(float(c_info["template_drag_bbox_bottom"]) * sy))
            elif all(k in c_info for k in [
                "template_bbox_left", "template_bbox_top",
                "template_bbox_right", "template_bbox_bottom"
            ]):
                left = int(round(float(c_info["template_bbox_left"]) * sx))
                top = int(round(float(c_info["template_bbox_top"]) * sy))
                right = int(round(float(c_info["template_bbox_right"]) * sx))
                bottom = int(round(float(c_info["template_bbox_bottom"]) * sy))
            else:
                cx0 = float(c_info.get("template_x", w / 2))
                cy0 = float(c_info.get("template_y", h / 2))
                cx = int(round(cx0 * sx))
                cy = int(round(cy0 * sy))
                box = 42
                left, top, right, bottom = cx - box, cy - box, cx + box, cy + box

            left = max(0, min(w - 1, left))
            right = max(0, min(w - 1, right))
            top = max(0, min(h - 1, top))
            bottom = max(0, min(h - 1, bottom))

            if right <= left or bottom <= top:
                return frame

            if "template_x" in c_info and "template_y" in c_info:
                cx = int(round(float(c_info["template_x"]) * sx))
                cy = int(round(float(c_info["template_y"]) * sy))
            else:
                cx = int((left + right) / 2)
                cy = int((top + bottom) / 2)

            cx = max(0, min(w - 1, cx))
            cy = max(0, min(h - 1, cy))

            color = (255, 0, 255)
            cv2.rectangle(out, (left, top), (right, bottom), color, 2)
            cv2.drawMarker(out, (cx, cy), color, markerType=cv2.MARKER_CROSS, markerSize=34, thickness=2)

            label = f"M{slot} C"
            lx = min(w - 90, cx + 10)
            ly = max(22, cy - 12)
            cv2.rectangle(out, (lx - 4, ly - 18), (lx + 78, ly + 7), (255, 255, 255), -1)
            cv2.rectangle(out, (lx - 4, ly - 18), (lx + 78, ly + 7), color, 1)
            cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            return out

        except Exception as exc:
            self.log(f"[ALIGN][WARN] saved C overlay failed: {exc}")
            return frame


    def _cv_to_photo(self, frame):
        if cv2 is None or Image is None or ImageTk is None:
            return None, 1.0

        h, w = frame.shape[:2]
        max_w = max(300, self.camera_label.winfo_width() - 4)
        max_h = max(250, self.camera_label.winfo_height() - 4)

        scale = min(max_w / float(w), max_h / float(h))
        scale = max(0.2, min(scale, 3.0))

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        return photo, scale

    def update_frame_loop(self):
        if not self._frame_running:
            return

        frame = self.backend.get_frame()
        if frame is not None:
            # 저장된 C 티칭 위치를 통합 UI에서도 계속 표시
            frame = self._draw_saved_c_template_overlay(frame)

            # ------------------------------------------------------------
            # 핵심 수정:
            # V24 원본 build_debug_view에서 drag 박스가 안 그려지는 경우가 있어서
            # Tkinter 표시 직전에 별도로 preview rectangle을 직접 그린다.
            # 실제 저장 좌표는 기존 _mouse() / mouse_callback() 흐름을 그대로 사용한다.
            # ------------------------------------------------------------
            try:
                if (
                    getattr(self, "_drag_preview_active", False)
                    and self._drag_preview_start is not None
                    and self._drag_preview_end is not None
                    and cv2 is not None
                ):
                    frame = frame.copy()
                    x1, y1 = self._drag_preview_start
                    x2, y2 = self._drag_preview_end

                    h, w = frame.shape[:2]
                    x1 = max(0, min(w - 1, int(x1)))
                    x2 = max(0, min(w - 1, int(x2)))
                    y1 = max(0, min(h - 1, int(y1)))
                    y2 = max(0, min(h - 1, int(y2)))

                    left, right = sorted([x1, x2])
                    top, bottom = sorted([y1, y2])

                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.circle(frame, (int((left + right) / 2), int((top + bottom) / 2)), 5, (0, 255, 0), -1)

                    a = self.backend.mod
                    mode = getattr(a, "teach_mode", "") if a is not None else ""
                    label = "DRAG"
                    if mode == "target":
                        label = "T TARGET"
                    elif mode == "template":
                        label = "C TEMPLATE"
                    elif mode == "bump":
                        label = "BUMP ROI"

                    cv2.putText(
                        frame,
                        label,
                        (left, max(20, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
            except Exception as exc:
                self.log(f"[ALIGN][WARN] drag preview draw failed: {exc}")

            photo, scale = self._cv_to_photo(frame)
            if photo is not None:
                self._photo = photo
                self._display_scale = scale
                self.camera_label.configure(image=photo, text="", anchor="nw")

        self.after(35, self.update_frame_loop)

    def update_panel_loop(self):
        if not self._frame_running and self.backend.mod is None:
            self.update_panel_values()
            return

        now = time.monotonic()
        if now - self._last_panel_update > 0.25:
            self._last_panel_update = now
            self.update_panel_values()

        self.after(250, self.update_panel_loop)

    def update_panel_values(self):
        a = self.backend.mod

        if a is None:
            grbl = cam = light = fan = "OFF"
            mode = "LOW"
            q = "-"
            slot = "1"
            step = 0.2
            x = 0.0
            y = 0.0
            status = "READY"
            recipe = "NONE"
            final_state = "READY"
            align_state = "-"
            bump_state = "NOT TESTED"
        else:
            grbl = "ON" if getattr(a, "ser", None) is not None else "OFF"
            cam = "ON" if getattr(a, "cap", None) is not None else "OFF"
            light = "ON" if bool(getattr(a, "LIGHT_ON", False)) else "OFF"
            fan = "ON" if bool(getattr(a, "FAN_ON", False)) else "OFF"

            mode = getattr(a, "current_camera_mode", "LOW")
            q = getattr(a, "current_quadrant", "-") or "-"
            slot = getattr(a, "current_slot", "1")
            step = float(getattr(a, "STEP_SIZE", 0.2))
            x = float(getattr(a, "current_x", 0.0))
            y = float(getattr(a, "current_y", 0.0))
            status = getattr(a, "status_text", "STATE LOADED")
            recipe = getattr(a, "current_recipe_name", getattr(a, "current_recipe_file", "NONE"))

            try:
                final_state, align_state, bump_state = a._final_result_state()
            except Exception:
                final_state, align_state, bump_state = "READY", "-", "NOT TESTED"

            if str(bump_state).strip() in ["", "-", "None"]:
                bump_state = "NOT TESTED"

        self.mode_label.configure(text=f"MODE {mode} | Q {q} | SLOT {slot}")
        self.pos_label.configure(text=f"POS X={x:+.2f}mm  Y={y:+.2f}mm   STEP {step:.3f}mm")
        self.recipe_label.configure(text=f"recipe {recipe}")
        self.status_label.configure(text=str(status))

        fc = self._state_color(final_state)
        self.final_label.configure(text=str(final_state), fg=fc)
        self.final_box.configure(highlightbackground="#31c447" if str(final_state).upper() in ["READY", "PASS", "OK"] else fc)

        self.align_label.configure(text=f"ALIGN : {align_state}", fg=self._state_color(align_state))
        self.bump_label.configure(text=f"BUMP : {bump_state}", fg=self._state_color(bump_state))

        self._set_led("grbl", grbl)
        self._set_led("cam", cam)
        self._set_led("light", light)
        self._set_led("fan", fan)

        for i in range(1, 5):
            self._set_led(f"m{i}", "OFF")

        bump_dot_state = "OFF"
        if a is not None:
            bump = getattr(a, "last_bump_results", None)
            if bump:
                if bump.get("ok") and bump.get("pass"):
                    bump_dot_state = "PASS"
                elif bump.get("ok"):
                    bump_dot_state = "CHECK"
                else:
                    bump_dot_state = "FAIL"

        for canvas, oid in self.bump_dots:
            canvas.itemconfig(oid, fill=self._state_color(bump_dot_state))

    def _bind_keys(self):
        self.bind_all("<KeyPress>", self._handle_key)

    def _handle_key(self, event):
        """
        V24 원본 단축키 최대한 그대로 매핑.
        Tkinter UI에서도 OpenCV 원본 키 흐름처럼 동작하게 한다.
        """
        try:
            widget_class = event.widget.winfo_class()
            if widget_class in ("Entry", "TEntry", "Text"):
                return None
        except Exception:
            pass

        ch = event.char or ""
        ks = event.keysym or ""

        a = self.backend.mod

        # ------------------------------------------------------------
        # 1. JOG / manual move
        # ------------------------------------------------------------
        if ch in ("w", "W") or ks == "Up":
            self.backend.jog("w", fast=(ch == "W"))
            return "break"
        if ch in ("s", "S") or ks == "Down":
            self.backend.jog("s", fast=(ch == "S"))
            return "break"
        if ch in ("a", "A") or ks == "Left":
            self.backend.jog("a", fast=(ch == "A"))
            return "break"
        if ch in ("d", "D") or ks == "Right":
            self.backend.jog("d", fast=(ch == "D"))
            return "break"

        # ------------------------------------------------------------
        # 2. Alignment / measure / judge
        # ------------------------------------------------------------
        if ch == " ":
            self.backend.command("auto")
            return "break"
        if ch in ("n", "N"):
            self.backend.command("multi_auto")
            return "break"
        if ch in ("m", "M"):
            self.backend.command("measure")
            return "break"
        if ch in ("v", "V"):
            self.backend.command("measure4")
            return "break"
        if ch in ("r", "R", "6"):
            self.backend.command("judge")
            return "break"

        # ------------------------------------------------------------
        # 3. Teach / recipe / ROI
        # ------------------------------------------------------------
        if ch in ("t", "T"):
            self.backend.command("target_teach")
            return "break"
        if ch in ("c", "C"):
            self.backend.command("template_teach")
            return "break"
        if ch == "7":
            self.backend.command("bump_teach")
            return "break"
        if ch in ("e", "E"):
            self.backend.command("save_recipe")
            return "break"

        # ------------------------------------------------------------
        # 4. Position / quadrant / origin
        # ------------------------------------------------------------
        if ch in ("i", "I"):
            self.open_xy_abs()
            return "break"
        if ch in ("y", "Y"):
            self.open_qmove()
            return "break"
        if ch in ("z", "Z"):
            self.backend.command("origin")
            return "break"
        if ch in ("h", "H"):
            self.backend.command("home")
            return "break"

        # ------------------------------------------------------------
        # 5. Camera/display/calibration
        # ------------------------------------------------------------
        if ch in ("f", "F"):
            self.backend.command("fine")
            return "break"
        if ch in ("l", "L"):
            self.backend.command("low")
            return "break"
        if ch in ("b", "B"):
            self.backend.command("display")
            return "break"
        if ch in ("k", "K"):
            self.backend.command("calib")
            return "break"

        # ------------------------------------------------------------
        # 6. GRBL / light / fan / unlock
        # ------------------------------------------------------------
        if ch in ("u", "U"):
            self.backend.command("unlock")
            return "break"
        if ch in ("o", "O", "p", "P"):
            self.backend.toggle_light()
            return "break"
        if ch in ("8", "9"):
            self.backend.toggle_fan()
            return "break"

        # ------------------------------------------------------------
        # 7. Click move / cancel / quit
        # ------------------------------------------------------------
        if ch in ("g", "G") and a is not None:
            try:
                a.click_move_mode = True
                a.status_text = "CLICK MOVE: click PCB point"
                self.log("[ALIGN] G click-move mode")
            except Exception:
                pass
            return "break"

        if ks == "Escape" or ch in ("x", "X"):
            if a is not None:
                try:
                    a.auto_cancel_requested = True
                except Exception:
                    pass
                try:
                    a.teach_mode = None
                    a.dragging = False
                    a.drag_start = None
                    a.drag_end = None
                    a.status_text = "CANCEL"
                except Exception:
                    pass
            return "break"

        if ch in ("q", "Q"):
            # 통합 UI에서는 전체 앱을 바로 죽이지 않고 정렬 루프만 정지
            self.stop_loop()
            return "break"

        # ------------------------------------------------------------
        # 8. Step / threshold / jog preset
        # ------------------------------------------------------------
        if a is not None and ch in ("+", "="):
            try:
                a.STEP_SIZE = min(10.0, float(getattr(a, "STEP_SIZE", 0.2)) * 2.0)
                self.log(f"[ALIGN] STEP_SIZE={a.STEP_SIZE:.3f}")
            except Exception:
                pass
            return "break"

        if a is not None and ch == "-":
            try:
                a.STEP_SIZE = max(0.001, float(getattr(a, "STEP_SIZE", 0.2)) / 2.0)
                self.log(f"[ALIGN] STEP_SIZE={a.STEP_SIZE:.3f}")
            except Exception:
                pass
            return "break"

        if a is not None and ch == "[":
            try:
                a.THRESH_C = int(getattr(a, "THRESH_C", 7)) - 1
                self.log(f"[ALIGN] THRESH_C={a.THRESH_C}")
            except Exception:
                pass
            return "break"

        if a is not None and ch == "]":
            try:
                a.THRESH_C = int(getattr(a, "THRESH_C", 7)) + 1
                self.log(f"[ALIGN] THRESH_C={a.THRESH_C}")
            except Exception:
                pass
            return "break"

        if a is not None and ch in ("j", "J"):
            try:
                presets = list(getattr(a, "JOG_STEP_PRESETS", [0.05, 0.2, 1.0, 3.0]))
                cur = float(getattr(a, "STEP_SIZE", 0.2))
                idx = 0
                for i, v in enumerate(presets):
                    if abs(float(v) - cur) < 1e-9:
                        idx = (i + 1) % len(presets)
                        break
                a.STEP_SIZE = float(presets[idx])
                self.log(f"[ALIGN] STEP_SIZE={a.STEP_SIZE:.3f}")
            except Exception:
                pass
            return "break"

        return None

    def _mouse(self, kind, event):
        """
        Tkinter 마우스 이벤트를 V24 OpenCV mouse_callback 상태로 변환.
        추가로 Tkinter 화면 위에 보이는 드래그 박스를 직접 표시한다.

        핵심:
        - _drag_preview_start / _drag_preview_end를 갱신해서 화면에 초록 박스 표시
        - mod와 core._state 양쪽의 dragging / drag_start / drag_end를 동시에 갱신
        - EVENT_MOUSEMOVE에는 cv2.EVENT_FLAG_LBUTTON 전달
        """
        if cv2 is None:
            return

        a = self.backend.mod
        if a is None:
            return

        # move 이벤트를 너무 많이 버리면 드래그 박스가 안 따라오는 것처럼 보여서 제한을 약하게 둔다.
        if kind == "move":
            now = time.monotonic()
            if now - getattr(self, "_last_drag_move_time", 0.0) < 0.005:
                return
            self._last_drag_move_time = now

        scale = float(self._display_scale or 1.0)
        if scale <= 0:
            scale = 1.0

        x = int(event.x / scale)
        y = int(event.y / scale)

        st = getattr(a, "_state", None)

        # frame 범위 밖 좌표 방지
        try:
            frame = getattr(a, "last_raw_frame", None)
            if frame is None and st is not None:
                frame = getattr(st, "last_raw_frame", None)

            if frame is not None:
                h, w = frame.shape[:2]
                x = max(0, min(w - 1, x))
                y = max(0, min(h - 1, y))
        except Exception:
            pass

        mode_before = getattr(a, "teach_mode", None)
        if mode_before is None and st is not None:
            mode_before = getattr(st, "teach_mode", None)

        def set_state_attr(name, value):
            try:
                setattr(a, name, value)
            except Exception:
                pass
            try:
                if st is not None:
                    setattr(st, name, value)
            except Exception:
                pass

        if kind == "down":
            etype = cv2.EVENT_LBUTTONDOWN
            flags = cv2.EVENT_FLAG_LBUTTON

            self._drag_start_xy = (x, y)
            self._drag_end_xy = (x, y)

            # 화면 표시용 preview
            self._drag_preview_active = True
            self._drag_preview_start = (x, y)
            self._drag_preview_end = (x, y)

            # V24 상태 동기화
            set_state_attr("dragging", True)
            set_state_attr("drag_start", (x, y))
            set_state_attr("drag_end", (x, y))

        elif kind == "move":
            etype = cv2.EVENT_MOUSEMOVE
            flags = cv2.EVENT_FLAG_LBUTTON

            self._drag_end_xy = (x, y)

            # 마우스를 누른 상태에서 움직이는 동안 preview 계속 갱신
            if getattr(self, "_drag_preview_active", False):
                self._drag_preview_end = (x, y)

            set_state_attr("dragging", True)
            set_state_attr("drag_end", (x, y))

        else:
            etype = cv2.EVENT_LBUTTONUP
            flags = 0

            self._drag_end_xy = (x, y)

            # release 순간까지는 마지막 박스 좌표 유지
            self._drag_preview_end = (x, y)

            set_state_attr("drag_end", (x, y))

        set_state_attr("display_scale", 1.0)

        # 원본 V24 mouse_callback 호출
        self.backend.mouse(etype, x, y, flags)

        # release 시점에서 원본 callback이 저장하지 못한 경우 fallback 저장
        if kind == "up" and mode_before is not None:
            start_xy = getattr(self, "_drag_start_xy", None)
            if start_xy is None:
                self._drag_preview_active = False
                return

            x1, y1 = start_xy
            x2, y2 = x, y

            frame = getattr(a, "last_raw_frame", None)
            if frame is None and st is not None:
                frame = getattr(st, "last_raw_frame", None)

            try:
                current_teach_mode = getattr(a, "teach_mode", None)
                if current_teach_mode is None and st is not None:
                    current_teach_mode = getattr(st, "teach_mode", None)

                # 이미 원본 callback이 저장했으면 fallback 저장 안 함
                if current_teach_mode is not None:
                    if mode_before == "target" and hasattr(a, "set_target_from_drag"):
                        a.set_target_from_drag(x1, y1, x2, y2)
                        self.log("[ALIGN] OHP target saved")

                    elif mode_before == "template" and hasattr(a, "set_template_from_drag"):
                        a.set_template_from_drag(frame, x1, y1, x2, y2)
                        self.log("[ALIGN] PCB template saved")

                    elif mode_before == "bump" and hasattr(a, "set_bump_roi_from_drag"):
                        a.set_bump_roi_from_drag(frame, x1, y1, x2, y2)
                        self.log("[ALIGN] BUMP ROI saved")

                # 드래그 종료 처리
                set_state_attr("teach_mode", None)
                set_state_attr("dragging", False)
                set_state_attr("drag_start", None)
                set_state_attr("drag_end", None)

            except Exception as exc:
                self.log(f"[ALIGN][WARN] direct drag save failed: {exc}")
            finally:
                # 손을 떼면 preview 제거. 저장된 target/template 결과는 다음 프레임에서 원본 overlay로 표시됨.
                self._drag_preview_active = False
                self._drag_preview_start = None
                self._drag_preview_end = None

    def open_xy_abs(self):
        if self.backend.mod is None and not self.backend.start():
            return

        a = self.backend.mod
        win = tk.Toplevel(self)
        win.title("XY ABS MOVE")
        win.geometry("320x170")
        win.resizable(False, False)

        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="절대좌표 이동", font=("맑은 고딕", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        ttk.Label(frm, text="X mm").grid(row=1, column=0, sticky="w", pady=4)
        x_var = tk.StringVar(value=str(getattr(a, "current_x", 0.0)))
        ttk.Entry(frm, textvariable=x_var).grid(row=1, column=1, sticky="ew", pady=4)

        ttk.Label(frm, text="Y mm").grid(row=2, column=0, sticky="w", pady=4)
        y_var = tk.StringVar(value=str(getattr(a, "current_y", 0.0)))
        ttk.Entry(frm, textvariable=y_var).grid(row=2, column=1, sticky="ew", pady=4)

        frm.columnconfigure(1, weight=1)

        def go():
            try:
                tx = float(x_var.get())
                ty = float(y_var.get())
                cx = float(getattr(a, "current_x", 0.0))
                cy = float(getattr(a, "current_y", 0.0))
                dx = tx - cx
                dy = ty - cy
                feed = int(getattr(a, "JOG_FEEDRATE_FAST", 500))
                if hasattr(a, "move_stage_screen"):
                    a.move_stage_screen(dx, dy, feed)
                    self.log(f"[ALIGN] XY ABS MOVE X={tx:.3f}, Y={ty:.3f}")
                win.destroy()
            except Exception as exc:
                self.log(f"[ALIGN][ERROR] XY ABS failed: {exc}")

        ttk.Button(frm, text="이동", command=go).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))

    def open_qmove(self):
        if self.backend.mod is None and not self.backend.start():
            return

        win = tk.Toplevel(self)
        win.title("Q MOVE")
        win.geometry("320x260")
        win.resizable(False, False)

        frm = ttk.Frame(win, padding=12)
        frm.pack(fill="both", expand=True)

        for c in range(2):
            frm.columnconfigure(c, weight=1)

        ttk.Label(frm, text="사분면 이동", font=("맑은 고딕", 13, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )

        items = [
            ("Q1 HOME", "1q"), ("Q2 HOME", "2q"),
            ("Q3 HOME", "3q"), ("Q4 HOME", "4q"),
            ("Q1 START", "1s"), ("Q2 START", "2s"),
            ("Q3 START", "3s"), ("Q4 START", "4s"),
        ]

        for i, (name, cmd) in enumerate(items):
            ttk.Button(frm, text=name, command=lambda c=cmd: self.backend.command(c)).grid(
                row=1 + i // 2, column=i % 2, sticky="ew", padx=4, pady=4
            )

    def open_admin(self):
        win = tk.Toplevel(self)
        win.title("관리자 모드")
        win.geometry("440x620")
        win.minsize(400, 560)

        outer = ttk.Frame(win, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(outer, text="관리자 모드", font=("맑은 고딕", 15, "bold")).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(0, 5)
        )
        row += 1

        slot = ttk.LabelFrame(outer, text="슬롯 선택", padding=8)
        slot.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        slot.columnconfigure(0, weight=1)
        slot.columnconfigure(1, weight=1)
        for i in range(1, 5):
            ttk.Button(slot, text=f"Slot {i}", command=lambda n=i: self.backend.command(f"slot{n}")).grid(
                row=(i - 1) // 2, column=(i - 1) % 2, sticky="ew", padx=4, pady=4
            )
        row += 1

        teach = ttk.LabelFrame(outer, text="Teach / Recipe", padding=8)
        teach.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        teach.columnconfigure(0, weight=1)
        ttk.Button(teach, text="T: OHP Target Teach", command=lambda: self.backend.command("target_teach")).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(teach, text="C: PCB Template Teach", command=lambda: self.backend.command("template_teach")).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(teach, text="E: Save Recipe", command=lambda: self.backend.command("save_recipe")).grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        row += 1

        stage = ttk.LabelFrame(outer, text="스테이지 / 카메라", padding=8)
        stage.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        stage.columnconfigure(0, weight=1)
        stage.columnconfigure(1, weight=1)

        ttk.Button(stage, text="Z: Set Origin", command=lambda: self.backend.command("origin")).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="H: Home", command=lambda: self.backend.command("home")).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="Unlock $X", command=lambda: self.backend.command("unlock")).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="Camera Reset", command=lambda: self.backend.command("cam_reset")).grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="LOW", command=lambda: self.backend.command("low")).grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="FINE", command=lambda: self.backend.command("fine")).grid(row=2, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="CALIB ON/OFF", command=lambda: self.backend.command("calib")).grid(row=3, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(stage, text="Raw/Mask/Lines", command=lambda: self.backend.command("display")).grid(row=3, column=1, sticky="ew", padx=4, pady=4)
        row += 1

        ttk.Button(outer, text="닫기", command=win.destroy).grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0)
        )

    def destroy(self):
        self.stop_loop()
        super().destroy()
