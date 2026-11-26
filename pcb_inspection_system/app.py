import os
import sys
import subprocess
import tkinter as tk
from tkinter import messagebox
from pathlib import Path

# ============================================================
# Project Root
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

# ============================================================
# UI Views
# 품질판정 쪽은 기존 구조 그대로 유지
# 정렬 쪽은 SortingView를 쓰지 않고, align 폴더의 원본 V24 py를 별도 실행
# ============================================================

from ui.home_view import HomeView
from ui.quality_view import QualityView


class App:
    def __init__(self):
        self.master = tk.Tk()
        self.master.title("Chiplet Alignment Inspection System")
        self.master.geometry("1024x768")

        self.container = tk.Frame(self.master)
        self.container.pack(fill="both", expand=True)

        self.show_home()

    # ========================================================
    # 화면 전환
    # ========================================================

    def show_home(self):
        self.switch_view(HomeView)

    def show_quality(self):
        # 품질판정은 기존 QualityView 그대로 실행
        self.switch_view(QualityView)

    def show_sorting(self):
        # 혹시 기존 코드 어딘가에서 show_sorting을 호출해도
        # SortingView가 아니라 원본 정렬 프로그램 실행으로 연결
        self.run_alignment_program()

    def switch_view(self, view_class):
        for widget in self.container.winfo_children():
            widget.destroy()

        view = view_class(self.container, self)
        view.pack(fill="both", expand=True)

    # ========================================================
    # 정렬 프로그램 실행
    # ========================================================

    def run_alignment_program(self):
        """
        홈 화면의 '정렬' 버튼을 누르면
        C:\\jun\\pcb_inspection_system\\align 폴더 안에 있는
        원래 잘 되던 V24 정렬 py를 별도 Python 프로세스로 실행한다.

        중요:
        - import해서 함수 호출하지 않음
        - SortingView 사용하지 않음
        - subprocess.Popen으로 별도 창 실행
        - cwd를 align 폴더로 잡아서 alignment_templates, recipes, calib 등을 정상 사용
        """

        align_py_candidates = [
            # 1순위: align 폴더 안에 있는 경우
            BASE_DIR / "align" / "align_auto_equipment_button_full_v24_clean_fresh_fastjog_exp4_0525.py",

            # 2순위: 혹시 루트에 바로 둔 경우
            BASE_DIR / "align_auto_equipment_button_full_v24_clean_fresh_fastjog_exp4_0525.py",
        ]

        align_py = None
        for candidate in align_py_candidates:
            if candidate.exists():
                align_py = candidate
                break

        if align_py is None:
            msg = "정렬 실행 파일을 찾을 수 없습니다.\n\n"
            msg += "아래 위치 중 하나에 파일을 넣어주세요:\n\n"
            msg += "\n".join(str(p) for p in align_py_candidates)
            messagebox.showerror("정렬 실행 파일 없음", msg)
            return

        try:
            creationflags = 0

            # Windows에서는 새 콘솔창으로 실행
            # 이렇게 해야 정렬 프로그램 로그도 따로 볼 수 있음
            if os.name == "nt":
                creationflags = subprocess.CREATE_NEW_CONSOLE

            subprocess.Popen(
                [sys.executable, str(align_py)],
                cwd=str(align_py.parent),
                creationflags=creationflags
            )

        except Exception as e:
            messagebox.showerror(
                "정렬 프로그램 실행 오류",
                f"정렬 프로그램 실행에 실패했습니다.\n\n"
                f"파일:\n{align_py}\n\n"
                f"오류:\n{e}"
            )

    # ========================================================
    # 실행
    # ========================================================

    def run(self):
        # 품질판정에서 쓰는 기본 폴더가 없을 경우 대비
        # 기존 quality_view 자체는 건드리지 않음
        for folder in ["captured", "results", "work", "samples"]:
            try:
                (BASE_DIR / folder).mkdir(exist_ok=True)
            except Exception:
                pass

        self.master.mainloop()


if __name__ == "__main__":
    app = App()
    app.run()