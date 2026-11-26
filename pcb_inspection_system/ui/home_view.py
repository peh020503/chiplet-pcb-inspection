import tkinter as tk
from tkinter import messagebox
from pathlib import Path
import subprocess
import sys
import os

try:
    from PIL import Image, ImageTk
except Exception:
    Image = None
    ImageTk = None


class HomeView(tk.Frame):
    """
    통합 UI 홈 화면

    기능:
    1. 품질판정 카드 클릭
       -> app.show_quality() 호출

    2. 정렬 카드 클릭
       -> external/align/align_v24_dshow_undistort_bump_lockmodel_0527.py 직접 실행
    """

    # ============================================================
    # Color Theme: Deep Blue + White
    # ============================================================
    BG_MAIN = "#F4F7FB"
    WHITE = "#FFFFFF"

    NAVY = "#0B1F3A"
    BLUE = "#0F4C81"
    BLUE_DARK = "#083B66"

    GRAY_TEXT = "#5F6B7A"
    BORDER = "#D8E1EC"

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app

        # Tkinter 이미지는 참조를 유지해야 화면에 정상 표시됨
        self.logo_photo = None
        self.boogi_photo = None

        self.configure(bg=self.BG_MAIN)

        try:
            self.master.title("Chiplet Alignment Inspection System")
            self.master.geometry("1500x900")
            self.master.minsize(1300, 780)
        except Exception:
            pass

        self._build_ui()

    # ============================================================
    # UI Build
    # ============================================================

    def _build_ui(self):
        self.pack(fill="both", expand=True)

        root = tk.Frame(self, bg=self.BG_MAIN)
        root.pack(fill="both", expand=True)

        self._build_header(root)

        body = tk.Frame(root, bg=self.BG_MAIN)
        body.pack(fill="both", expand=True, padx=80, pady=(24, 28))

        self._build_title_section(body)
        self._build_menu_cards(body)
        self._build_footer(body)

    def _build_header(self, parent):
        header = tk.Frame(
            parent,
            bg=self.WHITE,
            height=96,
            highlightthickness=1,
            highlightbackground=self.BORDER,
        )
        header.pack(fill="x")
        header.pack_propagate(False)

        inner = tk.Frame(header, bg=self.WHITE)
        inner.pack(fill="both", expand=True, padx=38, pady=12)

        # -------------------------------
        # 왼쪽 상단: 한성대학교 로고
        # -------------------------------
        left_box = tk.Frame(inner, bg=self.WHITE)
        left_box.pack(side="left", fill="y")

        logo = self._load_logo()
        if logo is not None:
            logo_label = tk.Label(left_box, image=logo, bg=self.WHITE)
            logo_label.pack(side="left", padx=(0, 18))
        else:
            logo_box = tk.Frame(left_box, bg=self.BLUE, width=58, height=58)
            logo_box.pack(side="left", padx=(0, 18))
            logo_box.pack_propagate(False)

            tk.Label(
                logo_box,
                text="HS",
                font=("맑은 고딕", 17, "bold"),
                fg="white",
                bg=self.BLUE,
            ).pack(expand=True)

        # -------------------------------
        # 가운데/왼쪽: 프로젝트 제목
        # -------------------------------
        title_box = tk.Frame(left_box, bg=self.WHITE)
        title_box.pack(side="left", fill="y")

        tk.Label(
            title_box,
            text="Hansung University Capstone Design",
            font=("맑은 고딕", 11, "bold"),
            fg=self.BLUE,
            bg=self.WHITE,
        ).pack(anchor="w", pady=(3, 0))

        tk.Label(
            title_box,
            text="Chiplet Alignment Inspection System",
            font=("맑은 고딕", 18, "bold"),
            fg=self.NAVY,
            bg=self.WHITE,
        ).pack(anchor="w", pady=(2, 0))

        # -------------------------------
        # 오른쪽 상단: 상상부기
        # -------------------------------
        right_box = tk.Frame(inner, bg=self.WHITE)
        right_box.pack(side="right", fill="y")

        boogi = self._load_boogi()
        if boogi is not None:
            boogi_label = tk.Label(right_box, image=boogi, bg=self.WHITE)
            boogi_label.pack(side="right", padx=(0, 4), pady=(0, 0))
        else:
            print(
                "[HOME] boogi image not found. "
                "Put it in assets/sangsangboogi.webp or assets/sangsangboogi.png"
            )

    def _build_title_section(self, parent):
        title_area = tk.Frame(parent, bg=self.BG_MAIN)
        title_area.pack(fill="x", pady=(42, 48))

        tk.Label(
            title_area,
            text="Photo Lithography 품질판정  &  Chiplet 정렬시스템",
            font=("맑은 고딕", 28, "bold"),
            fg=self.NAVY,
            bg=self.BG_MAIN,
        ).pack()

    def _build_menu_cards(self, parent):
        card_area = tk.Frame(parent, bg=self.BG_MAIN)
        card_area.pack(pady=(4, 46))

        quality_card = self._create_card_button(
            parent=card_area,
            title="PCB Quality Inspection",
            subtitle="Photo Lithography 품질판정",
            command=self.open_quality_view,
        )
        quality_card.pack(side="left", padx=24)

        align_card = self._create_card_button(
            parent=card_area,
            title="Chiplet Alignment",
            subtitle="Chiplet 정렬",
            command=self.launch_alignment_system,
        )
        align_card.pack(side="left", padx=24)

    def _create_card_button(self, parent, title, subtitle, command):
        """
        카드 전체가 버튼처럼 동작하는 메뉴 카드.

        구성:
        - 상단 파란 포인트 바
        - 중앙 정렬된 제목
        - 중앙 정렬된 부제목
        """
        card = tk.Frame(
            parent,
            bg=self.WHITE,
            width=520,
            height=310,
            cursor="hand2",
            highlightthickness=1,
            highlightbackground=self.BORDER,
        )
        card.pack_propagate(False)

        top_bar = tk.Frame(card, bg=self.BLUE, height=10, cursor="hand2")
        top_bar.pack(fill="x")

        content = tk.Frame(card, bg=self.WHITE, cursor="hand2")
        content.pack(fill="both", expand=True)

        center_box = tk.Frame(content, bg=self.WHITE, cursor="hand2")
        center_box.place(relx=0.5, rely=0.5, anchor="center")

        title_label = tk.Label(
            center_box,
            text=title,
            font=("맑은 고딕", 25, "bold"),
            fg=self.NAVY,
            bg=self.WHITE,
            cursor="hand2",
        )
        title_label.pack(anchor="center")

        subtitle_label = tk.Label(
            center_box,
            text=subtitle,
            font=("맑은 고딕", 15, "bold"),
            fg=self.BLUE,
            bg=self.WHITE,
            cursor="hand2",
        )
        subtitle_label.pack(anchor="center", pady=(16, 0))

        # 카드 전체 클릭 가능
        self._bind_click_recursive(card, command)

        # hover 효과
        def on_enter(_event=None):
            card.configure(highlightbackground=self.BLUE, highlightthickness=2)
            top_bar.configure(bg=self.BLUE_DARK)
            title_label.configure(fg=self.BLUE_DARK)
            subtitle_label.configure(fg=self.BLUE_DARK)

        def on_leave(_event=None):
            card.configure(highlightbackground=self.BORDER, highlightthickness=1)
            top_bar.configure(bg=self.BLUE)
            title_label.configure(fg=self.NAVY)
            subtitle_label.configure(fg=self.BLUE)

        self._bind_hover_recursive(card, on_enter, on_leave)

        return card

    def _bind_click_recursive(self, widget, command):
        """
        카드 안의 Frame/Label을 눌러도 무조건 command가 실행되도록 강제.
        """
        try:
            widget.configure(cursor="hand2")
        except Exception:
            pass

        widget.bind("<Button-1>", lambda _event: command(), add="+")

        for child in widget.winfo_children():
            self._bind_click_recursive(child, command)

    def _bind_hover_recursive(self, widget, on_enter, on_leave):
        widget.bind("<Enter>", on_enter, add="+")
        widget.bind("<Leave>", on_leave, add="+")

        for child in widget.winfo_children():
            self._bind_hover_recursive(child, on_enter, on_leave)

    def _build_footer(self, parent):
        footer = tk.Frame(parent, bg=self.BG_MAIN)
        footer.pack(side="bottom", fill="x", pady=(18, 0))

        line = tk.Frame(footer, bg=self.BORDER, height=1)
        line.pack(fill="x", pady=(0, 14))

        tk.Label(
            footer,
            text="Hansung University · Electronic/Semiconductor Capstone Design",
            font=("맑은 고딕", 10, "bold"),
            fg=self.BLUE,
            bg=self.BG_MAIN,
        ).pack()

        tk.Label(
            footer,
            text="Lithography Pattern Quality Inspection · Chiplet Alignment · Camera-based Measurement System",
            font=("맑은 고딕", 9),
            fg=self.GRAY_TEXT,
            bg=self.BG_MAIN,
        ).pack(pady=(4, 0))

    # ============================================================
    # Image Loader
    # ============================================================

    def _assets_dir(self):
        return Path(__file__).resolve().parents[1] / "assets"

    def _find_asset(self, names):
        """
        assets 폴더에서 후보 파일명을 순서대로 찾는다.
        대소문자 차이 때문에 못 찾는 경우를 줄이기 위해 한 번 더 검색한다.
        """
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

    def _load_logo(self):
        """
        왼쪽 상단 한성대학교 로고 불러오기.
        """
        if Image is None or ImageTk is None:
            print("[HOME] PIL Image/ImageTk import failed")
            return None

        try:
            logo_path = self._find_asset([
                "hansung_logo.png",
                "hansung_logo.PNG",
                "hansung_logo.jpg",
                "hansung_logo.JPG",
                "hansung_logo.jpeg",
                "hansung_logo.JPEG",
                "hansung_logo.webp",
                "hansung_logo.WEBP",
            ])

            if logo_path is None:
                print("[HOME] logo image not found")
                return None

            img = Image.open(logo_path).convert("RGBA")

            # 왼쪽 상단 로고 크기
            img.thumbnail((150, 58), Image.LANCZOS)

            self.logo_photo = ImageTk.PhotoImage(img)
            print(f"[HOME] logo loaded: {logo_path}")
            return self.logo_photo

        except Exception as exc:
            print("[HOME] logo load failed:", exc)
            return None

    def _load_boogi(self):
        """
        오른쪽 상단 상상부기 이미지 불러오기.
        sangsangboogi.webp 지원.
        """
        if Image is None or ImageTk is None:
            print("[HOME] PIL Image/ImageTk import failed")
            return None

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
                print("[HOME] boogi image not found")
                return None

            img = Image.open(boogi_path).convert("RGBA")

            # 오른쪽 상단 상상부기 크기
            img.thumbnail((72, 72), Image.LANCZOS)

            self.boogi_photo = ImageTk.PhotoImage(img)
            print(f"[HOME] boogi loaded: {boogi_path}")
            return self.boogi_photo

        except Exception as exc:
            print("[HOME] boogi load failed:", exc)
            return None

    # ============================================================
    # Button Actions
    # ============================================================

    def open_quality_view(self):
        """
        품질판정 화면으로 이동.
        """
        if hasattr(self.app, "show_quality"):
            print("[HOME] quality view open")
            self.app.show_quality()
        else:
            messagebox.showerror(
                "화면 이동 실패",
                "app.py에 show_quality() 함수가 없습니다."
            )

    def launch_alignment_system(self):
        """
        external/align/align_v24_dshow_undistort_bump_lockmodel_0527.py
        정렬 시스템을 별도 프로세스로 실행.
        """
        app_dir = Path(__file__).resolve().parents[1]
        align_dir = app_dir / "external" / "align"

        align_py = align_dir / "align_v24_dshow_undistort_bump_lockmodel_0527.py"

        if not align_dir.exists():
            messagebox.showerror(
                "정렬 폴더 없음",
                "정렬 시스템 폴더를 찾을 수 없습니다.\n\n"
                f"{align_dir}"
            )
            return

        if not align_py.exists():
            messagebox.showerror(
                "정렬 실행 파일 없음",
                "정렬 실행 Python 파일을 찾을 수 없습니다.\n\n"
                f"{align_py}"
            )
            return

        try:
            python_exe = sys.executable

            creationflags = 0
            if os.name == "nt":
                creationflags = subprocess.CREATE_NEW_CONSOLE

            subprocess.Popen(
                [python_exe, str(align_py)],
                cwd=str(align_dir),
                creationflags=creationflags,
            )

            print(f"[HOME] alignment PY launched: {align_py}")

        except Exception as exc:
            messagebox.showerror(
                "정렬 시스템 실행 실패",
                f"정렬 시스템을 실행하지 못했습니다.\n\n{exc}"
            )