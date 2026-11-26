import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from engines.common import is_image, stamp


Q_PATTERN = re.compile(r"(Q[1-4])", re.IGNORECASE)


def read_image_unicode(path):
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_png_unicode(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG encode failed: {path}")
    buf.tofile(str(path))


def clear_dir(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    for item in folder.iterdir():
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            try:
                item.unlink()
            except OSError:
                pass


def collect_source_images(source):
    source = Path(source)

    if source.is_file():
        return [source] if is_image(source) else []

    if source.is_dir():
        return [
            p for p in sorted(source.rglob("*"))
            if p.is_file() and is_image(p)
        ]

    return []


def q_name_from_path(path):
    match = Q_PATTERN.search(Path(path).name)
    if not match:
        return None
    return match.group(1).upper()


def prepare_candidate_inputs(source, rulebased_dir, log_func=print):
    rulebased_dir = Path(rulebased_dir)
    aligned_dir = rulebased_dir / "current" / "aligned"

    aligned_dir.mkdir(parents=True, exist_ok=True)

    # 이전 Q1/Q2/Q3/Q4 aligned 파일 전부 제거
    clear_dir(aligned_dir)

    images = collect_source_images(source)

    if not images:
        raise FileNotFoundError(f"Rule-based 입력 이미지가 없습니다: {source}")

    selected = {}

    for img_path in images:
        q_name = q_name_from_path(img_path)

        if q_name is None:
            continue

        if q_name not in selected:
            selected[q_name] = img_path

    # 단일 파일인데 Q 이름이 없으면 Q1로 임시 처리
    if not selected and len(images) == 1:
        selected["Q1"] = images[0]
        log_func("[RULE] 파일명에 Q1~Q4가 없어 단일 이미지를 Q1로 임시 처리합니다.")

    if not selected:
        raise ValueError("파일명에 Q1~Q4가 포함된 이미지가 없습니다.")

    selected_qs = []

    for q_name, src in sorted(selected.items()):
        img = read_image_unicode(src)

        if img is None:
            log_func(f"[RULE][WARN] 이미지 읽기 실패: {src}")
            continue

        dst = aligned_dir / f"current_{q_name}_aligned.png"
        write_png_unicode(dst, img)

        selected_qs.append(q_name)
        log_func(f"[RULE] {src.name} -> {dst.name}")

    if not selected_qs:
        raise RuntimeError("Rule-based 입력 이미지 준비 실패")

    log_func(f"[RULE] 이번 실행 대상 Q: {', '.join(selected_qs)}")
    log_func(f"[RULE] aligned input: {aligned_dir}")

    return selected_qs


def collect_result_images(folder, selected_qs):
    result_images = []

    folder = Path(folder)

    for q_name in selected_qs:
        q_dir = folder / f"{q_name}_candidates"

        primary = q_dir / "13_result_candidates.jpg"
        secondary = q_dir / "10_result_overlay.jpg"

        if primary.exists():
            result_images.append(primary)
        elif secondary.exists():
            result_images.append(secondary)

    return result_images


def run_cmd_utf8(cmd, cwd, log_func=print):
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    log_func("[CMD] " + " ".join(str(x) for x in cmd))

    proc = subprocess.Popen(
        [str(x) for x in cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    assert proc.stdout is not None

    for line in proc.stdout:
        log_func(line.rstrip())

    return_code = proc.wait()

    if return_code != 0:
        raise RuntimeError(f"명령 실행 실패: return code={return_code}")


def run_rulebased(source, rulebased_dir, app_dir, log_func=print):
    rulebased_dir = Path(rulebased_dir)
    app_dir = Path(app_dir)

    script = rulebased_dir / "rule_candidate_all_q_fixed.py"

    if not script.exists():
        raise FileNotFoundError(f"Rule-based candidate 실행 파일이 없습니다: {script}")

    master_dir = rulebased_dir / "master"
    output_dir = rulebased_dir / "output"

    if not master_dir.exists():
        raise FileNotFoundError(f"Rule-based master 폴더가 없습니다: {master_dir}")

    # 선택한 이미지/폴더를 current_Q*_aligned.png로 변환
    selected_qs = prepare_candidate_inputs(source, rulebased_dir, log_func=log_func)

    # 이전 output 완전 삭제
    clear_dir(output_dir)

    # fixed.py 실행
    run_cmd_utf8([sys.executable, str(script)], cwd=rulebased_dir, log_func=log_func)

    # 결과 스냅샷 저장
    snapshot = app_dir / "results" / f"rulebased_{stamp()}"

    if snapshot.exists():
        shutil.rmtree(snapshot, ignore_errors=True)

    shutil.copytree(output_dir, snapshot)

    # 이번에 선택한 Q 결과만 UI에 표시
    images = collect_result_images(snapshot, selected_qs)

    log_func(f"[RULE] candidate 결과 스냅샷: {snapshot}")
    log_func(f"[RULE] 이번 표시 대상 Q: {', '.join(selected_qs)}")
    log_func(f"[RULE] UI 표시 이미지: {len(images)}개")

    return snapshot, images
