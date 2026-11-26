# -*- coding: utf-8 -*-
"""
engines/yolo_engine.py

YOLOv8 inference wrapper for PCB / chiplet defect inspection.

기존 YOLOv5 기반 detect_pcb_v12_newpcb_classconf.py 호출 방식을 제거하고,
Ultralytics YOLOv8 모델(best.pt)을 직접 로드하여 추론한다.

기존 quality.pipeline / ui.quality_view 와의 호환을 위해
run_yolo(source, stage2_dir, app_dir, conf=0.05, deform_pad=4, log_func=print)
시그니처는 그대로 유지한다.

필수 모델 위치:
    C:\\jun\\pcb_inspection_system\\external\\stage2\\models\\best.pt

출력 구조:
    results/ai_YYYYMMDD_HHMMSS/
        *.png 또는 *.jpg          # YOLOv8 결과 이미지
        labels/
            *.txt                 # YOLO normalized label txt
"""

from pathlib import Path
import shutil
import time
import traceback

from ultralytics import YOLO

from engines.common import collect_images, read_yolo_labels, stamp


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _is_image(path):
    """이미지 파일 여부 확인."""
    try:
        return Path(path).suffix.lower() in IMAGE_EXTS
    except Exception:
        return False


def _safe_clear_dir(folder):
    """
    폴더 내부 파일을 안전하게 정리한다.
    폴더 자체는 유지한다.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    for p in folder.iterdir():
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
        except Exception:
            pass


def _copy_images_for_yolo(source, input_dir):
    """
    YOLO 입력 이미지를 work/ai_input 폴더로 복사한다.

    기존 copy_images(source, input_dir)가 단일 파일 입력을 제대로 처리하지 못하는 경우가 있어
    여기서는 단일 파일/폴더 입력을 모두 직접 처리한다.

    Parameters
    ----------
    source : str | Path
        이미지 파일 또는 이미지 폴더
    input_dir : str | Path
        YOLO에 입력할 임시 폴더

    Returns
    -------
    copied : list[Path]
        복사된 이미지 경로 목록
    """
    source = Path(source)
    input_dir = Path(input_dir)

    _safe_clear_dir(input_dir)

    images = []

    if source.is_file():
        if _is_image(source):
            images = [source]
    elif source.is_dir():
        # collect_images는 기존 프로젝트 유틸 사용
        images = list(collect_images(source))
    else:
        images = []

    copied = []

    for img in images:
        img = Path(img)
        if not img.exists() or not img.is_file():
            continue
        if not _is_image(img):
            continue

        dst = input_dir / img.name

        # 같은 이름 충돌 방지
        if dst.exists():
            stem = img.stem
            suffix = img.suffix
            idx = 1
            while True:
                candidate = input_dir / f"{stem}_{idx}{suffix}"
                if not candidate.exists():
                    dst = candidate
                    break
                idx += 1

        shutil.copy2(img, dst)
        copied.append(dst)

    return copied


def _find_best_weights(stage2_dir):
    """
    YOLOv8 best.pt 파일을 찾는다.

    우선순위:
    1. external/stage2/models/best.pt
    2. external/stage2/models/best_yolov8s.pt
    3. external/stage2/models/runs_best.pt
    """
    stage2_dir = Path(stage2_dir)

    candidates = [
        stage2_dir / "models" / "best.pt",
        stage2_dir / "models" / "best_yolov8s.pt",
        stage2_dir / "models" / "runs_best.pt",
    ]

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    # 최후 fallback: models 폴더 안의 best*.pt 탐색
    models_dir = stage2_dir / "models"
    if models_dir.exists():
        for p in sorted(models_dir.glob("best*.pt")):
            if p.exists() and p.is_file():
                return p

    return candidates[0]


def _find_result_images(output_dir):
    """
    YOLO 결과 이미지 수집.
    labels 폴더 내부 파일은 제외한다.
    """
    output_dir = Path(output_dir)
    result_images = []

    for p in output_dir.rglob("*"):
        if not p.is_file():
            continue
        if "labels" in [part.lower() for part in p.parts]:
            continue
        if _is_image(p):
            result_images.append(p)

    return sorted(result_images)


def _read_yolo_labels_fallback(output_dir, log_func=print):
    """
    기존 read_yolo_labels(output_dir)를 우선 사용하되,
    결과가 비어 있으면 labels/*.txt를 직접 읽어 fallback한다.

    반환 dict 형식은 ui.quality_view.normalize_detections()와 호환되도록 구성:
        {
            "class_id": int,
            "class_name": str,
            "conf": float | None,
            "yolo": [cx, cy, w, h],
            "source": txt_path
        }
    """
    output_dir = Path(output_dir)

    # 1차: 기존 공통 함수 사용
    try:
        detections = read_yolo_labels(output_dir)
        if detections:
            return detections
    except Exception as exc:
        log_func(f"[AI][WARN] read_yolo_labels 실패, fallback 사용: {exc}")

    # 2차: 직접 txt 파싱
    label_dir = output_dir / "labels"
    if not label_dir.exists():
        return []

    class_names = {
        0: "line_break",
        1: "bridge",
        2: "pinhole",
        3: "deformation",
    }

    detections = []

    for txt_path in sorted(label_dir.glob("*.txt")):
        try:
            lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            try:
                cls = int(float(parts[0]))
                cx = float(parts[1])
                cy = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
                conf = float(parts[5]) if len(parts) >= 6 else None

                detections.append({
                    "class_id": cls,
                    "class_name": class_names.get(cls, f"class{cls}"),
                    "conf": conf,
                    "yolo": [cx, cy, bw, bh],
                    "label_file": str(txt_path),
                })
            except Exception:
                continue

    return detections


def run_yolo(source, stage2_dir, app_dir, conf=0.05, deform_pad=4, log_func=print):
    """
    YOLOv8 inference wrapper.

    Parameters
    ----------
    source : str | Path
        이미지 파일 또는 이미지 폴더.
        Rule-only 이후 넘겨받은 단일 capture 이미지도 정상 처리한다.
    stage2_dir : str | Path
        external/stage2 경로.
    app_dir : str | Path
        프로젝트 루트 경로.
    conf : float
        YOLO confidence threshold.
    deform_pad : int
        기존 UI/파이프라인 호환용 인자.
        YOLOv8 직접 추론에서는 사용하지 않지만 함수 시그니처 유지를 위해 남겨둔다.
    log_func : callable
        로그 출력 함수.

    Returns
    -------
    output_dir : Path
        AI 결과 폴더.
    images : list[Path]
        YOLO 결과 이미지 목록.
    detections : list
        YOLO label txt에서 읽은 detection 목록.
    """
    stage2_dir = Path(stage2_dir)
    app_dir = Path(app_dir)
    source = Path(source)

    log_func("[AI] YOLOv8 inference wrapper start")

    # 입력 이미지 임시 폴더
    input_dir = app_dir / "work" / "ai_input"
    input_dir.mkdir(parents=True, exist_ok=True)

    copied = _copy_images_for_yolo(source, input_dir)

    if not copied:
        raise FileNotFoundError(f"AI 입력 이미지가 없습니다: {source}")

    log_func(f"[AI] 입력 이미지 {len(copied)}개 복사 완료: {input_dir}")

    # best.pt 탐색
    weights = _find_best_weights(stage2_dir)

    if not weights.exists():
        raise FileNotFoundError(
            "[AI] YOLOv8 best.pt 파일이 없습니다.\n"
            f"다음 위치에 Kaggle에서 받은 best.pt를 넣어주세요:\n{weights}"
        )

    log_func(f"[AI] YOLOv8 weights: {weights}")

    # 결과 폴더
    output_dir = app_dir / "results" / f"ai_{stamp()}"
    output_dir.mkdir(parents=True, exist_ok=True)

    log_func(f"[AI] source: {input_dir}")
    log_func(f"[AI] output: {output_dir}")
    log_func(f"[AI] conf={conf}")

    try:
        # 모델 로드
        model = YOLO(str(weights))

        # device는 일단 CPU 고정.
        # GPU 환경이면 device=0으로 바꿔도 됨.
        model.predict(
            source=str(input_dir),
            imgsz=1280,
            conf=float(conf),
            iou=0.40,
            save=True,
            augment=True,    
            save_txt=True,
            save_conf=True,
            project=str(output_dir.parent),
            name=output_dir.name,
            exist_ok=True,
            device="cpu",
            verbose=False,
        )

        log_func("[AI] YOLOv8 추론 완료")

    except Exception as exc:
        log_func(f"[AI][ERROR] YOLOv8 추론 실패: {exc}")
        log_func(traceback.format_exc())
        raise

    # 결과 이미지 / 라벨 읽기
    images = _find_result_images(output_dir)
    detections = _read_yolo_labels_fallback(output_dir, log_func=log_func)

    log_func(f"[AI] 결과 이미지 {len(images)}개")
    log_func(f"[AI] detections {len(detections)}개")

    return output_dir, images, detections
