from pathlib import Path
from time import perf_counter

from config import APP_DIR, RULEBASED_DIR, STAGE2_DIR
from engines.rulebased_engine import run_rulebased
from engines.yolo_engine import run_yolo
from quality.result_merge import merge_rule_ai_results


def inspect_image(source, mode="rule_ai", conf=0.25, deform_pad=12, log_func=print):
    source = Path(source)
    started = perf_counter()
    rule_dir = None
    ai_dir = None
    rule_images = []
    ai_images = []
    ai_detections = []

    if mode in ("rule_ai", "rule_only"):
        log_func("[PIPELINE] 1차 Rule-based 의심부위 추출 시작")
        rule_dir, rule_images = run_rulebased(source=source, rulebased_dir=RULEBASED_DIR, app_dir=APP_DIR, log_func=log_func)
        log_func(f"[PIPELINE] 1차 Rule-based 완료: {rule_dir}")

    if mode in ("rule_ai", "ai_only"):
        log_func("[PIPELINE] 2차 AI 결함 라벨링 시작")
        ai_dir, ai_images, ai_detections = run_yolo(source=source, stage2_dir=STAGE2_DIR, app_dir=APP_DIR, conf=conf, deform_pad=deform_pad, log_func=log_func)
        log_func(f"[PIPELINE] 2차 AI 완료: {ai_dir}")

    elapsed = perf_counter() - started
    result = merge_rule_ai_results(
        source_path=source,
        elapsed_sec=elapsed,
        rule_result_dir=rule_dir,
        ai_result_dir=ai_dir,
        rule_images=rule_images,
        ai_images=ai_images,
        ai_detections=ai_detections,
        mode=mode,
    )
    log_func(f"[PIPELINE] 최종 판정: {result.judgement} / {elapsed:.2f}s")
    return result
