from pathlib import Path

from quality.result_model import QualityResult


def merge_rule_ai_results(source_path, elapsed_sec, rule_result_dir=None, ai_result_dir=None, rule_images=None, ai_images=None, ai_detections=None, mode="rule_ai"):
    rule_images = list(rule_images or [])
    ai_images = list(ai_images or [])
    ai_detections = list(ai_detections or [])

    if mode == "rule_only":
        judgement = "REVIEW" if rule_images else "OK"
        summary = f"Rule-based 결과 이미지 {len(rule_images)}개 생성"
    elif mode == "ai_only":
        judgement = "NG" if ai_detections else "OK"
        summary = f"AI 검출 {len(ai_detections)}건"
    else:
        judgement = "NG" if ai_detections else "OK"
        summary = "1차 Rule-based 의심 후보 추출 후 2차 AI 검증 완료: " + f"AI 검출 {len(ai_detections)}건"

    display_images = []
    display_images.extend(ai_images)
    display_images.extend(rule_images)

    return QualityResult(
        source_path=Path(source_path),
        mode=mode,
        judgement=judgement,
        elapsed_sec=elapsed_sec,
        rule_result_dir=rule_result_dir,
        ai_result_dir=ai_result_dir,
        rule_images=rule_images,
        ai_images=ai_images,
        ai_detections=ai_detections,
        display_images=display_images,
        summary=summary,
    )
