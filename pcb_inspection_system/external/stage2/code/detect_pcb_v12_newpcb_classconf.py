
# -*- coding: utf-8 -*-
"""
detect_pcb_v12_newpcb_classconf.py

YOLOv5 PCB defect inference for recent v12 new PCB model.
Added class-specific confidence thresholds to suppress false pinhole detections.

Fixed class labels:
    0: 0_line_break
    1: 1_bridge
    2: 2_pinhole
    3: 3_deformation

Default weight:
    C:\jun\stage2\models\best_pcb_v12_newpcb.pt

Recommended for normal-board test:
    --conf 0.25 --pinhole-conf 0.80

Example:
    python detect_pcb_v12_newpcb_classconf.py ^
        --yolov5-dir C:\jun\stage2\yolov5 ^
        --weights C:\jun\stage2\models\best_pcb_v12_newpcb.pt ^
        --source C:\jun\stage2\pcb_base_dataset\roi ^
        --output C:\jun\stage2\yolo_v12_newpcb_results_classconf ^
        --img-size 640 ^
        --conf 0.25 ^
        --line-break-conf 0.45 ^
        --bridge-conf 0.50 ^
        --pinhole-conf 0.80 ^
        --deformation-conf 0.50 ^
        --save-txt ^
        --save-conf
"""
import argparse
import csv
import json
import pathlib
from pathlib import Path

import cv2
import numpy as np
import torch


try:
    pathlib.PosixPath = pathlib.WindowsPath
except Exception:
    pass


CLASS_NAMES = {
    0: "0_line_break",
    1: "1_bridge",
    2: "2_pinhole",
    3: "3_deformation",
}

NAME_ALIASES = {
    "open": "0_line_break",
    "line_break": "0_line_break",
    "break": "0_line_break",
    "broken_line": "0_line_break",
    "missing_pattern": "0_line_break",

    "short": "1_bridge",
    "bridge": "1_bridge",
    "microbridge": "1_bridge",
    "m-bridge": "1_bridge",
    "stringer_bridge": "1_bridge",

    "pinhole": "2_pinhole",
    "pin_hole": "2_pinhole",
    "photoresist_pinhole": "2_pinhole",
    "mask_pinhole": "2_pinhole",

    "deformation": "3_deformation",
    "deformat": "3_deformation",
    "protrusion": "3_deformation",
    "mousebite": "3_deformation",
    "pinch": "3_deformation",
    "line_slimming": "3_deformation",
    "ler": "3_deformation",
    "lwr": "3_deformation",
}

CLASS_COLORS = {
    0: (0, 0, 255),
    1: (255, 0, 255),
    2: (255, 0, 0),
    3: (0, 165, 255),
}

CLASS_PAD = {
    0: 5,
    1: 6,
    2: 5,
    3: 10,
}


# Visualization only. Detection txt labels are not changed.
VIS_BOX_PAD = 45
VIS_BOX_THICKNESS = 9
VIS_FONT_SCALE = 1.60
VIS_FONT_THICKNESS = 5

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def iter_images(source: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() in IMAGE_EXTS:
            return [source]
        raise ValueError(f"Unsupported source file: {source}")

    if source.is_dir():
        return [p for p in sorted(source.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]

    raise FileNotFoundError(f"Source not found: {source}")


def clip_xyxy(x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int) -> tuple[int, int, int, int]:
    x1 = int(max(0, min(image_w - 1, round(x1))))
    y1 = int(max(0, min(image_h - 1, round(y1))))
    x2 = int(max(0, min(image_w - 1, round(x2))))
    y2 = int(max(0, min(image_h - 1, round(y2))))

    if x2 <= x1:
        x2 = min(image_w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(image_h - 1, y1 + 1)

    return x1, y1, x2, y2


def expand_box(xyxy: tuple[float, float, float, float], pad: int, image_w: int, image_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    return clip_xyxy(x1 - pad, y1 - pad, x2 + pad, y2 + pad, image_w, image_h)


def xyxy_to_yolo(x1: int, y1: int, x2: int, y2: int, image_w: int, image_h: int) -> tuple[float, float, float, float]:
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / image_w, cy / image_h, bw / image_w, bh / image_h


def get_model_class_name(model_names, cls_id: int) -> str:
    if isinstance(model_names, dict):
        raw_name = str(model_names.get(cls_id, CLASS_NAMES.get(cls_id, str(cls_id))))
    elif isinstance(model_names, (list, tuple)) and 0 <= cls_id < len(model_names):
        raw_name = str(model_names[cls_id])
    else:
        raw_name = CLASS_NAMES.get(cls_id, str(cls_id))

    key = raw_name.strip().lower()
    return NAME_ALIASES.get(key, CLASS_NAMES.get(cls_id, raw_name))


def label_name_to_cls_id(label_name: str, fallback_cls_id: int) -> int:
    for cls_id, fixed_name in CLASS_NAMES.items():
        if label_name == fixed_name:
            return cls_id
    return fallback_cls_id


def class_threshold(args: argparse.Namespace, cls_id: int) -> float:
    if cls_id == 0:
        return args.line_break_conf
    if cls_id == 1:
        return args.bridge_conf
    if cls_id == 2:
        return args.pinhole_conf
    if cls_id == 3:
        return args.deformation_conf
    return args.conf


def draw_label(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, label: str, color: tuple[int, int, int]) -> None:
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    ty1 = max(0, y1 - th - baseline - 6)
    ty2 = max(th + baseline + 6, y1)

    cv2.rectangle(image, (x1, ty1), (min(image.shape[1] - 1, x1 + tw + 6), ty2), color, -1)
    cv2.putText(
        image,
        label,
        (x1 + 3, ty2 - baseline - 3),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def save_summary_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "image", "class_id", "class_name", "confidence",
        "threshold", "x1", "y1", "x2", "y2", "width", "height", "area",
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_detection(args: argparse.Namespace) -> None:
    yolov5_dir = Path(args.yolov5_dir)
    weights = Path(args.weights)
    source = Path(args.source)
    output = Path(args.output)

    if not yolov5_dir.exists():
        raise FileNotFoundError(f"YOLOv5 dir not found: {yolov5_dir}")

    if not weights.exists():
        raise FileNotFoundError(f"Weights not found: {weights}")

    images = iter_images(source)
    if not images:
        raise FileNotFoundError(f"No images found in: {source}")

    output.mkdir(parents=True, exist_ok=True)
    labels_dir = output / "labels"

    if args.save_txt:
        labels_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("[INFO] YOLOv5 PCB v12 new PCB inference with class-specific confidence")
    print("[INFO] Class map:")
    for k, v in CLASS_NAMES.items():
        print(f"  {k}: {v}")
    print(f"[INFO] thresholds:")
    print(f"  0_line_break : {args.line_break_conf}")
    print(f"  1_bridge     : {args.bridge_conf}")
    print(f"  2_pinhole    : {args.pinhole_conf}")
    print(f"  3_deformation: {args.deformation_conf}")
    print(f"[INFO] YOLOv5 dir : {yolov5_dir}")
    print(f"[INFO] Weights    : {weights}")
    print(f"[INFO] Source     : {source}")
    print(f"[INFO] Output     : {output}")
    print(f"[INFO] Images     : {len(images)}")
    print(f"[INFO] model conf/iou: {args.conf} / {args.iou}")
    print("=" * 72)

    print("[INFO] Loading model...")
    model = torch.hub.load(
        str(yolov5_dir),
        "custom",
        path=str(weights),
        source="local",
        force_reload=False,
    )

    # Keep low model.conf so detections are returned, then filter per class manually.
    model.conf = args.conf
    model.iou = args.iou

    if args.max_det is not None:
        model.max_det = args.max_det

    model_names = getattr(model, "names", CLASS_NAMES)

    all_rows = []
    per_image_summary = {}

    for idx, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            print(f"[WARN] Failed to read: {image_path}")
            continue

        h, w = image.shape[:2]
        results = model(image, size=args.img_size)
        det = results.xyxy[0].detach().cpu().numpy()

        vis = image.copy()
        label_lines = []
        counts = {name: 0 for name in CLASS_NAMES.values()}
        kept = 0
        filtered = 0

        for row in det:
            x1, y1, x2, y2, score, cls = row.tolist()
            raw_cls_id = int(cls)

            class_name = get_model_class_name(model_names, raw_cls_id)
            cls_id = label_name_to_cls_id(class_name, raw_cls_id)
            th = class_threshold(args, cls_id)

            if float(score) < th:
                filtered += 1
                continue

            pad = CLASS_PAD.get(cls_id, args.default_pad)
            bx1, by1, bx2, by2 = expand_box(
                (x1, y1, x2, y2),
                pad=pad,
                image_w=w,
                image_h=h,
            )

            counts[class_name] = counts.get(class_name, 0) + 1
            kept += 1

            label = f"{class_name} {score:.2f}"
            color = CLASS_COLORS.get(cls_id, (255, 255, 0))
            draw_label(vis, bx1, by1, bx2, by2, label, color)

            if args.save_txt:
                cx, cy, bw, bh = xyxy_to_yolo(bx1, by1, bx2, by2, w, h)

                if args.save_conf:
                    label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {score:.6f}")
                else:
                    label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            all_rows.append(
                {
                    "image": image_path.name,
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": round(float(score), 6),
                    "threshold": th,
                    "x1": bx1,
                    "y1": by1,
                    "x2": bx2,
                    "y2": by2,
                    "width": bx2 - bx1,
                    "height": by2 - by1,
                    "area": (bx2 - bx1) * (by2 - by1),
                }
            )

        out_image = output / image_path.name
        cv2.imwrite(str(out_image), vis)

        if args.save_txt:
            out_txt = labels_dir / f"{image_path.stem}.txt"
            out_txt.write_text("\n".join(label_lines), encoding="utf-8")

        per_image_summary[image_path.name] = counts

        count_text = ", ".join(f"{k}:{v}" for k, v in counts.items() if v > 0)
        if not count_text:
            count_text = "no detections"

        print(f"[{idx}/{len(images)}] {image_path.name}: kept {kept}, filtered {filtered} ({count_text})")

    save_summary_csv(output / "detection_summary.csv", all_rows)

    json_summary = {
        "class_names": CLASS_NAMES,
        "source": str(source),
        "weights": str(weights),
        "img_size": args.img_size,
        "model_conf": args.conf,
        "iou": args.iou,
        "thresholds": {
            "0_line_break": args.line_break_conf,
            "1_bridge": args.bridge_conf,
            "2_pinhole": args.pinhole_conf,
            "3_deformation": args.deformation_conf,
        },
        "per_image_summary": per_image_summary,
        "total_detections": len(all_rows),
    }

    (output / "detection_summary.json").write_text(
        json.dumps(json_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 72)
    print(f"[DONE] Saved result images to: {output}")
    if args.save_txt:
        print(f"[DONE] Saved txt labels to: {labels_dir}")
    print("[DONE] Saved summary CSV/JSON")
    print("=" * 72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv5 PCB v12 new PCB inference with class confidence thresholds")

    parser.add_argument("--yolov5-dir", default=r"C:\jun\stage2\yolov5")
    parser.add_argument("--weights", default=r"C:\jun\stage2\models\best_pcb_v12_newpcb.pt")
    parser.add_argument("--source", default=r"C:\jun\stage2\pcb_base_dataset\roi")
    parser.add_argument("--output", default=r"C:\jun\stage2\yolo_v12_newpcb_results_classconf")

    parser.add_argument("--img-size", type=int, default=640)

    # Base low threshold: used only to collect candidate detections from YOLO.
    # Final acceptance is controlled by per-class thresholds below.
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--max-det", type=int, default=300)

    parser.add_argument("--line-break-conf", type=float, default=0.45)
    parser.add_argument("--bridge-conf", type=float, default=0.50)
    parser.add_argument("--pinhole-conf", type=float, default=0.80)
    parser.add_argument("--deformation-conf", type=float, default=0.50)

    parser.add_argument("--default-pad", type=int, default=4)

    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_detection(args)


if __name__ == "__main__":
    main()


# === AUTO DEFECT DETAILS EXPORT START ===
def _auto_export_defect_details_after_main():
    """
    After YOLO inference finishes, this function reads YOLO txt labels and
    saves enlarged defect crops into:

        <output>/defect_details/<class_name>/*.png
    """
    try:
        import sys
        import json
        import csv
        from pathlib import Path

        import cv2

        CLASS_NAMES = {
            0: "line_break",
            1: "bridge",
            2: "pinhole",
            3: "deformation",
        }

        IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

        def get_arg_value(name, default=None):
            if name not in sys.argv:
                return default
            idx = sys.argv.index(name)
            if idx + 1 >= len(sys.argv):
                return default
            return sys.argv[idx + 1]

        source = get_arg_value("--source")
        output = get_arg_value("--output")

        if not source or not output:
            print("[DETAIL] skip: --source or --output missing")
            return

        source_dir = Path(source)
        output_dir = Path(output)
        labels_dir = output_dir / "labels"
        detail_dir = output_dir / "defect_details"

        if not labels_dir.exists():
            print(f"[DETAIL] skip: labels dir not found: {labels_dir}")
            return

        if source_dir.is_file():
            source_images = [source_dir]
        else:
            source_images = [
                p for p in source_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]

        image_by_stem = {p.stem: p for p in source_images}

        detail_dir.mkdir(parents=True, exist_ok=True)

        summary = []
        pad = 120
        zoom = 6

        for txt_path in labels_dir.glob("*.txt"):
            image_path = image_by_stem.get(txt_path.stem)

            if image_path is None:
                for cand in source_images:
                    if cand.stem.startswith(txt_path.stem) or txt_path.stem.startswith(cand.stem):
                        image_path = cand
                        break

            if image_path is None:
                print(f"[DETAIL][WARN] source image not found for label: {txt_path.name}")
                continue

            img = cv2.imread(str(image_path))
            if img is None:
                print(f"[DETAIL][WARN] image read failed: {image_path}")
                continue

            h, w = img.shape[:2]
            lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()

            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                try:
                    cls_id = int(float(parts[0]))
                    xc = float(parts[1])
                    yc = float(parts[2])
                    bw = float(parts[3])
                    bh = float(parts[4])
                    conf = float(parts[5]) if len(parts) >= 6 else 0.0
                except Exception:
                    continue

                class_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")

                bx1 = int((xc - bw / 2.0) * w)
                by1 = int((yc - bh / 2.0) * h)
                bx2 = int((xc + bw / 2.0) * w)
                by2 = int((yc + bh / 2.0) * h)

                bx1 = max(0, min(w - 1, bx1))
                by1 = max(0, min(h - 1, by1))
                bx2 = max(0, min(w - 1, bx2))
                by2 = max(0, min(h - 1, by2))

                if bx2 <= bx1 or by2 <= by1:
                    continue

                cx1 = max(0, bx1 - pad)
                cy1 = max(0, by1 - pad)
                cx2 = min(w, bx2 + pad)
                cy2 = min(h, by2 + pad)

                crop = img[cy1:cy2, cx1:cx2].copy()
                if crop.size == 0:
                    continue

                crop_big = cv2.resize(
                    crop,
                    None,
                    fx=zoom,
                    fy=zoom,
                    interpolation=cv2.INTER_CUBIC,
                )

                rx1 = int((bx1 - cx1) * zoom)
                ry1 = int((by1 - cy1) * zoom)
                rx2 = int((bx2 - cx1) * zoom)
                ry2 = int((by2 - cy1) * zoom)

                color = (255, 0, 255)
                if cls_id == 0:
                    color = (0, 0, 255)
                elif cls_id == 1:
                    color = (255, 0, 255)
                elif cls_id == 2:
                    color = (255, 0, 0)
                elif cls_id == 3:
                    color = (0, 165, 255)

                cv2.rectangle(crop_big, (rx1, ry1), (rx2, ry2), color, 10)

                label = f"{class_name} {conf:.2f} | {bx2-bx1}x{by2-by1}px"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.25
                thickness = 4
                (tw, th), base = cv2.getTextSize(label, font, font_scale, thickness)

                cv2.rectangle(
                    crop_big,
                    (0, 0),
                    (min(crop_big.shape[1] - 1, tw + 24), th + base + 24),
                    color,
                    -1,
                )
                cv2.putText(
                    crop_big,
                    label,
                    (12, th + 10),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )

                class_dir = detail_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)

                save_name = (
                    f"{txt_path.stem}_{i:02d}_{class_name}_"
                    f"conf{conf:.2f}_{bx2-bx1}x{by2-by1}px.png"
                )
                save_path = class_dir / save_name

                ok, buf = cv2.imencode(".png", crop_big)
                if ok:
                    buf.tofile(str(save_path))
                else:
                    continue

                summary.append({
                    "image": image_path.name,
                    "label_file": txt_path.name,
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": conf,
                    "bbox_x1": bx1,
                    "bbox_y1": by1,
                    "bbox_x2": bx2,
                    "bbox_y2": by2,
                    "bbox_w_px": bx2 - bx1,
                    "bbox_h_px": by2 - by1,
                    "crop_path": str(save_path),
                })

        json_path = detail_dir / "defect_details_summary.json"
        csv_path = detail_dir / "defect_details_summary.csv"

        json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            fieldnames = [
                "image",
                "label_file",
                "class_id",
                "class_name",
                "confidence",
                "bbox_x1",
                "bbox_y1",
                "bbox_x2",
                "bbox_y2",
                "bbox_w_px",
                "bbox_h_px",
                "crop_path",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary)

        print(f"[DETAIL] saved defect detail crops: {len(summary)}")
        print(f"[DETAIL] detail dir: {detail_dir}")
        print(f"[DETAIL] summary: {csv_path}")

    except Exception as exc:
        print(f"[DETAIL][WARN] export failed: {exc}")


if __name__ == "__main__":
    _auto_export_defect_details_after_main()
# === AUTO DEFECT DETAILS EXPORT END ===

