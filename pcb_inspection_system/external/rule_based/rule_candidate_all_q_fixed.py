import cv2
import numpy as np
import os
import json
import csv


# ==========================================================
# Q1~Q4 Candidate-Only Compare - RECALL MODE
# AI 후보 추출용: 박스를 조금 더 많이 잡는 설정
# ==========================================================


# ==========================================================
# 1. 경로 설정
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MASTER_DIR = os.path.join(BASE_DIR, "master")  
PSEUDO_ALIGNED_DIR = os.path.join(BASE_DIR, "pseudo_aligned")  
PSEUDO_DIR = os.path.join(BASE_DIR, "pseudo")
CURRENT_ALIGNED_DIR = os.path.join(BASE_DIR, "current", "aligned")
CURRENT_DIR = os.path.join(BASE_DIR, "current")
ROI_DIR = os.path.join(BASE_DIR, "roi")
OUTPUT_BASE_DIR = os.path.join(BASE_DIR, "output")

Q_LIST = ["Q1", "Q2", "Q3", "Q4"]

os.makedirs(ROI_DIR, exist_ok=True)
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)


# ==========================================================
# 2. 실행 설정
# ==========================================================
# [확인] ROI를 새로 지정하기 위해 True 유지
RESET_ROI = False

SHOW_VIEWER_AFTER_EACH_Q = False
SAVE_CROPS = True
SHOW_INDEX = True
CROP_PADDING = 8
BOX_PADDING = 1
PIXEL_TO_UM = 16.13


# ==========================================================
# 3. 핵심 튜닝값
# ==========================================================
MASTER_THRESHOLD = 180
ILLUMINATION_SIGMA = 25
CURRENT_DARK_THRESHOLD = 145
MASTER_NEAR_DILATE = 6
CURRENT_NEAR_DILATE = 8
MIN_CURRENT_COMPONENT_AREA = 35
OPEN_KERNEL_SIZE = 1
CLOSE_KERNEL_SIZE = 2

MIN_CANDIDATE_AREA = 80
MAX_CANDIDATE_AREA = 25000

MIN_BOX_W = 5
MIN_BOX_H = 5
MAX_BOX_W = 280
MAX_BOX_H = 280
MAX_ASPECT = 20.0

REMOVE_LONG_THIN = True
LONG_THIN_W = 230
LONG_THIN_H = 9
LONG_THIN_H2 = 230
LONG_THIN_W2 = 9

MIN_LINE_OVERLAP_RATIO = 0.70
MERGE_NEARBY_BOXES = True
MERGE_DISTANCE = 3
SECOND_MERGE = True
SECOND_MERGE_DISTANCE = 4

ENABLE_BRIGHT_CANDIDATE = False
TOPHAT_KERNEL_SIZE = 31
TOPHAT_THRESHOLD = 28
MIN_BRIGHT_AREA = 45

ROI_COLOR = (0, 255, 255)
BOX_COLOR = (0, 0, 255)


# ==========================================================
# [자동화 필터] 외곽의 무관한 직선 패턴들을 파기하는 함수
# ==========================================================
def filter_main_traces(binary_mask):
    """가장 거대한 안쪽 메인 패턴 덩어리를 기준으로, 그에 비해 너무 자잘한 외곽선들은 제거"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask
    
    areas = [stats[label, cv2.CC_STAT_AREA] for label in range(1, num_labels)]
    if not areas:
        return binary_mask
        
    max_area = max(areas)
    cleaned = np.zeros_like(binary_mask)
    
    for label in range(1, num_labels):
        # 가장 큰 중심 덩어리 면적의 20% 이상인 것만 메인 패턴으로 인정
        if stats[label, cv2.CC_STAT_AREA] >= max_area * 0.20:
            cleaned[labels == label] = 255
            
    return cleaned


# ==========================================================
# 4. Q별 경로 및 마스크 생성
# ==========================================================
def get_paths(q_name):
    reference_candidates = [
        os.path.join(PSEUDO_ALIGNED_DIR, f"pseudo_{q_name}_aligned.png"),
        os.path.join(PSEUDO_DIR, f"{q_name}.png"),
        os.path.join(MASTER_DIR, f"master_{q_name}.png"),
    ]
    master_path = next((p for p in reference_candidates if os.path.exists(p)), reference_candidates[0])

    current_candidates = [
        os.path.join(CURRENT_DIR, f"current_{q_name}_aligned.png"),
        os.path.join(CURRENT_ALIGNED_DIR, f"current_{q_name}_aligned.png"),
        os.path.join(CURRENT_DIR, f"{q_name}.png"),
    ]
    current_path = next((p for p in current_candidates if os.path.exists(p)), current_candidates[0])

    output_dir = os.path.join(OUTPUT_BASE_DIR, f"{q_name}_candidates")
    roi_file = os.path.join(ROI_DIR, f"{q_name}_candidate_roi.json")
    os.makedirs(output_dir, exist_ok=True)

    return master_path, current_path, output_dir, roi_file


def get_kicad_geometry_path(q_name):
    candidates = [
        os.path.join(MASTER_DIR, f"master_{q_name}.png"),
        os.path.join(MASTER_DIR, f"{q_name}.png"),
        os.path.join(MASTER_DIR, f"{q_name}_master.png"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def create_geometry_masks_from_kicad(geometry_img, roi_mask, target_shape):
    if geometry_img.shape[:2] != target_shape[:2]:
        geometry_img = cv2.resize(geometry_img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(geometry_img, cv2.COLOR_BGR2GRAY)
    geom_mask = np.zeros_like(gray, dtype=np.uint8)
    geom_mask[gray < MASTER_THRESHOLD] = 255
    geom_mask = cv2.bitwise_and(geom_mask, roi_mask)

    geom_mask = cv2.morphologyEx(geom_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    geom_mask = remove_small_components(geom_mask, 80)
    
    # [필터 적용]
    geom_mask = filter_main_traces(geom_mask)

    geom_near = cv2.dilate(geom_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASTER_NEAR_DILATE, MASTER_NEAR_DILATE)))
    geom_near = cv2.bitwise_and(geom_near, roi_mask)

    return gray, geom_mask, geom_near


# ==========================================================
# 5. 이미지 기본 유틸
# ==========================================================
def load_image(path):
    img = cv2.imread(path)
    if img is None: raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {path}")
    return img


def remove_small_components(binary_mask, min_area):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    cleaned = np.zeros_like(binary_mask)
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label] = 255
    return cleaned


def correct_illumination(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=ILLUMINATION_SIGMA, sigmaY=ILLUMINATION_SIGMA)
    corrected = cv2.divide(gray, background, scale=255)
    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray, corrected


def create_tophat_score(corrected_gray):
    k = TOPHAT_KERNEL_SIZE + 1 if TOPHAT_KERNEL_SIZE % 2 == 0 else TOPHAT_KERNEL_SIZE
    return cv2.morphologyEx(corrected_gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def keep_only_trace_components(binary_mask, min_area=80):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    cleaned = np.zeros_like(binary_mask)
    H, W = binary_mask.shape[:2]

    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])

        if area < min_area or w < 3 or h < 3 or area > 0.20 * H * W: continue
        aspect = max(w / float(max(h, 1)), h / float(max(w, 1)))

        if aspect >= 1.6 or area >= 250:
            cleaned[labels == label] = 255
    return cleaned


# ==========================================================
# 6. ROI 선택 및 마스크 처리
# ==========================================================
def select_roi_from_image(img, roi_file, q_name):
    h, w = img.shape[:2]
    scale = min(850 / w, 650 / h, 1.0)
    display = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    roi = cv2.selectROI(f"Select Candidate ROI - {q_name}", display, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()

    x, y, rw, rh = roi
    if rw == 0 or rh == 0: raise RuntimeError(f"{q_name} ROI 선택 취소")

    roi_data = {"x0": int(x / scale), "y0": int(y / scale), "x1": int((x + rw) / scale), "y1": int((y + rh) / scale)}
    with open(roi_file, "w", encoding="utf-8") as f:
        json.dump(roi_data, f, indent=4, ensure_ascii=False)
    return roi_data


def load_or_select_roi(img, roi_file, q_name):
    if (not RESET_ROI) and os.path.exists(roi_file):
        with open(roi_file, "r", encoding="utf-8") as f: return json.load(f)
    return select_roi_from_image(img, roi_file, q_name)


def make_roi_mask(shape, roi_data):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    x0, y0 = max(0, min(w - 1, int(roi_data["x0"]))), max(0, min(h - 1, int(roi_data["y0"])))
    x1, y1 = max(0, min(w, int(roi_data["x1"]))), max(0, min(h, int(roi_data["y1"])))
    mask[y0:y1, x0:x1] = 255
    return mask


# ==========================================================
# 7. master/current mask 생성 (필터 포함)
# ==========================================================
def create_master_masks(master, roi_mask):
    gray = cv2.cvtColor(master, cv2.COLOR_BGR2GRAY)
    master_mask = np.zeros_like(gray, dtype=np.uint8)
    master_mask[gray < MASTER_THRESHOLD] = 255
    master_mask = cv2.bitwise_and(master_mask, roi_mask)

    master_mask = cv2.morphologyEx(master_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    master_mask = remove_small_components(master_mask, 80)
    master_mask = keep_only_trace_components(master_mask, min_area=80)
    
    # [필터 적용]
    master_mask = filter_main_traces(master_mask)

    master_near = cv2.dilate(master_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASTER_NEAR_DILATE, MASTER_NEAR_DILATE)))
    master_near = cv2.bitwise_and(master_near, roi_mask)

    return gray, master_mask, master_near


def create_current_masks(current, roi_mask):
    gray, corrected = correct_illumination(current)
    current_dark = np.zeros_like(corrected, dtype=np.uint8)
    current_dark[corrected < CURRENT_DARK_THRESHOLD] = 255
    current_dark = cv2.bitwise_and(current_dark, roi_mask)
    current_dark = remove_small_components(current_dark, MIN_CURRENT_COMPONENT_AREA)

    current_dark = cv2.morphologyEx(current_dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    current_dark = cv2.morphologyEx(current_dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    current_near = cv2.dilate(current_dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CURRENT_NEAR_DILATE, CURRENT_NEAR_DILATE)))
    current_near = cv2.bitwise_and(current_near, roi_mask)

    return gray, corrected, current_dark, current_near


# ==========================================================
# 8~10. 후보 영역 연산 및 매칭 (기존과 동일)
# ==========================================================
def clean_seed(seed):
    if OPEN_KERNEL_SIZE > 0:
        seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE)))
    if CLOSE_KERNEL_SIZE > 0:
        seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE)))
    return seed


def create_bright_candidate(corrected, roi_mask, line_zone):
    tophat = create_tophat_score(corrected)
    bright = np.zeros_like(corrected, dtype=np.uint8)
    bright[tophat > TOPHAT_THRESHOLD] = 255
    bright = cv2.bitwise_and(bright, roi_mask)
    bright_on_line = cv2.remove_small_components(cv2.bitwise_and(bright, line_zone), MIN_BRIGHT_AREA)
    return tophat, bright_on_line


def create_candidate_seed(master_mask, master_near, current_dark, current_near, corrected, roi_mask):
    line_zone = cv2.bitwise_and(master_near, roi_mask)
    master_core = cv2.bitwise_and(cv2.erode(master_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))), roi_mask)

    missing_signal = cv2.bitwise_and(master_core, cv2.bitwise_not(current_near))
    extra_signal = cv2.bitwise_and(current_dark, cv2.bitwise_and(line_zone, cv2.bitwise_not(master_mask)))

    candidate_seed = cv2.bitwise_and(cv2.bitwise_or(missing_signal, extra_signal), line_zone)

    if ENABLE_BRIGHT_CANDIDATE:
        tophat, bright_signal = create_bright_candidate(corrected, roi_mask, line_zone)
        candidate_seed = cv2.bitwise_or(candidate_seed, cv2.bitwise_and(bright_signal, line_zone))
    else:
        tophat = create_tophat_score(corrected)
        bright_signal = np.zeros_like(candidate_seed)

    return clean_seed(candidate_seed), missing_signal, extra_signal, bright_signal, line_zone, tophat


def box_line_overlap_ratio(x, y, w, h, line_zone):
    patch = line_zone[y:y + h, x:x + w]
    return 0.0 if patch.size == 0 else float(np.mean(patch > 0))


def is_valid_box(x, y, w, h, area, line_zone):
    if area < MIN_CANDIDATE_AREA or area > MAX_CANDIDATE_AREA: return False
    if w < MIN_BOX_W or h < MIN_BOX_H or w > MAX_BOX_W or h > MAX_BOX_H: return False
    if max(w / float(max(h, 1)), h / float(max(w, 1))) > MAX_ASPECT: return False

    if REMOVE_LONG_THIN:
        if (w >= LONG_THIN_W and h <= LONG_THIN_H) or (h >= LONG_THIN_H2 and w <= LONG_THIN_W2): return False

    return box_line_overlap_ratio(x, y, w, h, line_zone) >= MIN_LINE_OVERLAP_RATIO


def pad_box(x, y, w, h, image_shape, pad):
    h_img, w_img = image_shape[:2]
    return int(max(0, x - pad)), int(max(0, y - pad)), int(min(w_img, x + w + pad) - max(0, x - pad)), int(min(h_img, y + h + pad) - max(0, y - pad))


def extract_candidate_boxes(candidate_seed, line_zone, image_shape):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_seed, connectivity=8)
    boxes = []
    for label in range(1, num_labels):
        area, x, y, w, h = stats[label, cv2.CC_STAT_AREA], stats[label, cv2.CC_STAT_LEFT], stats[label, cv2.CC_STAT_TOP], stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
        if not is_valid_box(x, y, w, h, area, line_zone): continue
        px, py, pw, ph = pad_box(x, y, w, h, image_shape, BOX_PADDING)
        boxes.append({"x": px, "y": py, "w": pw, "h": ph, "area": area, "class": "candidate"})
    return boxes


def boxes_are_close(a, b, dist):
    return not (a["x"] + a["w"] + dist < b["x"] or b["x"] + b["w"] < a["x"] - dist or a["y"] + a["h"] + dist < b["y"] or b["y"] + b["h"] < a["y"] - dist)


def merge_two_boxes(a, b):
    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
    return {"x": int(x0), "y": int(y0), "w": int(max(a["x"] + a["w"], b["x"] + b["w"]) - x0), "h": int(max(a["y"] + a["h"], b["y"] + b["h"]) - y0), "area": int(a.get("area", 0) + b.get("area", 0)), "class": "candidate"}


def merge_boxes(boxes, dist):
    if not boxes: return []
    merged, changed = boxes[:], True
    while changed:
        changed = False
        result, used = [], [False] * len(merged)
        for i in range(len(merged)):
            if used[i]: continue
            current = merged[i]
            for j in range(i + 1, len(merged)):
                if not used[j] and boxes_are_close(current, merged[j], dist):
                    nb = merge_two_boxes(current, merged[j])
                    if nb["w"] <= MAX_BOX_W and nb["h"] <= MAX_BOX_H:
                        current, used[j], changed = nb, True, True
            used[i] = True
            result.append(current)
        merged = result
    return merged


# ==========================================================
# 11~12. 저장 및 결과 뷰어
# ==========================================================
def draw_candidate_overlay(current, roi_mask, boxes):
    overlay = current.copy()
    roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, roi_contours, -1, ROI_COLOR, 2)

    candidate_mask = np.zeros(current.shape[:2], dtype=np.uint8)
    candidates = []

    for idx, b in enumerate(boxes, start=1):
        x, y, w, h, area = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"]), int(b["area"])
        cv2.rectangle(candidate_mask, (x, y), (x + w, y + h), 255, thickness=-1)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), BOX_COLOR, 2)

        if SHOW_INDEX:
            cv2.putText(overlay, str(idx), (x, max(y - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLOR, 1)
        candidates.append({"index": idx, "class": "candidate", "x": x, "y": y, "w": w, "h": h, "area": area})

    text, color = f"CANDIDATES: {len(candidates)}" if candidates else "PASS", (0, 0, 255) if candidates else (0, 255, 0)
    cv2.putText(overlay, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return overlay, candidate_mask, candidates


def save_crops(current, candidates, output_dir):
    crop_dir = os.path.join(output_dir, "candidate_crops")
    os.makedirs(crop_dir, exist_ok=True)
    h_img, w_img = current.shape[:2]

    for c in candidates:
        x, y, w, h = c["x"], c["y"], c["w"], c["h"]
        x0, y0 = max(0, x - CROP_PADDING), max(0, y - CROP_PADDING)
        x1, y1 = min(w_img, x + w + CROP_PADDING), min(h_img, y + h + CROP_PADDING)

        crop = current[y0:y1, x0:x1]
        if crop.size == 0: continue
        crop_path = os.path.join(crop_dir, f"{c['index']:04d}_candidate_x{x}_y{y}_w{w}_h{h}.png")
        cv2.imwrite(crop_path, crop)
        c["crop_path"] = os.path.relpath(crop_path, output_dir).replace("\\", "/")


def save_candidate_csv(candidates, output_dir, q_name):
    csv_path = os.path.join(output_dir, "candidate_boxes.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "q_name", "class", "x_px", "y_px", "w_px", "h_px", "area_px", "x_um", "y_um", "w_um", "h_um", "crop_path"])
        for c in candidates:
            x, y, w, h = c["x"], c["y"], c["w"], c["h"]
            writer.writerow([c["index"], q_name, "candidate", x, y, w, h, c["area"], round(x * PIXEL_TO_UM, 2), round(y * PIXEL_TO_UM, 2), round(w * PIXEL_TO_UM, 2), round(h * PIXEL_TO_UM, 2), c.get("crop_path", "")])


def save_candidate_json(candidates, output_dir, q_name, master_path, current_path, roi_file):
    json_path = os.path.join(output_dir, "candidate_boxes.json")
    data = {
        "q_name": q_name, "total_candidates": len(candidates), "candidates": candidates,
        "metadata": {
            "master_path": master_path, "current_path": current_path, "roi_file": roi_file, "pixel_to_um": PIXEL_TO_UM,
            "parameters": {"CURRENT_DARK_THRESHOLD": CURRENT_DARK_THRESHOLD, "MIN_CANDIDATE_AREA": MIN_CANDIDATE_AREA}
        }
    }
    with open(json_path, "w", encoding="utf-8") as f: json.dump(data, f, indent=2, ensure_ascii=False)


def save_summary_csv(rows):
    with open(os.path.join(OUTPUT_BASE_DIR, "candidate_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["q_name", "status", "num_candidates", "output_dir", "overlay_path", "csv_path", "json_path"])
        for r in rows: writer.writerow([r.get("q_name", ""), r.get("status", ""), r.get("num_candidates", ""), r.get("output_dir", ""), r.get("overlay_path", ""), r.get("csv_path", ""), r.get("json_path", "")])


class SimpleViewer:
    def __init__(self, win_name, img): self.win_name, self.img = win_name, img
    def run(self):
        h, w = self.img.shape[:2]
        scale = min(1100 / w, 800 / h, 1.0)
        cv2.imshow(self.win_name, cv2.resize(self.img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA))
        cv2.waitKey(0)
        cv2.destroyWindow(self.win_name)


# ==========================================================
# 13. 메인 프로세스
# ==========================================================
def run_one_q(q_name):
    master_path, current_path, output_dir, roi_file = get_paths(q_name)
    if not os.path.exists(master_path) or not os.path.exists(current_path):
        return {"q_name": q_name, "status": "missing_files", "num_candidates": ""}

    master, current = load_image(master_path), load_image(current_path)
    if current.shape[:2] != master.shape[:2]:
        current = cv2.resize(current, (master.shape[1], master.shape[0]), interpolation=cv2.INTER_AREA)

    roi_data = load_or_select_roi(master, roi_file, q_name)
    roi_mask = make_roi_mask(master.shape, roi_data)

    geometry_path = get_kicad_geometry_path(q_name)
    if geometry_path is not None:
        master_gray, master_mask, master_near = create_geometry_masks_from_kicad(load_image(geometry_path), roi_mask, master.shape)
    else:
        master_gray, master_mask, master_near = create_master_masks(master, roi_mask)

    current_gray, corrected, current_dark, current_near = create_current_masks(current, roi_mask)
    candidate_seed, missing_signal, extra_signal, bright_signal, line_zone, tophat = create_candidate_seed(master_mask, master_near, current_dark, current_near, corrected, roi_mask)

    boxes = merge_boxes(merge_boxes(extract_candidate_boxes(candidate_seed, line_zone, current.shape), MERGE_DISTANCE), SECOND_MERGE_DISTANCE)
    overlay, candidate_mask, candidates = draw_candidate_overlay(current, roi_mask, boxes)

    if SAVE_CROPS: save_crops(current, candidates, output_dir)
    save_candidate_csv(candidates, output_dir, q_name)
    save_candidate_json(candidates, output_dir, q_name, master_path, current_path, roi_file)

    save_map = {
        "01_master.png": master, "02_current.png": current, "03_geometry_line_mask.png": master_mask,
        "13_result_candidates.jpg": overlay, "10_result_overlay.jpg": overlay
    }
    for fname, img in save_map.items(): cv2.imwrite(os.path.join(output_dir, fname), img)

    if SHOW_VIEWER_AFTER_EACH_Q: SimpleViewer(f"{q_name} candidates", overlay).run()
    return {"q_name": q_name, "status": "ok", "num_candidates": len(candidates), "output_dir": output_dir, "overlay_path": os.path.join(output_dir, "13_result_candidates.jpg"), "csv_path": os.path.join(output_dir, "candidate_boxes.csv"), "json_path": os.path.join(output_dir, "candidate_boxes.json")}


def main():
    rows = []
    for q_name in Q_LIST:
        try: rows.append(run_one_q(q_name))
        except Exception as e: rows.append({"q_name": q_name, "status": f"error: {e}", "num_candidates": ""})
    save_summary_csv(rows)


if __name__ == "__main__":
    main()