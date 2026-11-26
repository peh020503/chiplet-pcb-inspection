import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from config import IMAGE_EXTS


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_EXTS


def clear_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            try:
                item.unlink()
            except OSError:
                pass


def copy_images(source, dst_dir):
    source = Path(source)
    dst_dir = Path(dst_dir)
    clear_dir(dst_dir)
    copied = []

    if source.is_file():
        if not is_image(source):
            raise ValueError(f"이미지 파일이 아닙니다: {source}")
        dst = dst_dir / source.name
        shutil.copy2(source, dst)
        copied.append(dst)
        return copied

    for item in sorted(source.rglob("*")):
        if item.is_file() and is_image(item):
            dst = dst_dir / item.name
            if dst.exists():
                dst = dst_dir / f"{item.stem}_{len(copied):03d}{item.suffix}"
            shutil.copy2(item, dst)
            copied.append(dst)

    if not copied:
        raise FileNotFoundError(f"이미지가 없습니다: {source}")

    return copied


def run_cmd(cmd, cwd, log_func=print):
    log_func("[CMD] " + " ".join(map(str, cmd)))
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in proc.stdout:
        log_func(line.rstrip())
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"명령 실행 실패: return code={ret}")


def collect_images(folder, skip_label_dirs=True):
    images = []
    for item in sorted(Path(folder).rglob("*")):
        if not item.is_file() or not is_image(item):
            continue
        if skip_label_dirs and "labels" in [part.lower() for part in item.parts]:
            continue
        images.append(item)
    return images


def read_yolo_labels(folder):
    labels_dir = Path(folder) / "labels"
    if not labels_dir.exists():
        return []
    detections = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            confidence = None
            if len(parts) >= 6:
                try:
                    confidence = float(parts[5])
                except ValueError:
                    confidence = None
            detections.append({"label_file": label_path, "class_id": parts[0], "raw": line.strip(), "confidence": confidence})
    return detections
