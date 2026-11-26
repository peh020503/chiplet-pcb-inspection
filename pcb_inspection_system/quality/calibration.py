from pathlib import Path

import cv2
import numpy as np


class CameraCalibrator:
    def __init__(self, npz_path):
        self.npz_path = Path(npz_path)
        self.loaded = False
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calib_resolution = None
        self.load()

    def load(self):
        if not self.npz_path.exists():
            return False
        data = np.load(str(self.npz_path))
        if "mtx" in data:
            self.camera_matrix = data["mtx"].astype(np.float64)
        elif "camera_matrix" in data:
            self.camera_matrix = data["camera_matrix"].astype(np.float64)
        else:
            raise KeyError("npz 파일에 mtx 또는 camera_matrix 키가 없습니다.")

        if "dist" in data:
            self.dist_coeffs = data["dist"].astype(np.float64)
        elif "dist_coeffs" in data:
            self.dist_coeffs = data["dist_coeffs"].astype(np.float64)
        else:
            raise KeyError("npz 파일에 dist 또는 dist_coeffs 키가 없습니다.")

        if "resolution" in data:
            self.calib_resolution = tuple(int(v) for v in data["resolution"].tolist())
        elif "source_resolution" in data:
            self.calib_resolution = tuple(int(v) for v in data["source_resolution"].tolist())

        self.loaded = True
        return True

    def matrix_for_frame(self, frame):
        h, w = frame.shape[:2]
        matrix = self.camera_matrix.copy()
        if self.calib_resolution is None:
            return matrix

        rw, rh = self.calib_resolution
        if rw <= 0 or rh <= 0 or (rw == w and rh == h):
            return matrix

        sx = w / rw
        sy = h / rh
        matrix[0, 0] *= sx
        matrix[0, 2] *= sx
        matrix[1, 1] *= sy
        matrix[1, 2] *= sy
        return matrix

    def undistort(self, frame):
        if not self.loaded:
            return frame
        matrix = self.matrix_for_frame(frame)
        # Keep original frame size and aspect ratio. Empty areas remain black.
        return cv2.undistort(frame, matrix, self.dist_coeffs, None, matrix)
