# -*- coding: utf-8 -*-
"""
cd_measure_v2.py

기존 cd.py의 CD 측정 정확도를 강화한 모듈.

원본 cd.py의 약점 5가지를 보완:
  1. erf 피팅 윈도우 → 적응형 (edge 간격 기반)
  2. gradient 방법 → 서브픽셀 보간 추가 (parabolic fit)
  3. 임계값 → 적응형 (로컬 SNR 기반)
  4. polarity 검증 → 엄격한 rising→falling 쌍 매칭
  5. 통계적 검증 → outlier 제거 + 신뢰도 점수

사용법:
    # cd.py에서 import
    from cd_measure_v2 import EnhancedEdgeDetector, measure_cd_v2

    # 옵션 A: 함수 호출
    edges, sigmas, pols, scores = measure_cd_v2(
        profile, px_per_sample,
        um_per_pixel=0.5,
        method="erf_adaptive"
    )

    # 옵션 B: 클래스 사용 (설정 조정)
    detector = EnhancedEdgeDetector(method="erf_adaptive")
    detector.set_um_per_pixel(0.5)
    edges, sigmas, pols, scores = detector.detect(profile, px_per_sample)
    pairs = detector.match_pairs(edges, pols)
    widths_px = [(e2 - e1) for e1, e2 in pairs]

또는 기존 CDMetrologyTool의 detect_edges_xxx 메서드를 대체해도 됨.
"""

import numpy as np

try:
    from scipy.optimize import curve_fit
    from scipy.special import erf
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False


# ════════════════════════════════════════════════════════════
# 유틸 (cd.py와 호환)
# ════════════════════════════════════════════════════════════
def safe_smooth(profile, sigma):
    profile = profile.astype(np.float32)
    if SCIPY_OK:
        return gaussian_filter1d(profile, sigma=sigma)
    # numpy fallback
    k = max(3, int(sigma * 6 + 1) | 1)
    kernel = np.exp(-((np.arange(k) - k // 2) ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return np.convolve(profile, kernel, mode="same")


def safe_find_peaks(values, height, distance):
    if SCIPY_OK:
        return find_peaks(values, height=height, distance=distance)
    peaks = []
    last = -10 ** 9
    for i in range(1, len(values) - 1):
        if i - last < distance:
            continue
        if values[i] >= height and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            peaks.append(i)
            last = i
    return np.array(peaks, dtype=int), {}


# ════════════════════════════════════════════════════════════
# 개선점 1, 2: 서브픽셀 정밀도
# ════════════════════════════════════════════════════════════
def parabolic_subpixel(values, peak_idx):
    """피크 주변 3점으로 포물선 피팅 → 서브픽셀 위치.
    
    y = a*x^2 + b*x + c
    max at x = -b/(2a)
    
    Returns:
        float: 서브픽셀 위치 보정값 (-0.5 ~ +0.5 범위)
    """
    if peak_idx <= 0 or peak_idx >= len(values) - 1:
        return 0.0
    
    y0 = float(values[peak_idx - 1])
    y1 = float(values[peak_idx])
    y2 = float(values[peak_idx + 1])
    
    denom = (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-12:
        return 0.0
    
    delta = 0.5 * (y0 - y2) / denom
    # 보정값이 너무 크면 신뢰성 낮음 → clip
    return max(-1.0, min(1.0, delta))


# ════════════════════════════════════════════════════════════
# 개선점 3: 적응형 임계값
# ════════════════════════════════════════════════════════════
def adaptive_edge_threshold(abs_deriv, base_ratio=0.25, robust=True):
    """노이즈 수준에 따라 자동으로 임계값 조정.
    
    Args:
        abs_deriv: |derivative| 배열
        base_ratio: 기본 임계 비율 (max 대비)
        robust: True면 percentile 기반, False면 max 기반
    
    Returns:
        float: 임계값
    """
    if robust:
        # 상위 5% 지점을 "신호" 기준으로 사용 (outlier 영향 적음)
        signal_level = float(np.percentile(abs_deriv, 95))
        # 노이즈 추정: 중앙값 (median)
        noise_level = float(np.median(abs_deriv))
        
        # SNR 기반 동적 ratio
        if signal_level > 0:
            snr_ratio = signal_level / max(noise_level, 1e-6)
            if snr_ratio > 10:    # 깨끗한 영상
                ratio = base_ratio
            elif snr_ratio > 5:   # 보통
                ratio = base_ratio * 1.3
            else:                  # 노이즈 많음
                ratio = base_ratio * 1.6
        else:
            ratio = base_ratio
        
        return max(signal_level * ratio, noise_level * 3.0)
    else:
        return float(abs_deriv.max() * base_ratio)


# ════════════════════════════════════════════════════════════
# 강화된 Edge Detector
# ════════════════════════════════════════════════════════════
class EnhancedEdgeDetector:
    """CD 측정용 강화 edge detector.
    
    Methods:
      - "gradient_subpx": gradient + parabolic subpixel
      - "erf_adaptive":   adaptive window erf fitting
      - "threshold":      threshold crossing (기존과 동일, 보강)
      
    개선점:
      - 서브픽셀 정밀도
      - 적응형 임계값
      - 엄격한 polarity pair 매칭
      - edge별 신뢰도 점수
    """

    def __init__(self,
                 method="erf_adaptive",
                 edge_smooth_sigma=2.0,
                 base_prom_ratio=0.25,
                 threshold_fraction=0.5,
                 min_edge_separation_um=10.0):
        self.method = method
        self.edge_smooth_sigma = edge_smooth_sigma
        self.base_prom_ratio = base_prom_ratio
        self.threshold_fraction = threshold_fraction
        self.min_edge_separation_um = min_edge_separation_um
        self.um_per_pixel = None

    def set_um_per_pixel(self, value):
        self.um_per_pixel = value

    # ────────────────────────────────────────────────────────
    # 메인 detect 함수
    # ────────────────────────────────────────────────────────
    def detect(self, profile, px_per_sample):
        """Edge 검출 메인.
        
        Returns:
            edges:   (N,) 서브픽셀 정확도 위치
            sigmas:  (N,) edge 너비 (없으면 NaN)
            pols:    (N,) +1 (rising) / -1 (falling)
            scores:  (N,) 신뢰도 0~1
        """
        if self.method == "threshold":
            return self._detect_threshold(profile)
        if self.method == "gradient_subpx":
            return self._detect_gradient_subpx(profile, px_per_sample)
        return self._detect_erf_adaptive(profile, px_per_sample)

    # ────────────────────────────────────────────────────────
    # 1) Gradient + subpixel
    # ────────────────────────────────────────────────────────
    def _detect_gradient_subpx(self, profile, px_per_sample):
        smooth = safe_smooth(profile, self.edge_smooth_sigma)
        deriv = np.gradient(smooth)
        abs_d = np.abs(deriv)
        
        if abs_d.max() <= 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        # 최소 간격
        min_dist = self._min_distance(px_per_sample)
        
        # 적응형 임계
        threshold = adaptive_edge_threshold(abs_d, self.base_prom_ratio)
        
        peaks, props = safe_find_peaks(abs_d, height=threshold, distance=min_dist)
        
        edges, sigmas, pols, scores = [], [], [], []
        for pk in peaks:
            # 서브픽셀 보정 (parabolic on abs_deriv)
            delta = parabolic_subpixel(abs_d, pk)
            sub_pos = float(pk) + delta
            
            edges.append(sub_pos)
            sigmas.append(np.nan)
            pols.append(float(np.sign(deriv[pk])))
            
            # 신뢰도: peak 높이 / 주변 노이즈
            local_noise = float(np.median(np.abs(deriv[max(0, pk-20):pk+20])))
            score = min(1.0, abs_d[pk] / max(local_noise * 3.0, 1e-6))
            scores.append(score)
        
        return (np.array(edges, dtype=np.float32),
                np.array(sigmas, dtype=np.float32),
                np.array(pols, dtype=np.float32),
                np.array(scores, dtype=np.float32))

    # ────────────────────────────────────────────────────────
    # 2) ERF + adaptive window (가장 정확)
    # ────────────────────────────────────────────────────────
    def _detect_erf_adaptive(self, profile, px_per_sample):
        if not SCIPY_OK:
            return self._detect_gradient_subpx(profile, px_per_sample)
        
        smooth = safe_smooth(profile, self.edge_smooth_sigma)
        deriv = np.gradient(smooth)
        abs_d = np.abs(deriv)
        
        if abs_d.max() <= 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        min_dist = self._min_distance(px_per_sample)
        threshold = adaptive_edge_threshold(abs_d, self.base_prom_ratio)
        
        peaks, _ = safe_find_peaks(abs_d, height=threshold, distance=min_dist)
        
        if len(peaks) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        # ▶ 개선 1: 윈도우 크기를 인접 peak 간격 기반으로 적응
        edges, sigmas, pols, scores = [], [], [], []
        
        for i, pk in enumerate(peaks):
            # 인접 피크와의 거리로 윈도우 크기 결정
            left_gap = (pk - peaks[i - 1]) if i > 0 else 50
            right_gap = (peaks[i + 1] - pk) if i < len(peaks) - 1 else 50
            # 가장 가까운 피크의 1/3 이내에서 피팅 (겹침 방지)
            window_half = max(8, min(int(min(left_gap, right_gap) // 3), 30))
            
            i0 = max(0, int(pk) - window_half)
            i1 = min(len(profile), int(pk) + window_half + 1)
            if i1 - i0 < 6:
                continue
            
            x = np.arange(i0, i1, dtype=np.float32)
            y = profile[i0:i1].astype(np.float32)
            pol = float(np.sign(deriv[pk]))
            amp = max(1.0, float(y.max() - y.min()) / 2.0)
            p0 = [float(y.mean()), float(pol * amp), float(pk), 3.0]
            
            try:
                # 경계 조건: sigma > 0, x0는 윈도우 안
                bounds = ([-np.inf, -np.inf, i0 - 1, 0.1],
                          [ np.inf,  np.inf, i1 + 1, 50.0])
                popt, pcov = curve_fit(self._erf_model, x, y,
                                       p0=p0, bounds=bounds, maxfev=3000)
                x_edge = float(popt[2])
                sigma_fit = abs(float(popt[3]))
                
                if not (0 <= x_edge < len(profile)):
                    continue
                
                # ▶ 신뢰도: fit residual + sigma 적정성
                y_pred = self._erf_model(x, *popt)
                residual = np.sqrt(np.mean((y - y_pred) ** 2))
                amp_fit = abs(float(popt[1]))
                rmse_ratio = residual / max(amp_fit, 1e-6)
                
                # sigma가 너무 크거나 작으면 신뢰도 낮춤
                sigma_score = 1.0
                if sigma_fit < 0.5 or sigma_fit > 15:
                    sigma_score = 0.3
                elif sigma_fit > 8:
                    sigma_score = 0.7
                
                fit_score = max(0.0, 1.0 - rmse_ratio)
                score = fit_score * sigma_score
                
                edges.append(x_edge)
                sigmas.append(sigma_fit)
                pols.append(float(np.sign(popt[1])))
                scores.append(score)
                
            except Exception:
                # fallback: subpixel gradient
                delta = parabolic_subpixel(abs_d, pk)
                edges.append(float(pk) + delta)
                sigmas.append(np.nan)
                pols.append(pol)
                scores.append(0.5)  # fallback이라 중간 점수
        
        return (np.array(edges, dtype=np.float32),
                np.array(sigmas, dtype=np.float32),
                np.array(pols, dtype=np.float32),
                np.array(scores, dtype=np.float32))

    @staticmethod
    def _erf_model(x, a, b, x0, sigma):
        return a + b * erf((x - x0) / (sigma * np.sqrt(2)))

    # ────────────────────────────────────────────────────────
    # 3) Threshold (보강)
    # ────────────────────────────────────────────────────────
    def _detect_threshold(self, profile):
        smooth = safe_smooth(profile, self.edge_smooth_sigma)
        lo, hi = float(np.percentile(smooth, 10)), float(np.percentile(smooth, 90))
        thr = lo + (hi - lo) * self.threshold_fraction
        
        edges, pols, scores = [], [], []
        for i in range(len(smooth) - 1):
            a, b = smooth[i] - thr, smooth[i + 1] - thr
            if a * b < 0:
                # 선형 보간으로 서브픽셀 위치
                t = abs(a) / (abs(a) + abs(b))
                edges.append(i + t)
                pol = float(np.sign(smooth[i + 1] - smooth[i]))
                pols.append(pol)
                # 신뢰도: 진폭 / 잡음
                local_window = smooth[max(0, i-10):min(len(smooth), i+10)]
                local_std = float(np.std(local_window)) if len(local_window) > 2 else 1.0
                amp = abs(b - a)
                score = min(1.0, amp / max(local_std * 2.0, 1e-6))
                scores.append(score)
        
        edges_arr = np.array(edges, dtype=np.float32)
        return (edges_arr,
                np.full(len(edges_arr), np.nan, dtype=np.float32),
                np.array(pols, dtype=np.float32),
                np.array(scores, dtype=np.float32))

    # ────────────────────────────────────────────────────────
    # 유틸
    # ────────────────────────────────────────────────────────
    def _min_distance(self, px_per_sample):
        if self.um_per_pixel:
            return max(3, int(self.min_edge_separation_um
                              / self.um_per_pixel
                              / max(px_per_sample, 1e-6)))
        return 5

    # ════════════════════════════════════════════════════════
    # 개선점 4: 엄격한 polarity pair 매칭
    # ════════════════════════════════════════════════════════
    def match_pairs(self, edges, pols, scores=None,
                    min_score=0.3):
        """rising → falling 순서로 쌍 매칭.
        
        CD는 (rising edge, falling edge) 또는 (falling, rising) 쌍이어야 함.
        같은 polarity 연속이면 더 신뢰도 높은 쪽만 남김.
        
        Returns:
            list of (edge1_idx, edge2_idx) tuples
            (인덱스가 edges 배열에 대한 것)
        """
        if len(edges) < 2:
            return []
        
        # 신뢰도 필터링
        if scores is not None and len(scores) == len(edges):
            valid_mask = scores >= min_score
        else:
            valid_mask = np.ones(len(edges), dtype=bool)
        
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) < 2:
            return []
        
        # 위치 순으로 정렬
        sorted_idx = valid_idx[np.argsort(edges[valid_idx])]
        
        pairs = []
        i = 0
        while i < len(sorted_idx) - 1:
            idx_a = sorted_idx[i]
            idx_b = sorted_idx[i + 1]
            
            pol_a = pols[idx_a]
            pol_b = pols[idx_b]
            
            # 다른 polarity → 쌍 성립
            if pol_a != pol_b and pol_a != 0 and pol_b != 0:
                pairs.append((idx_a, idx_b))
                i += 2  # 다음 쌍으로
            else:
                # 같은 polarity 연속 → 약한 쪽 버리고 다음으로
                if scores is not None:
                    if scores[idx_a] >= scores[idx_b]:
                        sorted_idx = np.delete(sorted_idx, i + 1)
                    else:
                        sorted_idx = np.delete(sorted_idx, i)
                else:
                    sorted_idx = np.delete(sorted_idx, i + 1)
                # i 그대로 (재시도)
        
        return pairs


# ════════════════════════════════════════════════════════════
# 개선점 5: 통계적 검증 + outlier 제거
# ════════════════════════════════════════════════════════════
def filter_outliers(widths, scores=None,
                    method="mad", threshold=3.0):
    """측정된 width 리스트에서 outlier 제거.
    
    Args:
        widths: width 값 배열
        scores: 각 측정의 신뢰도 (선택)
        method: "mad" (Median Absolute Deviation) or "iqr" or "sigma"
        threshold: MAD/sigma 기준
    
    Returns:
        valid_mask: bool 배열
        stats: dict (mean, median, std, mad)
    """
    widths = np.asarray(widths, dtype=np.float32)
    n = len(widths)
    
    if n == 0:
        return np.array([], dtype=bool), {}
    if n < 3:
        return np.ones(n, dtype=bool), {
            "mean": float(np.mean(widths)),
            "median": float(np.median(widths)),
            "std": float(np.std(widths)),
            "n": n,
            "n_valid": n,
        }
    
    median = float(np.median(widths))
    
    if method == "mad":
        mad = float(np.median(np.abs(widths - median)))
        # 1.4826 = MAD → sigma 환산 (정규분포 가정)
        sigma_est = mad * 1.4826
        if sigma_est < 1e-6:
            valid = np.ones(n, dtype=bool)
        else:
            valid = np.abs(widths - median) <= threshold * sigma_est
    elif method == "iqr":
        q1, q3 = np.percentile(widths, [25, 75])
        iqr = q3 - q1
        valid = (widths >= q1 - 1.5 * iqr) & (widths <= q3 + 1.5 * iqr)
    else:  # sigma
        mean = float(np.mean(widths))
        std = float(np.std(widths))
        if std < 1e-6:
            valid = np.ones(n, dtype=bool)
        else:
            valid = np.abs(widths - mean) <= threshold * std
    
    stats = {
        "mean_raw": float(np.mean(widths)),
        "median_raw": float(np.median(widths)),
        "std_raw": float(np.std(widths)),
        "mean": float(np.mean(widths[valid])) if valid.any() else float("nan"),
        "median": float(np.median(widths[valid])) if valid.any() else float("nan"),
        "std": float(np.std(widths[valid])) if valid.any() else float("nan"),
        "n": n,
        "n_valid": int(valid.sum()),
        "n_outlier": int(n - valid.sum()),
    }
    
    if scores is not None and valid.any():
        scores_arr = np.asarray(scores, dtype=np.float32)
        stats["mean_score"] = float(np.mean(scores_arr[valid]))
    
    return valid, stats


# ════════════════════════════════════════════════════════════
# 간편 호출 함수
# ════════════════════════════════════════════════════════════
def measure_cd_v2(profile, px_per_sample,
                  um_per_pixel=None,
                  method="erf_adaptive",
                  edge_smooth_sigma=2.0,
                  base_prom_ratio=0.25,
                  min_score=0.3):
    """원본 cd.py의 detect_edges() 함수를 강화한 버전.
    
    추가 반환: scores (edge별 신뢰도)
    
    Returns:
        edges, sigmas, pols, scores
    """
    det = EnhancedEdgeDetector(
        method=method,
        edge_smooth_sigma=edge_smooth_sigma,
        base_prom_ratio=base_prom_ratio,
    )
    if um_per_pixel is not None:
        det.set_um_per_pixel(um_per_pixel)
    
    return det.detect(profile, px_per_sample)


def compute_cd_with_pairs(profile, px_per_sample,
                          um_per_pixel,
                          method="erf_adaptive",
                          min_score=0.3,
                          outlier_threshold=3.0):
    """프로필 → CD width 리스트 + 통계 한 번에 처리.
    
    Returns:
        dict:
            widths_um: 각 쌍의 width (µm)
            widths_px: 각 쌍의 width (px)
            valid_mask: outlier 제거 결과
            stats: 통계 dict
            n_edges: 검출된 edge 수
            n_pairs: 매칭된 pair 수
    """
    det = EnhancedEdgeDetector(method=method)
    det.set_um_per_pixel(um_per_pixel)
    
    edges, sigmas, pols, scores = det.detect(profile, px_per_sample)
    
    if len(edges) < 2:
        return {
            "widths_um": [],
            "widths_px": [],
            "valid_mask": np.array([], dtype=bool),
            "stats": {},
            "n_edges": int(len(edges)),
            "n_pairs": 0,
        }
    
    pairs = det.match_pairs(edges, pols, scores, min_score=min_score)
    
    widths_px = []
    pair_scores = []
    for i_a, i_b in pairs:
        w_px = float((edges[i_b] - edges[i_a]) * px_per_sample)
        if w_px > 0:
            widths_px.append(w_px)
            pair_scores.append(min(scores[i_a], scores[i_b]))
    
    widths_um = [w * um_per_pixel for w in widths_px]
    
    valid_mask, stats = filter_outliers(
        widths_um, scores=pair_scores, threshold=outlier_threshold)
    
    return {
        "widths_um": widths_um,
        "widths_px": widths_px,
        "pair_scores": pair_scores,
        "valid_mask": valid_mask,
        "stats": stats,
        "n_edges": int(len(edges)),
        "n_pairs": len(pairs),
        "edges_raw": edges,
        "pols_raw": pols,
        "scores_raw": scores,
    }
