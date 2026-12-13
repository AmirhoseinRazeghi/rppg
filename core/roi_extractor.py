"""
Multi-ROI Facial Skin Extraction & Rigid Head Motion Tracking Module (v2.0).

Uses MediaPipe Face Mesh / FaceLandmarker (468/478 3D landmarks) to segment
three vascular-rich facial regions (Forehead, Left Cheek, Right Cheek),
applies indoor-calibrated YCrCb chroma gating, HSV specular/shadow gating,
MAD chroma outlier rejection, and 5% trimmed spatial RGB averaging so the
system operates reliably in everyday indoor room lighting and phone/laptop cameras.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from config import CONFIG


@dataclass
class ROIRegionData:
    """Spatial color and pixel validity metrics for a single facial ROI."""

    name: str
    rgb_mean: np.ndarray  # Shape (3,) float64 in [R, G, B] channel order
    valid_pixel_count: int
    total_pixel_count: int
    valid_ratio: float
    is_valid: bool
    polygon_px: np.ndarray | None = None  # Shape (N, 2) int32 pixel coordinates


@dataclass
class ROIExtractionResult:
    """Complete frame-level computer vision output passed to the DSP engine."""

    face_detected: bool
    timestamp: float
    forehead: ROIRegionData
    cheek_left: ROIRegionData
    cheek_right: ROIRegionData
    fused_rgb: np.ndarray  # Prior-weighted spatial RGB average across valid ROIs
    total_valid_pixels: int
    overall_valid_ratio: float
    motion_velocity: float  # Normalized inter-ocular distances per second
    inter_ocular_px: float
    landmarks_px: np.ndarray | None = None
    status_message: str = "OK"
    metadata: dict[str, float | int | str] = field(default_factory=dict)


def _empty_roi_region(name: str) -> ROIRegionData:
    """Construct an invalid zero-valued ROIRegionData placeholder."""
    return ROIRegionData(
        name=name,
        rgb_mean=np.zeros(3, dtype=np.float64),
        valid_pixel_count=0,
        total_pixel_count=0,
        valid_ratio=0.0,
        is_valid=False,
        polygon_px=None,
    )


class MultiROIExtractor:
    """
    Synchronous multi-region facial skin extractor with automatic compatibility
    between MediaPipe `FaceLandmarker` (Tasks API) and `mp.solutions.face_mesh`.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        auto_download_model: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self._min_det_conf: float = float(min_detection_confidence)
        self._min_trk_conf: float = float(min_tracking_confidence)
        self._model_path: Path = (
            Path(model_path)
            if model_path is not None
            else CONFIG.MODELS_DIR / CONFIG.FACE_LANDMARKER_MODEL_FILENAME
        )

        self._backend_mode: str = "uninitialized"
        self._solutions_mesh: object | None = None
        self._tasks_landmarker: object | None = None

        self._roi_indices: dict[str, np.ndarray] = {
            "forehead": np.array(CONFIG.ROI_FOREHEAD, dtype=np.int32),
            "cheek_left": np.array(CONFIG.ROI_CHEEK_LEFT, dtype=np.int32),
            "cheek_right": np.array(CONFIG.ROI_CHEEK_RIGHT, dtype=np.int32),
        }

        self._prev_nose_xy: np.ndarray | None = None
        self._prev_timestamp: float | None = None
        self._motion_ema: float = 0.0

        self._initialize_backend(auto_download_model=auto_download_model)

    def _initialize_backend(self, auto_download_model: bool) -> None:
        """
        Initialize MediaPipe face landmarker backend.
        """
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self._solutions_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=self._min_det_conf,
                    min_tracking_confidence=self._min_trk_conf,
                )
                self._backend_mode = "solutions_face_mesh"
                return
            except Exception:
                self._solutions_mesh = None

        if not self._model_path.exists() and auto_download_model:
            import tempfile
            candidate_paths = [
                self._model_path,
                Path(tempfile.gettempdir()) / CONFIG.FACE_LANDMARKER_MODEL_FILENAME,
            ]
            last_exc: Exception | None = None
            for cand in candidate_paths:
                try:
                    if cand.exists():
                        self._model_path = cand
                        break
                    cand.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(
                        CONFIG.FACE_LANDMARKER_MODEL_URL,
                        str(cand),
                    )
                    self._model_path = cand
                    break
                except Exception as exc:
                    last_exc = exc
            if not self._model_path.exists():
                raise RuntimeError(
                    f"Failed to acquire FaceLandmarker model: {last_exc}"
                ) from last_exc

        if not self._model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe FaceLandmarker model not found: {self._model_path}"
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        base_options = mp_python.BaseOptions(model_asset_path=str(self._model_path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=self._min_det_conf,
            min_face_presence_confidence=self._min_trk_conf,
            min_tracking_confidence=self._min_trk_conf,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._tasks_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._backend_mode = "tasks_face_landmarker"

    def _detect_landmarks(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        """
        Run facial landmark inference on an RGB frame.

        Returns:
            Pixel coordinate array of shape `(N, 2)` (`int32`) or `None` if no face.
        """
        height, width = frame_rgb.shape[:2]

        if self._backend_mode == "solutions_face_mesh" and self._solutions_mesh is not None:
            results = self._solutions_mesh.process(frame_rgb)
            if not results.multi_face_landmarks:
                return None
            face_lms = results.multi_face_landmarks[0].landmark
            coords = np.empty((len(face_lms), 2), dtype=np.int32)
            for idx, lm in enumerate(face_lms):
                x_px = int(np.clip(round(lm.x * width), 0, width - 1))
                y_px = int(np.clip(round(lm.y * height), 0, height - 1))
                coords[idx, 0] = x_px
                coords[idx, 1] = y_px
            return coords

        if self._backend_mode == "tasks_face_landmarker" and self._tasks_landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            detection = self._tasks_landmarker.detect(mp_image)
            if not detection.face_landmarks:
                return None
            face_lms = detection.face_landmarks[0]
            coords = np.empty((len(face_lms), 2), dtype=np.int32)
            for idx, lm in enumerate(face_lms):
                x_px = int(np.clip(round(lm.x * width), 0, width - 1))
                y_px = int(np.clip(round(lm.y * height), 0, height - 1))
                coords[idx, 0] = x_px
                coords[idx, 1] = y_px
            return coords

        return None

    @staticmethod
    def _compute_trimmed_rgb(selected_bgr: np.ndarray) -> np.ndarray:
        """
        Compute 5%-trimmed spatial mean RGB across selected BGR pixels to
        suppress specular micro-highlights and shadow edge pixels.
        """
        if len(selected_bgr) == 0:
            return np.zeros(3, dtype=np.float64)

        bgr_f = selected_bgr.astype(np.float64)
        if len(bgr_f) >= 20 and CONFIG.ROI_TRIM_FRACTION > 0.0:
            lum = 0.114 * bgr_f[:, 0] + 0.587 * bgr_f[:, 1] + 0.299 * bgr_f[:, 2]
            lo_q = np.percentile(lum, CONFIG.ROI_TRIM_FRACTION * 100.0)
            hi_q = np.percentile(lum, (1.0 - CONFIG.ROI_TRIM_FRACTION) * 100.0)
            keep = (lum >= lo_q) & (lum <= hi_q)
            if np.count_nonzero(keep) >= 10:
                bgr_f = bgr_f[keep]

        mean_bgr = np.mean(bgr_f, axis=0, dtype=np.float64)
        return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64)

    def _extract_single_roi(
        self,
        frame_bgr: np.ndarray,
        landmarks_px: np.ndarray,
        roi_name: str,
        indices: np.ndarray,
    ) -> ROIRegionData:
        """
        Extract spatial mean RGB for one anatomically localized facial polygon using:
        1. Indoor-calibrated YCrCb chroma gating + HSV glare/shadow rejection
        2. Adaptive MAD (Median Absolute Deviation) chroma consistency fallback
           for cool LED / warm tungsten indoor lighting where global skin bounds shift
        3. 5% trimmed spatial mean RGB
        """
        img_h, img_w = frame_bgr.shape[:2]
        if np.max(indices) >= len(landmarks_px):
            return _empty_roi_region(roi_name)

        polygon = landmarks_px[indices].astype(np.int32)

        x, y, w, h = cv2.boundingRect(polygon)
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)

        if x2 <= x1 or y2 <= y1:
            return _empty_roi_region(roi_name)

        crop_bgr = frame_bgr[y1:y2, x1:x2]
        local_poly = polygon - np.array([x1, y1], dtype=np.int32)

        poly_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [local_poly], 255)
        inside_poly = poly_mask > 0
        total_poly_pixels = int(np.count_nonzero(inside_poly))

        if total_poly_pixels == 0:
            return ROIRegionData(
                name=roi_name,
                rgb_mean=np.zeros(3, dtype=np.float64),
                valid_pixel_count=0,
                total_pixel_count=0,
                valid_ratio=0.0,
                is_valid=False,
                polygon_px=polygon,
            )

        crop_ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)
        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        cr = crop_ycrcb[:, :, 1].astype(np.float32)
        cb = crop_ycrcb[:, :, 2].astype(np.float32)
        sat = crop_hsv[:, :, 1]
        val = crop_hsv[:, :, 2]

        # 1. Indoor-calibrated skin chroma & non-glare/non-shadow gate
        skin_gate = (
            (cr >= CONFIG.YCRCB_CR_MIN)
            & (cr <= CONFIG.YCRCB_CR_MAX)
            & (cb >= CONFIG.YCRCB_CB_MIN)
            & (cb <= CONFIG.YCRCB_CB_MAX)
        )
        exposure_gate = (
            (val >= CONFIG.HSV_V_MIN)
            & (val <= CONFIG.HSV_V_MAX)
            & (sat >= CONFIG.HSV_S_MIN)
        )
        primary_mask = inside_poly & skin_gate & exposure_gate
        valid_pixels = int(np.count_nonzero(primary_mask))

        # 2. Adaptive MAD in-polygon fallback: since MediaPipe landmarks already
        # localize anatomical skin regions (forehead/cheeks), if cool LED or AWB
        # shifts Cr/Cb slightly outside fixed bounds, reject only local chroma
        # outliers (hair/glasses/glare) via Median Absolute Deviation.
        if valid_pixels < CONFIG.MIN_SKIN_PIXELS and total_poly_pixels >= CONFIG.MIN_SKIN_PIXELS:
            cr_poly = cr[inside_poly]
            cb_poly = cb[inside_poly]
            cr_med = float(np.median(cr_poly))
            cb_med = float(np.median(cb_poly))
            cr_mad = max(float(np.median(np.abs(cr_poly - cr_med))) * 1.4826, 4.5)
            cb_mad = max(float(np.median(np.abs(cb_poly - cb_med))) * 1.4826, 4.5)

            adaptive_mask = (
                inside_poly
                & (val >= CONFIG.HSV_V_MIN)
                & (val <= CONFIG.HSV_V_MAX)
                & (np.abs(cr - cr_med) <= CONFIG.ROI_MAD_OUTLIER_Z * cr_mad)
                & (np.abs(cb - cb_med) <= CONFIG.ROI_MAD_OUTLIER_Z * cb_mad)
            )
            adaptive_count = int(np.count_nonzero(adaptive_mask))
            if adaptive_count > valid_pixels:
                primary_mask = adaptive_mask
                valid_pixels = adaptive_count

        valid_ratio = float(valid_pixels / max(total_poly_pixels, 1))

        if valid_pixels >= CONFIG.MIN_SKIN_PIXELS and valid_ratio >= CONFIG.MIN_SKIN_RATIO_VALID:
            mean_rgb = self._compute_trimmed_rgb(crop_bgr[primary_mask])
            is_valid = True
        elif valid_pixels > 0:
            mean_rgb = self._compute_trimmed_rgb(crop_bgr[primary_mask])
            is_valid = valid_pixels >= max(25, CONFIG.MIN_SKIN_PIXELS // 2)
        else:
            mean_rgb = self._compute_trimmed_rgb(crop_bgr[inside_poly])
            is_valid = False

        return ROIRegionData(
            name=roi_name,
            rgb_mean=mean_rgb,
            valid_pixel_count=valid_pixels,
            total_pixel_count=total_poly_pixels,
            valid_ratio=valid_ratio,
            is_valid=is_valid,
            polygon_px=polygon,
        )

    def _compute_motion_velocity(
        self,
        landmarks_px: np.ndarray,
        timestamp: float,
    ) -> tuple[float, float]:
        """
        Compute normalized rigid head velocity in inter-ocular distances per second.
        """
        left_eye = landmarks_px[CONFIG.LEFT_EYE_OUTER_INDEX].astype(np.float64)
        right_eye = landmarks_px[CONFIG.RIGHT_EYE_OUTER_INDEX].astype(np.float64)
        nose_xy = landmarks_px[CONFIG.NOSE_TIP_INDEX].astype(np.float64)

        inter_ocular_px = float(np.linalg.norm(left_eye - right_eye))
        inter_ocular_px = max(inter_ocular_px, 1.0)

        inst_velocity = 0.0
        if self._prev_nose_xy is not None and self._prev_timestamp is not None:
            dt = timestamp - self._prev_timestamp
            if dt > 1e-4:
                disp_px = float(np.linalg.norm(nose_xy - self._prev_nose_xy))
                inst_velocity = (disp_px / inter_ocular_px) / dt

        self._prev_nose_xy = nose_xy
        self._prev_timestamp = timestamp

        self._motion_ema = 0.70 * self._motion_ema + 0.30 * inst_velocity
        return self._motion_ema, inter_ocular_px

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
    ) -> ROIExtractionResult:
        """
        Detect facial landmarks, extract all three skin ROIs, compute weighted
        spatial RGB average, and evaluate rigid head motion.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return self._build_no_face_result(timestamp, "EMPTY FRAME")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks_px = self._detect_landmarks(frame_rgb)

        if landmarks_px is None:
            self._prev_nose_xy = None
            self._prev_timestamp = None
            self._motion_ema = 0.0
            return self._build_no_face_result(timestamp, "NO FACE DETECTED")

        forehead = self._extract_single_roi(
            frame_bgr, landmarks_px, "forehead", self._roi_indices["forehead"]
        )
        cheek_left = self._extract_single_roi(
            frame_bgr, landmarks_px, "cheek_left", self._roi_indices["cheek_left"]
        )
        cheek_right = self._extract_single_roi(
            frame_bgr, landmarks_px, "cheek_right", self._roi_indices["cheek_right"]
        )

        regions = {
            "forehead": forehead,
            "cheek_left": cheek_left,
            "cheek_right": cheek_right,
        }

        weighted_sum = np.zeros(3, dtype=np.float64)
        total_weight = 0.0
        for key, reg in regions.items():
            if reg.is_valid:
                w = CONFIG.ROI_WEIGHTS[key]
                weighted_sum += w * reg.rgb_mean
                total_weight += w

        if total_weight > 0.0:
            fused_rgb = weighted_sum / total_weight
        else:
            pix_sum = sum(r.valid_pixel_count for r in regions.values())
            if pix_sum > 0:
                fused_rgb = sum(
                    (r.valid_pixel_count / pix_sum) * r.rgb_mean
                    for r in regions.values()
                )
            else:
                fused_rgb = np.mean(
                    [r.rgb_mean for r in regions.values()], axis=0
                )

        total_valid_pixels = sum(r.valid_pixel_count for r in regions.values())
        total_area_pixels = sum(r.total_pixel_count for r in regions.values())
        overall_valid_ratio = float(
            total_valid_pixels / max(total_area_pixels, 1)
        )

        motion_velocity, inter_ocular_px = self._compute_motion_velocity(
            landmarks_px, timestamp
        )

        active_rois = sum(1 for r in regions.values() if r.is_valid)
        if active_rois == 0:
            status_msg = "LOW SKIN PIXELS / POOR LIGHTING"
        elif motion_velocity > CONFIG.MOTION_MAX_THRESHOLD:
            status_msg = "EXCESSIVE HEAD MOTION"
        else:
            status_msg = f"TRACKING ({active_rois}/3 ROIs)"

        return ROIExtractionResult(
            face_detected=True,
            timestamp=timestamp,
            forehead=forehead,
            cheek_left=cheek_left,
            cheek_right=cheek_right,
            fused_rgb=fused_rgb,
            total_valid_pixels=total_valid_pixels,
            overall_valid_ratio=overall_valid_ratio,
            motion_velocity=motion_velocity,
            inter_ocular_px=inter_ocular_px,
            landmarks_px=landmarks_px,
            status_message=status_msg,
            metadata={
                "backend": self._backend_mode,
                "active_rois": active_rois,
            },
        )

    def _build_no_face_result(
        self, timestamp: float, status_message: str
    ) -> ROIExtractionResult:
        """Return a clean zeroed extraction result when no face is present."""
        return ROIExtractionResult(
            face_detected=False,
            timestamp=timestamp,
            forehead=_empty_roi_region("forehead"),
            cheek_left=_empty_roi_region("cheek_left"),
            cheek_right=_empty_roi_region("cheek_right"),
            fused_rgb=np.zeros(3, dtype=np.float64),
            total_valid_pixels=0,
            overall_valid_ratio=0.0,
            motion_velocity=0.0,
            inter_ocular_px=0.0,
            landmarks_px=None,
            status_message=status_message,
            metadata={"backend": self._backend_mode, "active_rois": 0},
        )

    def render_overlay(
        self,
        frame_bgr: np.ndarray,
        result: ROIExtractionResult,
        sqi_status: str = "VALID",
        draw_mesh_points: bool = True,
    ) -> np.ndarray:
        """
        Render facial landmark mesh, color-coded ROI polygons, and telemetry HUD
        onto a copy of the input BGR frame.
        """
        canvas = frame_bgr.copy()
        img_h, img_w = canvas.shape[:2]

        palette = {
            "VALID": (80, 220, 100),      # Emerald green
            "NOISY": (0, 200, 255),       # Amber yellow
            "INVALID": (60, 70, 240),     # Crimson red
        }
        primary_color = palette.get(sqi_status.upper(), (80, 220, 100))

        if not result.face_detected:
            cv2.rectangle(canvas, (10, 10), (min(img_w - 10, 360), 52), (20, 20, 30), -1)
            cv2.rectangle(canvas, (10, 10), (min(img_w - 10, 360), 52), (60, 70, 240), 2)
            cv2.putText(
                canvas,
                f"STATUS: {result.status_message}",
                (20, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (80, 90, 255),
                2,
                cv2.LINE_AA,
            )
            return canvas

        if draw_mesh_points and result.landmarks_px is not None:
            for pt in result.landmarks_px[::3]:
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), 1, (190, 210, 200), -1, cv2.LINE_AA)

        overlay = canvas.copy()
        for roi in (result.forehead, result.cheek_left, result.cheek_right):
            if roi.polygon_px is not None and len(roi.polygon_px) >= 3:
                roi_color = primary_color if roi.is_valid else (60, 70, 240)
                cv2.fillPoly(overlay, [roi.polygon_px], roi_color)
                cv2.polylines(
                    canvas,
                    [roi.polygon_px],
                    isClosed=True,
                    color=roi_color,
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )

        cv2.addWeighted(overlay, 0.24, canvas, 0.76, 0.0, canvas)

        hud_w = min(img_w - 20, 370)
        hud_h = 84
        cv2.rectangle(canvas, (10, 10), (10 + hud_w, 10 + hud_h), (18, 22, 28), -1)
        cv2.rectangle(canvas, (10, 10), (10 + hud_w, 10 + hud_h), primary_color, 1)

        skin_pct = result.overall_valid_ratio * 100.0
        cv2.putText(
            canvas,
            f"ROI: {result.status_message}",
            (20, 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            primary_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Valid Skin: {result.total_valid_pixels} px ({skin_pct:.1f}%)",
            (20, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        motion_color = (
            (80, 90, 255)
            if result.motion_velocity > CONFIG.MOTION_WARN_THRESHOLD
            else (180, 220, 190)
        )
        cv2.putText(
            canvas,
            f"Head Motion: {result.motion_velocity:.3f} IOD/s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            motion_color,
            1,
            cv2.LINE_AA,
        )

        return canvas

    def reset_tracking(self) -> None:
        """Reset motion history when switching cameras or starting a new session."""
        self._prev_nose_xy = None
        self._prev_timestamp = None
        self._motion_ema = 0.0

    def close(self) -> None:
        """Release MediaPipe runtime resources cleanly."""
        if self._solutions_mesh is not None:
            try:
                self._solutions_mesh.close()
            except Exception:
                pass
            self._solutions_mesh = None

        if self._tasks_landmarker is not None:
            try:
                self._tasks_landmarker.close()
            except Exception:
                pass
            self._tasks_landmarker = None
