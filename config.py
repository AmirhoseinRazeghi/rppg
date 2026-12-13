"""
Engineering configuration module for the rPPG Vital Signs Workstation (v2.0).

Centralizes all signal processing constants, digital filter specifications,
MediaPipe facial landmark topologies, indoor-calibrated adaptive skin
segmentation thresholds, FPS-invariant Kalman filter parameters, and
transparent 4-component Signal Quality Index (SQI) criteria.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SystemConfig:
    """Immutable engineering parameters for vision, DSP, and validation pipelines."""

    # Project directory paths
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    DATA_DIR: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "data"
    )
    MODELS_DIR: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "models"
    )

    # Uniform resampling & sliding window durations
    TARGET_FS: float = 30.0  # Uniform cubic-spline resampled grid (Hz)
    HR_WINDOW_SEC: float = 12.0  # Rolling buffer length for Heart Rate (seconds)
    RR_WINDOW_SEC: float = 25.0  # Rolling buffer length for Respiratory Rate (seconds)
    MIN_HR_BUFFER_SEC: float = 5.0  # Minimum buffer required for initial HR estimate
    MIN_RR_BUFFER_SEC: float = 12.0  # Minimum buffer required for initial RR estimate

    # Physiological frequency bands & Butterworth digital filter orders
    HR_BAND_HZ: tuple[float, float] = (0.70, 3.50)  # 42 to 210 bpm
    RR_BAND_HZ: tuple[float, float] = (0.15, 0.50)  # 9 to 30 rpm
    HR_FILTER_ORDER: int = 4  # 4th-order zero-phase Butterworth (filtfilt)
    RR_FILTER_ORDER: int = 3  # 3rd-order zero-phase Butterworth (filtfilt)

    # Spectral estimation & POS algorithm parameters
    N_FFT: int = 4096  # Zero-padded FFT length (~0.44 bpm bin resolution at 30 Hz)
    POS_WINDOW_SEC: float = 1.6  # Sub-window length for POS projection (Wang et al., 2017)
    EPSILON: float = 1e-8  # Numerical stability constant

    # MediaPipe Face Mesh (468/478 topology) vascular-rich ROI landmark indices
    ROI_FOREHEAD: tuple[int, ...] = (
        10, 338, 297, 332, 284, 251, 301, 293, 334, 296, 336,
        9, 107, 66, 105, 63, 70, 21, 54, 103, 67, 109,
    )
    ROI_CHEEK_LEFT: tuple[int, ...] = (
        266, 426, 436, 416, 376, 352, 347, 330,
    )
    ROI_CHEEK_RIGHT: tuple[int, ...] = (
        36, 206, 216, 192, 147, 123, 118, 101,
    )

    # Facial reference landmarks for rigid head motion normalization
    NOSE_TIP_INDEX: int = 1
    LEFT_EYE_OUTER_INDEX: int = 263
    RIGHT_EYE_OUTER_INDEX: int = 33

    # Anatomical prior spatial weights across facial regions (modulated by ROI SNR)
    ROI_WEIGHTS: dict[str, float] = field(
        default_factory=lambda: {
            "forehead": 0.40,
            "cheek_left": 0.30,
            "cheek_right": 0.30,
        }
    )

    # Indoor-calibrated adaptive skin segmentation thresholds (YCrCb & HSV)
    # Widened vs. strict daylight ranges to handle indoor LED, warm tungsten,
    # fluorescent light, and consumer camera auto-white-balance shifts cleanly.
    YCRCB_CR_MIN: int = 115
    YCRCB_CR_MAX: int = 185
    YCRCB_CB_MIN: int = 68
    YCRCB_CB_MAX: int = 142
    HSV_V_MIN: int = 25  # Deep shadow lower bound
    HSV_V_MAX: int = 250  # Specular glare upper bound
    HSV_S_MIN: int = 8  # Desaturated highlight lower bound
    MIN_SKIN_PIXELS: int = 45  # Minimum clean skin pixels per ROI
    MIN_SKIN_RATIO_VALID: float = 0.15  # Minimum clean pixel fraction inside ROI
    ROI_TRIM_FRACTION: float = 0.05  # 5% lower/upper luminance trim inside each ROI
    ROI_MAD_OUTLIER_Z: float = 2.8  # Robust MAD chroma/luminance outlier rejection

    # 1D FPS-Invariant Adaptive Scalar Kalman Filter parameters for HR tracking
    KALMAN_PROCESS_VAR: float = 0.35  # Process noise Q (bpm^2 / sec)
    KALMAN_BASE_MEAS_VAR: float = 12.0  # Base measurement variance R0 at SQI=100 (1 Hz eq.)
    KALMAN_INITIAL_ESTIMATE: float = 75.0
    KALMAN_INITIAL_COV: float = 25.0
    MAX_HR_SLEW_BPM_PER_SEC: float = 6.0  # Max physiological slew rate
    KALMAN_INNOVATION_GATE_BPM: float = 18.0  # Soft rejection gate for harmonic spikes

    # Motion artifact & calibrated 4-component Signal Quality Index (SQI) parameters
    MOTION_WARN_THRESHOLD: float = 0.22  # Normalized inter-ocular distances / sec
    MOTION_MAX_THRESHOLD: float = 0.55  # Severe motion artifact threshold
    # 0.15 Hz matches the 12s Hann window main-lobe half-width (~2/T = 0.167 Hz)
    SNR_BANDWIDTH_HZ: float = 0.15
    ROI_AGREEMENT_TOLERANCE_BPM: float = 5.0
    ROI_AGREEMENT_MAX_SPREAD_BPM: float = 22.0

    # Composite SQI weights: SQI = 0.50*S_snr + 0.25*S_roi + 0.15*S_motion + 0.10*S_skin
    SQI_WEIGHT_SNR: float = 0.50
    SQI_WEIGHT_ROI: float = 0.25
    SQI_WEIGHT_MOTION: float = 0.15
    SQI_WEIGHT_SKIN: float = 0.10
    SQI_EMA_ALPHA: float = 0.35  # Smooths frame-to-frame SQI flicker

    # Realistic indoor & consumer-camera SQI classification thresholds
    SQI_VALID_THRESHOLD: float = 55.0
    SQI_NOISY_THRESHOLD: float = 30.0
    SNR_VALID_DB: float = 0.5
    SNR_INVALID_DB: float = -2.5

    # Laboratory test scenario presets for structured experimental reporting
    SCENARIO_PRESETS: tuple[str, ...] = (
        "Normal_Room_Light",
        "Good_Lighting",
        "Poor_Lighting",
        "Limited_Head_Motion",
        "Long_Duration",
    )

    # Video capture defaults
    DEFAULT_CAMERA_INDEX: int = 0
    DEFAULT_FRAME_WIDTH: int = 640
    DEFAULT_FRAME_HEIGHT: int = 480
    DEFAULT_CAMERA_FPS: float = 30.0
    MOBILE_STREAM_TIMEOUT_SEC: float = 5.0
    MOBILE_RECONNECT_INTERVAL_SEC: float = 1.5
    MOBILE_MAX_RECONNECT_ATTEMPTS: int = 20

    # MediaPipe FaceLandmarker model asset reference
    FACE_LANDMARKER_MODEL_FILENAME: str = "face_landmarker.task"
    FACE_LANDMARKER_MODEL_URL: str = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    # Proposal target validation benchmarks
    TARGET_HR_MAE_BPM: float = 2.5
    TARGET_RR_MAE_RPM: float = 1.5

    def to_dict(self) -> dict[str, Any]:
        """Export configuration values as a plain dictionary for logging/serialization."""
        return {
            "TARGET_FS": self.TARGET_FS,
            "HR_WINDOW_SEC": self.HR_WINDOW_SEC,
            "RR_WINDOW_SEC": self.RR_WINDOW_SEC,
            "HR_BAND_HZ": self.HR_BAND_HZ,
            "RR_BAND_HZ": self.RR_BAND_HZ,
            "HR_FILTER_ORDER": self.HR_FILTER_ORDER,
            "RR_FILTER_ORDER": self.RR_FILTER_ORDER,
            "N_FFT": self.N_FFT,
            "POS_WINDOW_SEC": self.POS_WINDOW_SEC,
            "SNR_BANDWIDTH_HZ": self.SNR_BANDWIDTH_HZ,
            "YCRCB_CR_RANGE": (self.YCRCB_CR_MIN, self.YCRCB_CR_MAX),
            "YCRCB_CB_RANGE": (self.YCRCB_CB_MIN, self.YCRCB_CB_MAX),
            "HSV_V_RANGE": (self.HSV_V_MIN, self.HSV_V_MAX),
            "HSV_S_MIN": self.HSV_S_MIN,
            "MIN_SKIN_PIXELS": self.MIN_SKIN_PIXELS,
            "SQI_WEIGHTS": (
                self.SQI_WEIGHT_SNR,
                self.SQI_WEIGHT_ROI,
                self.SQI_WEIGHT_MOTION,
                self.SQI_WEIGHT_SKIN,
            ),
            "SQI_VALID_THRESHOLD": self.SQI_VALID_THRESHOLD,
            "SQI_NOISY_THRESHOLD": self.SQI_NOISY_THRESHOLD,
            "SNR_VALID_DB": self.SNR_VALID_DB,
            "SNR_INVALID_DB": self.SNR_INVALID_DB,
            "TARGET_HR_MAE_BPM": self.TARGET_HR_MAE_BPM,
            "TARGET_RR_MAE_RPM": self.TARGET_RR_MAE_RPM,
        }


CONFIG = SystemConfig()
