"""
Physiological Digital Signal Processing (DSP) Engine for Contactless rPPG (v2.0).

Implements:
- Multi-region sliding ring buffers with strict monotonic timestamp sanitization
- Uniform cubic-spline resampling at TARGET_FS (30.0 Hz)
- Independent per-ROI BVP waveform & FFT spectral estimation (`forehead`,
  `cheek_left`, `cheek_right`) + Adaptive SNR-Weighted Multi-ROI Fusion
- Dual reference rPPG pulse extraction algorithms:
  1. POS (Plane-Orthogonal-to-Skin, Wang et al., IEEE TBME 2017)
  2. CHROM (Chrominance-Based, De Haan & Jeanne, IEEE TBME 2013)
- Zero-phase Butterworth bandpass filtering (`filtfilt`), Hann-windowed 4096-pt FFT,
  parabolic sub-bin peak interpolation, and FPS-invariant 1D adaptive Kalman tracking
- Independent and fused Respiratory Rate (RR) estimation via RIIV & Hilbert RIAV
- Transparent 4-component Signal Quality Index (SQI) with explicit 3-tier
  acceptance/damping/hold decision policy
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, detrend, filtfilt, hilbert

from config import CONFIG
from core.roi_extractor import ROIExtractionResult

AlgorithmType = Literal["POS", "CHROM"]


@dataclass
class DSPResult:
    """Complete physiological DSP telemetry emitted on each processed frame."""

    timestamp: float
    algorithm: str
    buffer_duration_sec: float
    hr_ready: bool
    rr_ready: bool

    # Heart Rate estimates (Raw FFT vs. Adaptive Kalman)
    hr_raw_bpm: float
    hr_kalman_bpm: float

    # Respiratory Rate estimates (Standalone RIIV, Standalone RIAV, Fused, Smoothed)
    rr_bpm: float
    rr_raw_bpm: float = 0.0
    rr_riiv_bpm: float = 0.0
    rr_riav_bpm: float = 0.0
    rr_fused_bpm: float = 0.0

    # Signal quality & artifact diagnostics
    snr_db: float = -20.0
    sqi: float = 0.0
    sqi_status: str = "INVALID"  # "VALID" | "NOISY" | "INVALID"
    decision_policy: str = "HOLD_PRIOR"  # "ACCEPT_NORMAL" | "DAMPED_UPDATE" | "HOLD_PRIOR"
    sqi_components: dict[str, float] = field(default_factory=dict)

    # Multi-ROI spatial breakdown
    roi_agreement_bpm: float = 0.0
    roi_hrs: dict[str, float] = field(default_factory=dict)
    roi_snrs: dict[str, float] = field(default_factory=dict)
    roi_weights: dict[str, float] = field(default_factory=dict)
    roi_bvp_signals: dict[str, np.ndarray] = field(default_factory=dict)
    roi_fft_powers: dict[str, np.ndarray] = field(default_factory=dict)

    motion_velocity: float = 0.0
    valid_skin_ratio: float = 0.0

    # Waveforms and spectra for real-time oscilloscope & offline analysis
    time_axis: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    raw_rppg_signal: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    filtered_bvp_signal: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    resp_time_axis: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    resp_signal: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    riiv_signal: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    riav_signal: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    fft_freqs_hz: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    fft_power: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    resp_freqs_hz: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    riiv_psd: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    riav_psd: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    resp_fused_psd: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    dominant_freq_hz: float = 0.0
    resp_dominant_freq_hz: float = 0.0

    status_message: str = "INITIALIZING"
    metadata: dict[str, float | int | str] = field(default_factory=dict)


class _SampleRingBuffer:
    """
    Time-bounded sliding ring buffer for `(timestamp, R, G, B, is_valid)` tuples.
    Automatically rejects duplicate timestamps and resets if a large temporal
    discontinuity occurs (e.g., stream pause or camera switch).
    """

    def __init__(self, max_duration_sec: float, max_gap_sec: float = 1.5) -> None:
        self._max_duration: float = float(max_duration_sec)
        self._max_gap: float = float(max_gap_sec)
        self._timestamps: deque[float] = deque()
        self._rgb: deque[np.ndarray] = deque()
        self._valid: deque[bool] = deque()

    def clear(self) -> None:
        """Remove all stored samples from the ring buffer."""
        self._timestamps.clear()
        self._rgb.clear()
        self._valid.clear()

    def append(self, timestamp: float, rgb: np.ndarray, is_valid: bool) -> None:
        """Append a new color sample and prune entries older than `max_duration`."""
        if self._timestamps:
            last_ts = self._timestamps[-1]
            dt = timestamp - last_ts
            if dt <= 1e-5:
                return
            if dt > self._max_gap:
                self.clear()

        self._timestamps.append(float(timestamp))
        self._rgb.append(np.asarray(rgb, dtype=np.float64).copy())
        self._valid.append(bool(is_valid))

        cutoff = timestamp - self._max_duration
        while len(self._timestamps) > 2 and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._rgb.popleft()
            self._valid.popleft()

    def get_duration(self) -> float:
        """Return current spanned duration in seconds."""
        if len(self._timestamps) < 2:
            return 0.0
        return float(self._timestamps[-1] - self._timestamps[0])

    def get_window(
        self, window_sec: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Retrieve arrays `(timestamps, rgb_matrix, valid_flags)` spanning the last
        `window_sec` seconds.
        """
        if len(self._timestamps) < 2:
            return (
                np.empty(0, dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=bool),
            )

        ts_arr = np.fromiter(self._timestamps, dtype=np.float64, count=len(self._timestamps))
        rgb_arr = np.vstack(self._rgb)
        val_arr = np.fromiter(self._valid, dtype=bool, count=len(self._valid))

        start_ts = ts_arr[-1] - window_sec
        idx = int(np.searchsorted(ts_arr, start_ts, side="left"))
        return ts_arr[idx:], rgb_arr[idx:], val_arr[idx:]


class AdaptiveKalmanTracker:
    """
    1D FPS-invariant adaptive scalar Kalman filter for Heart Rate trajectory tracking.

    State model:
        x_{k|k-1} = x_{k-1|k-1}
        P_{k|k-1} = P_{k-1|k-1} + Q * dt

    Measurement noise scaling:
        R_k = (R_0 / sqi_norm^2) * max(1.0, (1 / dt) / 2.0)

    Normalization by update rate ensures identical damping behavior whether the
    camera streams at 30 Hz, 60 Hz, or offline 2 Hz validation steps.
    """

    def __init__(
        self,
        process_var: float = CONFIG.KALMAN_PROCESS_VAR,
        base_meas_var: float = CONFIG.KALMAN_BASE_MEAS_VAR,
        initial_estimate: float = CONFIG.KALMAN_INITIAL_ESTIMATE,
        initial_cov: float = CONFIG.KALMAN_INITIAL_COV,
        max_slew_bpm_per_sec: float = CONFIG.MAX_HR_SLEW_BPM_PER_SEC,
        innovation_gate_bpm: float = CONFIG.KALMAN_INNOVATION_GATE_BPM,
    ) -> None:
        self._q: float = float(process_var)
        self._r_base: float = float(base_meas_var)
        self._initial_est: float = float(initial_estimate)
        self._initial_cov: float = float(initial_cov)
        self._max_slew: float = float(max_slew_bpm_per_sec)
        self._innovation_gate: float = float(innovation_gate_bpm)

        self._x: float = self._initial_est
        self._p: float = self._initial_cov
        self._initialized: bool = False
        self._last_ts: float | None = None

    def reset(self) -> None:
        """Reset filter state to uninitialized prior."""
        self._x = self._initial_est
        self._p = self._initial_cov
        self._initialized = False
        self._last_ts = None

    def update(self, measurement_bpm: float, sqi: float, timestamp: float) -> float:
        """
        Perform predict-update cycle given raw HR measurement and current SQI.
        """
        if not np.isfinite(measurement_bpm) or measurement_bpm <= 0.0:
            return self._x if self._initialized else 0.0

        if not self._initialized:
            if sqi >= CONFIG.SQI_NOISY_THRESHOLD:
                self._x = float(measurement_bpm)
                self._p = self._initial_cov
                self._initialized = True
                self._last_ts = timestamp
                return self._x
            return float(measurement_bpm)

        dt = (
            max(0.01, min(2.0, timestamp - self._last_ts))
            if self._last_ts is not None
            else (1.0 / CONFIG.TARGET_FS)
        )
        self._last_ts = timestamp

        p_pred = self._p + self._q * dt

        # Policy: HOLD_PRIOR when SQI is below NOISY threshold
        if sqi < CONFIG.SQI_NOISY_THRESHOLD:
            self._p = min(p_pred, 80.0)
            return self._x

        sqi_norm = max(sqi / 100.0, 0.15)
        fps_scale = max(1.0, (1.0 / dt) / 2.0)
        r_meas = (self._r_base / (sqi_norm ** 2)) * fps_scale

        raw_innov = float(measurement_bpm - self._x)
        # Soft-reject sudden harmonic jumps (e.g. 2x HR spike) when SQI is moderate
        if abs(raw_innov) > self._innovation_gate and sqi < CONFIG.SQI_VALID_THRESHOLD:
            r_meas *= 6.0

        max_step = max(self._max_slew * dt, 1.5)
        innovation = float(np.clip(raw_innov, -max_step, max_step))

        kalman_gain = p_pred / (p_pred + r_meas)
        self._x = self._x + kalman_gain * innovation
        self._p = (1.0 - kalman_gain) * p_pred
        return float(self._x)


class DSPEngine:
    """
    Real-time physiological signal processing engine converting facial multi-ROI
    RGB traces into Heart Rate (HR), Respiratory Rate (RR), spectral PSD, and SQI.
    """

    def __init__(
        self,
        target_fs: float = CONFIG.TARGET_FS,
        algorithm: AlgorithmType = "POS",
    ) -> None:
        self._fs: float = float(target_fs)
        self._algorithm: AlgorithmType = (
            algorithm if algorithm in ("POS", "CHROM") else "POS"
        )

        buffer_cap = max(CONFIG.HR_WINDOW_SEC, CONFIG.RR_WINDOW_SEC) + 2.0
        self._buffers: dict[str, _SampleRingBuffer] = {
            "fused": _SampleRingBuffer(max_duration_sec=buffer_cap),
            "forehead": _SampleRingBuffer(max_duration_sec=buffer_cap),
            "cheek_left": _SampleRingBuffer(max_duration_sec=buffer_cap),
            "cheek_right": _SampleRingBuffer(max_duration_sec=buffer_cap),
        }

        self._b_hr, self._a_hr = butter(
            CONFIG.HR_FILTER_ORDER,
            CONFIG.HR_BAND_HZ,
            btype="bandpass",
            fs=self._fs,
        )
        self._b_rr, self._a_rr = butter(
            CONFIG.RR_FILTER_ORDER,
            CONFIG.RR_BAND_HZ,
            btype="bandpass",
            fs=self._fs,
        )

        self._hr_kalman = AdaptiveKalmanTracker()
        self._rr_ema: float = 0.0
        self._sqi_ema: float | None = None
        self._last_valid_hr: float = 0.0
        self._last_valid_rr: float = 0.0

    def set_algorithm(self, algorithm: str) -> None:
        """Switch active rPPG extraction algorithm (`POS` or `CHROM`) live."""
        upper = algorithm.strip().upper()
        if upper in ("POS", "CHROM"):
            self._algorithm = upper  # type: ignore[assignment]

    def get_algorithm(self) -> str:
        """Return currently selected rPPG extraction algorithm."""
        return self._algorithm

    def reset(self) -> None:
        """Clear all ring buffers and reset filter states."""
        for buf in self._buffers.values():
            buf.clear()
        self._hr_kalman.reset()
        self._rr_ema = 0.0
        self._sqi_ema = None
        self._last_valid_hr = 0.0
        self._last_valid_rr = 0.0

    def _resample_uniform(
        self,
        timestamps: np.ndarray,
        rgb: np.ndarray,
        min_samples: int = 16,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Resample irregularly sampled RGB traces onto a strictly uniform grid
        at `self._fs` using natural cubic spline interpolation.
        """
        if len(timestamps) < min_samples:
            return None

        duration = float(timestamps[-1] - timestamps[0])
        if duration <= 0.5:
            return None

        num_uniform = int(np.floor(duration * self._fs)) + 1
        if num_uniform < min_samples:
            return None

        t_uniform = timestamps[0] + np.arange(num_uniform, dtype=np.float64) / self._fs
        t_uniform = t_uniform[t_uniform <= timestamps[-1]]
        if len(t_uniform) < min_samples:
            return None

        cs = CubicSpline(timestamps, rgb, axis=0, bc_type="natural")
        rgb_uniform = cs(t_uniform)
        return t_uniform, rgb_uniform

    def _zero_phase_bandpass(
        self,
        signal_1d: np.ndarray,
        b: np.ndarray,
        a: np.ndarray,
    ) -> np.ndarray:
        """Apply zero-phase forward-backward IIR filtering with padlen safety."""
        padlen = 3 * max(len(a), len(b))
        if len(signal_1d) <= padlen:
            return detrend(signal_1d, type="linear")
        detrended = detrend(signal_1d, type="linear")
        return filtfilt(b, a, detrended)

    def extract_pos_signal(self, rgb_uniform: np.ndarray) -> np.ndarray:
        """
        Plane-Orthogonal-to-Skin (POS) algorithm (Wang et al., IEEE TBME 2017).
        """
        n_samples = rgb_uniform.shape[0]
        win_len = max(int(round(CONFIG.POS_WINDOW_SEC * self._fs)), 8)

        if n_samples < win_len:
            mu = np.mean(rgb_uniform, axis=0)
            mu = np.where(np.abs(mu) < CONFIG.EPSILON, 1.0, mu)
            c_norm = (rgb_uniform / mu) - 1.0
            s1 = c_norm[:, 1] - c_norm[:, 2]
            s2 = -2.0 * c_norm[:, 0] + c_norm[:, 1] + c_norm[:, 2]
            alpha = np.std(s1) / (np.std(s2) + CONFIG.EPSILON)
            h = s1 + alpha * s2
            return (h - np.mean(h)) / (np.std(h) + CONFIG.EPSILON)

        proj_mat = np.array(
            [[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]],
            dtype=np.float64,
        )
        pulse_accum = np.zeros(n_samples, dtype=np.float64)

        for start in range(0, n_samples - win_len + 1):
            segment = rgb_uniform[start : start + win_len]
            mu = np.mean(segment, axis=0)
            mu = np.where(np.abs(mu) < CONFIG.EPSILON, 1.0, mu)

            c_norm = (segment / mu) - 1.0
            s_proj = c_norm @ proj_mat.T
            s1 = s_proj[:, 0]
            s2 = s_proj[:, 1]

            alpha = np.std(s1) / (np.std(s2) + CONFIG.EPSILON)
            h = s1 + alpha * s2
            h_std = np.std(h)
            if h_std > CONFIG.EPSILON:
                h_norm = (h - np.mean(h)) / h_std
                pulse_accum[start : start + win_len] += h_norm

        total_std = np.std(pulse_accum)
        if total_std > CONFIG.EPSILON:
            pulse_accum = (pulse_accum - np.mean(pulse_accum)) / total_std
        return pulse_accum

    def extract_chrom_signal(
        self, rgb_uniform: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Chrominance-Based (CHROM) algorithm (De Haan & Jeanne, IEEE TBME 2013).
        """
        mu = np.mean(rgb_uniform, axis=0)
        mu = np.where(np.abs(mu) < CONFIG.EPSILON, 1.0, mu)

        r_n = rgb_uniform[:, 0] / mu[0]
        g_n = rgb_uniform[:, 1] / mu[1]
        b_n = rgb_uniform[:, 2] / mu[2]

        x_s = 3.0 * r_n - 2.0 * g_n
        y_s = 1.5 * r_n + g_n - 1.5 * b_n

        x_f = self._zero_phase_bandpass(x_s, self._b_hr, self._a_hr)
        y_f = self._zero_phase_bandpass(y_s, self._b_hr, self._a_hr)

        alpha = np.std(x_f) / (np.std(y_f) + CONFIG.EPSILON)
        raw_chrom = detrend(x_s - alpha * y_s, type="linear")
        filt_chrom = x_f - alpha * y_f

        raw_std = np.std(raw_chrom)
        if raw_std > CONFIG.EPSILON:
            raw_chrom = (raw_chrom - np.mean(raw_chrom)) / raw_std

        filt_std = np.std(filt_chrom)
        if filt_std > CONFIG.EPSILON:
            filt_chrom = (filt_chrom - np.mean(filt_chrom)) / filt_std

        return raw_chrom, filt_chrom

    def _compute_pulse_waveforms(
        self, rgb_uniform: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract raw and zero-phase cardiac-bandpass-filtered BVP waveforms
        using the active algorithm (`POS` or `CHROM`).
        """
        if self._algorithm == "CHROM":
            return self.extract_chrom_signal(rgb_uniform)

        raw_pos = self.extract_pos_signal(rgb_uniform)
        raw_detrended = detrend(raw_pos, type="linear")
        raw_std = np.std(raw_detrended)
        if raw_std > CONFIG.EPSILON:
            raw_detrended = (raw_detrended - np.mean(raw_detrended)) / raw_std

        filt_pos = self._zero_phase_bandpass(raw_pos, self._b_hr, self._a_hr)
        filt_std = np.std(filt_pos)
        if filt_std > CONFIG.EPSILON:
            filt_pos = (filt_pos - np.mean(filt_pos)) / filt_std

        return raw_detrended, filt_pos

    def _parabolic_peak_interpolation(
        self, psd: np.ndarray, peak_idx: int
    ) -> float:
        """
        Refine discrete FFT bin index using quadratic (parabolic) interpolation
        for sub-bin frequency precision.
        """
        if peak_idx <= 0 or peak_idx >= len(psd) - 1:
            return float(peak_idx)

        y_prev = float(psd[peak_idx - 1])
        y_curr = float(psd[peak_idx])
        y_next = float(psd[peak_idx + 1])

        denom = y_prev - 2.0 * y_curr + y_next
        if abs(denom) < CONFIG.EPSILON:
            return float(peak_idx)

        delta = 0.5 * (y_prev - y_next) / denom
        delta = float(np.clip(delta, -0.5, 0.5))
        return float(peak_idx) + delta

    def _estimate_hr_and_snr(
        self, bvp_signal: np.ndarray
    ) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        """
        Estimate Heart Rate (bpm) and Spectral SNR (dB) from filtered BVP signal.
        """
        n_samples = len(bvp_signal)
        windowed = bvp_signal * np.hanning(n_samples)
        spectrum = np.fft.rfft(windowed, n=CONFIG.N_FFT)
        psd = np.abs(spectrum) ** 2
        freqs = np.fft.rfftfreq(CONFIG.N_FFT, d=1.0 / self._fs)

        plot_mask = freqs <= 4.5
        freqs_plot = freqs[plot_mask]
        psd_plot = psd[plot_mask].copy()
        max_plot = float(np.max(psd_plot)) if len(psd_plot) > 0 else 0.0
        if max_plot > CONFIG.EPSILON:
            psd_plot = psd_plot / max_plot

        low_hz, high_hz = CONFIG.HR_BAND_HZ
        band_indices = np.where((freqs >= low_hz) & (freqs <= high_hz))[0]
        if len(band_indices) == 0:
            return 0.0, 0.0, -20.0, freqs_plot, psd_plot

        local_peak = int(np.argmax(psd[band_indices]))
        peak_idx = int(band_indices[local_peak])
        refined_idx = self._parabolic_peak_interpolation(psd, peak_idx)
        dominant_freq_hz = refined_idx * (self._fs / CONFIG.N_FFT)
        hr_bpm = 60.0 * dominant_freq_hz

        in_band_mask = (freqs >= low_hz) & (freqs <= high_hz)
        bw = CONFIG.SNR_BANDWIDTH_HZ
        sig_mask = in_band_mask & (
            (np.abs(freqs - dominant_freq_hz) <= bw)
            | (np.abs(freqs - 2.0 * dominant_freq_hz) <= bw)
        )
        noise_mask = in_band_mask & (~sig_mask)

        sig_power = float(np.sum(psd[sig_mask]))
        noise_power = float(np.sum(psd[noise_mask]))
        snr_db = 10.0 * np.log10((sig_power + CONFIG.EPSILON) / (noise_power + CONFIG.EPSILON))
        snr_db = float(np.clip(snr_db, -25.0, 30.0))

        return float(hr_bpm), float(dominant_freq_hz), snr_db, freqs_plot, psd_plot

    def _estimate_rr_dual_modulation(
        self,
        t_rr: np.ndarray,
        rgb_rr: np.ndarray,
    ) -> tuple[
        float,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Estimate Respiratory Rate (rpm) independently from RIIV, independently
        from Hilbert RIAV, and via cross-spectral geometric fusion (RIIV + RIAV).

        Returns:
            `(rr_fused_bpm, rr_riiv_bpm, rr_riav_bpm, dom_rr_hz,
              t_rel, resp_wave, riiv_filt, riav_filt,
              resp_freqs_plot, riiv_psd_plot, riav_psd_plot, fused_psd_plot)`
        """
        t_rel = t_rr - t_rr[-1]
        n_samples = len(t_rr)
        padlen = 3 * max(len(self._a_rr), len(self._b_rr))
        empty_f = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        empty_p = np.zeros(64, dtype=np.float64)

        if n_samples <= padlen:
            zeros = np.zeros(n_samples, dtype=np.float64)
            return (
                0.0, 0.0, 0.0, 0.0,
                t_rel, zeros, zeros.copy(), zeros.copy(),
                empty_f, empty_p, empty_p.copy(), empty_p.copy(),
            )

        # 1. RIIV (Respiratory-Induced Intensity Variation): baseline green modulation
        g_mean = max(float(np.mean(rgb_rr[:, 1])), CONFIG.EPSILON)
        riiv_raw = -(rgb_rr[:, 1] / g_mean - 1.0)
        riiv_filt = self._zero_phase_bandpass(riiv_raw, self._b_rr, self._a_rr)
        riiv_std = np.std(riiv_filt)
        if riiv_std > CONFIG.EPSILON:
            riiv_filt = (riiv_filt - np.mean(riiv_filt)) / riiv_std

        # 2. RIAV (Respiratory-Induced Amplitude Variation): Hilbert pulse envelope
        _, bvp_long = self._compute_pulse_waveforms(rgb_rr)
        analytic_bvp = hilbert(bvp_long)
        amp_envelope = np.abs(analytic_bvp)
        riav_filt = self._zero_phase_bandpass(amp_envelope, self._b_rr, self._a_rr)
        riav_std = np.std(riav_filt)
        if riav_std > CONFIG.EPSILON:
            riav_filt = (riav_filt - np.mean(riav_filt)) / riav_std

        # 3. Normalized time-domain fusion
        resp_wave = 0.5 * (riiv_filt + riav_filt)
        resp_std = np.std(resp_wave)
        if resp_std > CONFIG.EPSILON:
            resp_wave = (resp_wave - np.mean(resp_wave)) / resp_std

        win = np.hanning(n_samples)
        psd_riiv = np.abs(np.fft.rfft(riiv_filt * win, n=CONFIG.N_FFT)) ** 2
        psd_riav = np.abs(np.fft.rfft(riav_filt * win, n=CONFIG.N_FFT)) ** 2
        freqs = np.fft.rfftfreq(CONFIG.N_FFT, d=1.0 / self._fs)

        low_rr, high_rr = CONFIG.RR_BAND_HZ
        rr_indices = np.where((freqs >= low_rr) & (freqs <= high_rr))[0]
        if len(rr_indices) == 0:
            return (
                0.0, 0.0, 0.0, 0.0,
                t_rel, resp_wave, riiv_filt, riav_filt,
                empty_f, empty_p, empty_p.copy(), empty_p.copy(),
            )

        band_riiv = psd_riiv[rr_indices]
        band_riav = psd_riav[rr_indices]
        sum_riiv = float(np.sum(band_riiv))
        sum_riav = float(np.sum(band_riav))

        psd_riiv_norm = psd_riiv / sum_riiv if sum_riiv > CONFIG.EPSILON else psd_riiv
        psd_riav_norm = psd_riav / sum_riav if sum_riav > CONFIG.EPSILON else psd_riav
        fused_psd = np.sqrt(np.maximum(psd_riiv_norm * psd_riav_norm, 0.0))

        # Standalone RIIV RR
        pk_riiv = int(rr_indices[int(np.argmax(psd_riiv_norm[rr_indices]))])
        f_riiv = self._parabolic_peak_interpolation(psd_riiv_norm, pk_riiv) * (
            self._fs / CONFIG.N_FFT
        )
        rr_riiv_bpm = float(np.clip(60.0 * f_riiv, 6.0, 36.0))

        # Standalone RIAV RR
        pk_riav = int(rr_indices[int(np.argmax(psd_riav_norm[rr_indices]))])
        f_riav = self._parabolic_peak_interpolation(psd_riav_norm, pk_riav) * (
            self._fs / CONFIG.N_FFT
        )
        rr_riav_bpm = float(np.clip(60.0 * f_riav, 6.0, 36.0))

        # Cross-spectral Fused RR
        pk_fused = int(rr_indices[int(np.argmax(fused_psd[rr_indices]))])
        dom_rr_hz = self._parabolic_peak_interpolation(fused_psd, pk_fused) * (
            self._fs / CONFIG.N_FFT
        )
        rr_fused_bpm = float(np.clip(60.0 * dom_rr_hz, 6.0, 36.0))

        plot_mask = freqs <= 1.0
        f_plot = freqs[plot_mask]
        p_riiv_plot = psd_riiv_norm[plot_mask].copy()
        p_riav_plot = psd_riav_norm[plot_mask].copy()
        p_fused_plot = fused_psd[plot_mask].copy()
        for arr in (p_riiv_plot, p_riav_plot, p_fused_plot):
            mx = float(np.max(arr)) if len(arr) > 0 else 0.0
            if mx > CONFIG.EPSILON:
                arr /= mx

        return (
            rr_fused_bpm,
            rr_riiv_bpm,
            rr_riav_bpm,
            float(dom_rr_hz),
            t_rel,
            resp_wave,
            riiv_filt,
            riav_filt,
            f_plot,
            p_riiv_plot,
            p_riav_plot,
            p_fused_plot,
        )

    def _analyze_multi_roi_and_fuse(
        self,
        t_ref_rel: np.ndarray,
        fallback_raw: np.ndarray,
        fallback_bvp: np.ndarray,
        fallback_hr: float,
        fallback_dom_hz: float,
        fallback_snr: float,
        fallback_freqs: np.ndarray,
        fallback_psd: np.ndarray,
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        dict[str, float],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        float,
        np.ndarray,
        np.ndarray,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
    ]:
        """
        Process each facial ROI (`forehead`, `cheek_left`, `cheek_right`)
        independently, compute SNR-adaptive spatial fusion weights so a single
        shadowed/noisy cheek cannot corrupt the output, and return both
        per-region diagnostics and the adaptively fused BVP & spectrum.
        """
        roi_hrs: dict[str, float] = {}
        roi_snrs: dict[str, float] = {}
        roi_bvp_signals: dict[str, np.ndarray] = {}
        roi_raw_signals: dict[str, np.ndarray] = {}
        roi_fft_powers: dict[str, np.ndarray] = {}
        raw_quality_scores: dict[str, float] = {}

        n_target = len(t_ref_rel)
        t_target_grid = np.linspace(-CONFIG.HR_WINDOW_SEC, 0.0, n_target, dtype=np.float64)

        for region_name in ("forehead", "cheek_left", "cheek_right"):
            ts_r, rgb_r, _ = self._buffers[region_name].get_window(CONFIG.HR_WINDOW_SEC)
            if len(ts_r) < 35:
                continue
            resampled = self._resample_uniform(ts_r, rgb_r, min_samples=35)
            if resampled is None:
                continue

            t_u, rgb_u = resampled
            raw_u, bvp_u = self._compute_pulse_waveforms(rgb_u)
            hr_reg, _, snr_reg, _, psd_reg = self._estimate_hr_and_snr(bvp_u)

            if CONFIG.HR_BAND_HZ[0] * 60.0 <= hr_reg <= CONFIG.HR_BAND_HZ[1] * 60.0:
                roi_hrs[region_name] = round(hr_reg, 2)
                roi_snrs[region_name] = round(snr_reg, 2)
                roi_fft_powers[region_name] = psd_reg

                if len(bvp_u) == n_target:
                    roi_bvp_signals[region_name] = bvp_u
                    roi_raw_signals[region_name] = raw_u
                else:
                    t_u_rel = t_u - t_u[-1]
                    roi_bvp_signals[region_name] = np.interp(t_ref_rel, t_u_rel, bvp_u)
                    roi_raw_signals[region_name] = np.interp(t_ref_rel, t_u_rel, raw_u)

                prior_w = CONFIG.ROI_WEIGHTS.get(region_name, 0.33)
                # Adaptive quality factor: rewards high-SNR ROIs, suppresses shadowed ROIs
                snr_factor = max(0.08, float(np.log1p(np.exp(snr_reg + 2.5))) ** 1.35)
                raw_quality_scores[region_name] = prior_w * snr_factor

        # Normalize adaptive weights across active regions
        roi_weights: dict[str, float] = {}
        total_q = sum(raw_quality_scores.values())
        if total_q > CONFIG.EPSILON:
            for reg_name in ("forehead", "cheek_left", "cheek_right"):
                roi_weights[reg_name] = round(
                    raw_quality_scores.get(reg_name, 0.0) / total_q, 4
                )
        else:
            roi_weights = dict(CONFIG.ROI_WEIGHTS)

        # Compute SNR-weighted consensus spread (robust against 1 shadowed cheek)
        if len(roi_hrs) >= 2:
            keys = list(roi_hrs.keys())
            vals = np.array([roi_hrs[k] for k in keys], dtype=np.float64)
            wts = np.array([max(roi_weights.get(k, 0.1), 0.02) for k in keys], dtype=np.float64)
            wts /= np.sum(wts)
            w_mean = float(np.sum(wts * vals))
            w_std = float(np.sqrt(np.sum(wts * ((vals - w_mean) ** 2))))
            spread_bpm = float(2.0 * w_std)
        else:
            spread_bpm = 0.0

        # Fuse per-ROI waveforms using adaptive SNR weights if >= 2 ROIs are available
        if len(roi_bvp_signals) >= 2 and total_q > CONFIG.EPSILON:
            fused_raw = np.zeros(n_target, dtype=np.float64)
            fused_bvp = np.zeros(n_target, dtype=np.float64)
            for k, bvp_sig in roi_bvp_signals.items():
                w = roi_weights.get(k, 0.0)
                fused_bvp += w * bvp_sig
                fused_raw += w * roi_raw_signals[k]

            bvp_std = np.std(fused_bvp)
            if bvp_std > CONFIG.EPSILON:
                fused_bvp = (fused_bvp - np.mean(fused_bvp)) / bvp_std
            raw_std = np.std(fused_raw)
            if raw_std > CONFIG.EPSILON:
                fused_raw = (fused_raw - np.mean(fused_raw)) / raw_std

            hr_fused, dom_hz_fused, snr_fused, freqs_fused, psd_fused = (
                self._estimate_hr_and_snr(fused_bvp)
            )
            if hr_fused > 0.0:
                return (
                    roi_hrs,
                    roi_snrs,
                    roi_weights,
                    roi_bvp_signals,
                    roi_fft_powers,
                    spread_bpm,
                    fused_raw,
                    fused_bvp,
                    hr_fused,
                    dom_hz_fused,
                    snr_fused,
                    freqs_fused,
                    psd_fused,
                )

        return (
            roi_hrs,
            roi_snrs,
            roi_weights,
            roi_bvp_signals,
            roi_fft_powers,
            spread_bpm,
            fallback_raw,
            fallback_bvp,
            fallback_hr,
            fallback_dom_hz,
            fallback_snr,
            fallback_freqs,
            fallback_psd,
        )

    def _compute_composite_sqi(
        self,
        snr_db: float,
        motion_velocity: float,
        roi_spread_bpm: float,
        valid_skin_ratio: float,
        active_roi_count: int,
    ) -> tuple[float, str, str, dict[str, float]]:
        """
        Compute transparent 4-component Signal Quality Index (SQI in [0, 100]):
            SQI = 0.50 * S_snr + 0.25 * S_roi + 0.15 * S_motion + 0.10 * S_skin

        And apply the 3-tier decision policy:
            - `ACCEPT_NORMAL` (`VALID`): SQI >= 55.0 and SNR >= 0.5 dB and motion < 0.55 IOD/s
            - `DAMPED_UPDATE` (`NOISY`): SQI >= 30.0 and SNR >= -2.5 dB
            - `HOLD_PRIOR`    (`INVALID`): SQI < 30.0 or SNR < -2.5 dB
        """
        # 1. Spectral SNR sub-score [0, 100] (maps -5 dB -> 0, +0.5 dB -> 50, +6 dB -> 100)
        s_snr = float(np.clip(((snr_db + 5.0) / 11.0) * 100.0, 0.0, 100.0))

        # 2. Multi-ROI spatial consensus sub-score [0, 100]
        if roi_spread_bpm <= CONFIG.ROI_AGREEMENT_TOLERANCE_BPM:
            s_roi = 100.0
        elif roi_spread_bpm >= CONFIG.ROI_AGREEMENT_MAX_SPREAD_BPM:
            s_roi = 0.0
        else:
            span = max(
                CONFIG.ROI_AGREEMENT_MAX_SPREAD_BPM - CONFIG.ROI_AGREEMENT_TOLERANCE_BPM,
                1.0,
            )
            s_roi = 100.0 * (1.0 - (roi_spread_bpm - CONFIG.ROI_AGREEMENT_TOLERANCE_BPM) / span)

        # 3. Rigid head stability sub-score [0, 100]
        if motion_velocity <= CONFIG.MOTION_WARN_THRESHOLD:
            s_motion = 100.0
        elif motion_velocity >= CONFIG.MOTION_MAX_THRESHOLD:
            s_motion = 0.0
        else:
            m_span = max(CONFIG.MOTION_MAX_THRESHOLD - CONFIG.MOTION_WARN_THRESHOLD, 1e-4)
            s_motion = 100.0 * (1.0 - (motion_velocity - CONFIG.MOTION_WARN_THRESHOLD) / m_span)

        # 4. Skin pixel coverage sub-score [0, 100]
        if active_roi_count == 0:
            s_skin = 15.0 * float(np.clip(valid_skin_ratio / 0.25, 0.0, 1.0))
        else:
            s_skin = float(np.clip((valid_skin_ratio / 0.45) * 100.0, 25.0, 100.0))

        inst_sqi = float(
            np.clip(
                CONFIG.SQI_WEIGHT_SNR * s_snr
                + CONFIG.SQI_WEIGHT_ROI * s_roi
                + CONFIG.SQI_WEIGHT_MOTION * s_motion
                + CONFIG.SQI_WEIGHT_SKIN * s_skin,
                0.0,
                100.0,
            )
        )

        if self._sqi_ema is None:
            self._sqi_ema = inst_sqi
        else:
            alpha = CONFIG.SQI_EMA_ALPHA
            self._sqi_ema = (1.0 - alpha) * self._sqi_ema + alpha * inst_sqi
        sqi = float(self._sqi_ema)

        if (
            sqi >= CONFIG.SQI_VALID_THRESHOLD
            and snr_db >= CONFIG.SNR_VALID_DB
            and motion_velocity < CONFIG.MOTION_MAX_THRESHOLD
        ):
            status = "VALID"
            policy = "ACCEPT_NORMAL"
        elif sqi >= CONFIG.SQI_NOISY_THRESHOLD and snr_db >= CONFIG.SNR_INVALID_DB:
            status = "NOISY"
            policy = "DAMPED_UPDATE"
        else:
            status = "INVALID"
            policy = "HOLD_PRIOR"

        components = {
            "s_snr": round(s_snr, 2),
            "s_roi": round(s_roi, 2),
            "s_motion": round(s_motion, 2),
            "s_skin": round(s_skin, 2),
            "sqi_instant": round(inst_sqi, 2),
        }
        return sqi, status, policy, components

    def process_extraction(self, extraction: ROIExtractionResult) -> DSPResult:
        """
        Ingest a new frame's multi-ROI extraction output and run the full
        physiological DSP estimation pipeline.
        """
        ts = extraction.timestamp

        if not extraction.face_detected:
            return self._build_empty_dsp_result(
                timestamp=ts,
                status_message=extraction.status_message,
            )

        active_rois = sum(
            1
            for reg in (
                extraction.forehead,
                extraction.cheek_left,
                extraction.cheek_right,
            )
            if reg.is_valid
        )

        self._buffers["fused"].append(ts, extraction.fused_rgb, active_rois > 0)
        self._buffers["forehead"].append(
            ts, extraction.forehead.rgb_mean, extraction.forehead.is_valid
        )
        self._buffers["cheek_left"].append(
            ts, extraction.cheek_left.rgb_mean, extraction.cheek_left.is_valid
        )
        self._buffers["cheek_right"].append(
            ts, extraction.cheek_right.rgb_mean, extraction.cheek_right.is_valid
        )

        buf_duration = self._buffers["fused"].get_duration()
        hr_ready = buf_duration >= CONFIG.MIN_HR_BUFFER_SEC
        rr_ready = buf_duration >= CONFIG.MIN_RR_BUFFER_SEC

        if not hr_ready:
            remaining = max(0.0, CONFIG.MIN_HR_BUFFER_SEC - buf_duration)
            return self._build_empty_dsp_result(
                timestamp=ts,
                buffer_duration_sec=buf_duration,
                motion_velocity=extraction.motion_velocity,
                valid_skin_ratio=extraction.overall_valid_ratio,
                status_message=f"BUFFERING SIGNAL ({remaining:.1f}s remaining)",
            )

        ts_hr, rgb_hr, _ = self._buffers["fused"].get_window(CONFIG.HR_WINDOW_SEC)
        resampled_hr = self._resample_uniform(ts_hr, rgb_hr, min_samples=40)
        if resampled_hr is None:
            return self._build_empty_dsp_result(
                timestamp=ts,
                buffer_duration_sec=buf_duration,
                motion_velocity=extraction.motion_velocity,
                valid_skin_ratio=extraction.overall_valid_ratio,
                status_message="RESAMPLING BUFFER",
            )

        t_u_hr, rgb_u_hr = resampled_hr
        t_rel_hr = t_u_hr - t_u_hr[-1]
        base_raw_rppg, base_filt_bvp = self._compute_pulse_waveforms(rgb_u_hr)
        base_hr_raw, base_dom_hz, base_snr, base_freqs, base_psd = (
            self._estimate_hr_and_snr(base_filt_bvp)
        )

        (
            roi_hrs,
            roi_snrs,
            roi_weights,
            roi_bvp_signals,
            roi_fft_powers,
            roi_spread_bpm,
            raw_rppg,
            filt_bvp,
            hr_raw_bpm,
            dom_hr_hz,
            snr_db,
            freqs_plot,
            psd_plot,
        ) = self._analyze_multi_roi_and_fuse(
            t_ref_rel=t_rel_hr,
            fallback_raw=base_raw_rppg,
            fallback_bvp=base_filt_bvp,
            fallback_hr=base_hr_raw,
            fallback_dom_hz=base_dom_hz,
            fallback_snr=base_snr,
            fallback_freqs=base_freqs,
            fallback_psd=base_psd,
        )

        sqi, sqi_status, decision_policy, sqi_components = self._compute_composite_sqi(
            snr_db=snr_db,
            motion_velocity=extraction.motion_velocity,
            roi_spread_bpm=roi_spread_bpm,
            valid_skin_ratio=extraction.overall_valid_ratio,
            active_roi_count=active_rois,
        )

        hr_kalman_bpm = self._hr_kalman.update(hr_raw_bpm, sqi, ts)
        if sqi_status != "INVALID":
            self._last_valid_hr = hr_kalman_bpm
        elif self._last_valid_hr > 0.0:
            hr_kalman_bpm = self._last_valid_hr

        rr_bpm = self._last_valid_rr
        rr_raw_bpm = 0.0
        rr_riiv_bpm = 0.0
        rr_riav_bpm = 0.0
        rr_fused_bpm = 0.0
        dom_rr_hz = rr_bpm / 60.0 if rr_bpm > 0.0 else 0.0
        t_rel_rr = t_rel_hr
        resp_wave = np.zeros_like(t_rel_hr)
        riiv_wave = np.zeros_like(t_rel_hr)
        riav_wave = np.zeros_like(t_rel_hr)
        resp_freqs = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        riiv_psd = np.zeros(64, dtype=np.float64)
        riav_psd = np.zeros(64, dtype=np.float64)
        resp_fused_psd = np.zeros(64, dtype=np.float64)

        if rr_ready:
            ts_rr, rgb_rr, _ = self._buffers["fused"].get_window(CONFIG.RR_WINDOW_SEC)
            resampled_rr = self._resample_uniform(ts_rr, rgb_rr, min_samples=85)
            if resampled_rr is not None:
                t_u_rr, rgb_u_rr = resampled_rr
                (
                    est_rr_fused,
                    est_rr_riiv,
                    est_rr_riav,
                    dom_rr_hz,
                    t_rel_rr,
                    resp_wave,
                    riiv_wave,
                    riav_wave,
                    resp_freqs,
                    riiv_psd,
                    riav_psd,
                    resp_fused_psd,
                ) = self._estimate_rr_dual_modulation(t_u_rr, rgb_u_rr)

                rr_raw_bpm = est_rr_fused
                rr_riiv_bpm = est_rr_riiv
                rr_riav_bpm = est_rr_riav
                rr_fused_bpm = est_rr_fused

                if est_rr_fused > 0.0:
                    if sqi_status != "INVALID":
                        if self._rr_ema <= 0.0:
                            self._rr_ema = est_rr_fused
                        else:
                            alpha_rr = 0.25 if sqi_status == "VALID" else 0.10
                            self._rr_ema = (
                                (1.0 - alpha_rr) * self._rr_ema + alpha_rr * est_rr_fused
                            )
                        self._last_valid_rr = self._rr_ema
                    rr_bpm = self._rr_ema if self._rr_ema > 0.0 else est_rr_fused

        if sqi_status == "VALID":
            status_msg = f"ACTIVE [{self._algorithm}] - HIGH QUALITY ({decision_policy})"
        elif sqi_status == "NOISY":
            status_msg = f"ACTIVE [{self._algorithm}] - MODERATE NOISE ({decision_policy})"
        else:
            status_msg = f"ARTIFACT DETECTED - {decision_policy}"

        return DSPResult(
            timestamp=ts,
            algorithm=self._algorithm,
            buffer_duration_sec=buf_duration,
            hr_ready=True,
            rr_ready=rr_ready,
            hr_raw_bpm=float(hr_raw_bpm),
            hr_kalman_bpm=float(hr_kalman_bpm),
            rr_bpm=float(rr_bpm),
            rr_raw_bpm=float(rr_raw_bpm),
            rr_riiv_bpm=float(rr_riiv_bpm),
            rr_riav_bpm=float(rr_riav_bpm),
            rr_fused_bpm=float(rr_fused_bpm),
            snr_db=float(snr_db),
            sqi=float(sqi),
            sqi_status=sqi_status,
            decision_policy=decision_policy,
            sqi_components=sqi_components,
            roi_agreement_bpm=float(roi_spread_bpm),
            roi_hrs=roi_hrs,
            roi_snrs=roi_snrs,
            roi_weights=roi_weights,
            roi_bvp_signals=roi_bvp_signals,
            roi_fft_powers=roi_fft_powers,
            motion_velocity=float(extraction.motion_velocity),
            valid_skin_ratio=float(extraction.overall_valid_ratio),
            time_axis=t_rel_hr,
            raw_rppg_signal=raw_rppg,
            filtered_bvp_signal=filt_bvp,
            resp_time_axis=t_rel_rr,
            resp_signal=resp_wave,
            riiv_signal=riiv_wave,
            riav_signal=riav_wave,
            fft_freqs_hz=freqs_plot,
            fft_power=psd_plot,
            resp_freqs_hz=resp_freqs,
            riiv_psd=riiv_psd,
            riav_psd=riav_psd,
            resp_fused_psd=resp_fused_psd,
            dominant_freq_hz=float(dom_hr_hz),
            resp_dominant_freq_hz=float(dom_rr_hz),
            status_message=status_msg,
            metadata={
                "active_rois": active_rois,
                "num_samples_hr": len(t_u_hr),
            },
        )

    def _build_empty_dsp_result(
        self,
        timestamp: float,
        buffer_duration_sec: float = 0.0,
        motion_velocity: float = 0.0,
        valid_skin_ratio: float = 0.0,
        status_message: str = "NO SIGNAL",
    ) -> DSPResult:
        """Build a zeroed DSPResult when face is missing or buffer is warming up."""
        empty_t = np.linspace(-CONFIG.HR_WINDOW_SEC, 0.0, 60, dtype=np.float64)
        empty_sig = np.zeros(60, dtype=np.float64)
        freqs = np.linspace(0.0, 4.5, 128, dtype=np.float64)
        psd = np.zeros(128, dtype=np.float64)
        r_freqs = np.linspace(0.0, 1.0, 64, dtype=np.float64)
        r_psd = np.zeros(64, dtype=np.float64)

        return DSPResult(
            timestamp=timestamp,
            algorithm=self._algorithm,
            buffer_duration_sec=buffer_duration_sec,
            hr_ready=False,
            rr_ready=False,
            hr_raw_bpm=0.0,
            hr_kalman_bpm=0.0,
            rr_bpm=0.0,
            rr_raw_bpm=0.0,
            rr_riiv_bpm=0.0,
            rr_riav_bpm=0.0,
            rr_fused_bpm=0.0,
            snr_db=-20.0,
            sqi=0.0,
            sqi_status="INVALID",
            decision_policy="HOLD_PRIOR",
            sqi_components={
                "s_snr": 0.0,
                "s_roi": 0.0,
                "s_motion": 0.0,
                "s_skin": 0.0,
                "sqi_instant": 0.0,
            },
            roi_agreement_bpm=0.0,
            roi_hrs={},
            roi_snrs={},
            roi_weights={},
            roi_bvp_signals={},
            roi_fft_powers={},
            motion_velocity=motion_velocity,
            valid_skin_ratio=valid_skin_ratio,
            time_axis=empty_t,
            raw_rppg_signal=empty_sig,
            filtered_bvp_signal=empty_sig.copy(),
            resp_time_axis=empty_t.copy(),
            resp_signal=empty_sig.copy(),
            riiv_signal=empty_sig.copy(),
            riav_signal=empty_sig.copy(),
            fft_freqs_hz=freqs,
            fft_power=psd,
            resp_freqs_hz=r_freqs,
            riiv_psd=r_psd,
            riav_psd=r_psd.copy(),
            resp_fused_psd=r_psd.copy(),
            dominant_freq_hz=0.0,
            resp_dominant_freq_hz=0.0,
            status_message=status_message,
        )
