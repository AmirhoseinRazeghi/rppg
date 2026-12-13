"""
Offline Scientific Benchmark Validation Module for rPPG Vital Signs Workstation (v2.0).

Supports automated ingestion and ground-truth evaluation against standard
peer-reviewed physiological video datasets:
1. UBFC-rPPG (Dataset 1 `gtdump.xmp` and Dataset 2 `vid.avi` + `ground_truth.txt`)
2. PURE (Pulse Rate Detection Dataset: sequential PNG frames + `<id>.json`)
3. Custom reference CSV (`video.avi`/`video.mp4` + `reference.csv`)

Generates complete quantitative comparisons requested for thesis evaluation:
- Unfiltered (Raw FFT) HR vs. Adaptive Kalman HR (`MAE`, `RMSE`, Pearson `r`, jitter)
- Independent `RIIV` vs. `RIAV` vs. Cross-Spectral Fused `RR` against reference
- Multi-ROI (`Forehead`, `Left Cheek`, `Right Cheek`) waveforms, spectra, and `MAE`
- SQI error-prediction correlation (`Pearson r`, `Spearman rho`) and stratified accuracy
- Publication-grade 300-DPI figures (`_main.png` and `_diagnostics.png`) + summary CSV
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import butter, detrend, filtfilt, hilbert
from scipy.stats import pearsonr, spearmanr

from config import CONFIG
from core.dsp_engine import AlgorithmType, DSPEngine, DSPResult
from core.roi_extractor import MultiROIExtractor
from core.video_source import DatasetVideoSource


class DatasetFormatError(ValueError):
    """Raised when an input validation folder does not match a known schema."""


@dataclass
class ValidationReport:
    """Comprehensive scientific validation summary and artifact paths."""

    dataset_type: str
    dataset_path: str
    algorithm: str
    num_evaluated_windows: int
    duration_sec: float

    # Kalman-filtered HR metrics
    hr_mae: float
    hr_rmse: float
    hr_pearson_r: float
    hr_pearson_p: float
    hr_mean_bias: float
    hr_loa_upper: float
    hr_loa_lower: float
    hr_target_passed: bool

    # Unfiltered (Raw FFT) HR metrics for Kalman comparison
    hr_raw_mae: float
    hr_raw_rmse: float
    hr_raw_pearson_r: float
    kalman_mae_improvement_pct: float
    kalman_rmse_improvement_pct: float

    # Respiratory Rate metrics (Fused vs. standalone RIIV & RIAV)
    rr_mae: float | None
    rr_rmse: float | None
    rr_pearson_r: float | None
    rr_target_passed: bool | None
    rr_reference_source: str
    rr_riiv_mae: float | None
    rr_riiv_rmse: float | None
    rr_riav_mae: float | None
    rr_riav_rmse: float | None

    # SQI & Multi-ROI diagnostics
    mean_sqi: float
    mean_snr_db: float
    valid_ratio_pct: float
    sqi_error_pearson_r: float
    sqi_error_pearson_p: float
    sqi_error_spearman_rho: float
    valid_hr_mae: float | None
    noisy_hr_mae: float | None
    mean_roi_spread_bpm: float
    roi_maes: dict[str, float] = field(default_factory=dict)

    timestamps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    gt_hr: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    est_hr: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    est_hr_raw: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    gt_rr: np.ndarray | None = None
    est_rr: np.ndarray | None = None

    plot_path: Path = field(default_factory=Path)
    diagnostics_plot_path: Path = field(default_factory=Path)
    csv_path: Path = field(default_factory=Path)
    summary_csv_path: Path = field(default_factory=Path)


class BenchmarkValidator:
    """
    Executes the full `MultiROIExtractor` + `DSPEngine` pipeline over reference
    datasets and generates publication-grade error metrics, stratified SQI tables,
    multi-ROI comparisons, and 300-DPI Bland-Altman & diagnostic figures.
    """

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self._output_dir: Path = (
            Path(output_dir) if output_dir is not None else CONFIG.DATA_DIR / "validation"
        )
        self._output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _derive_reference_rr_from_contact_bvp(
        bvp_timestamps: np.ndarray,
        bvp_waveform: np.ndarray,
        eval_timestamps: np.ndarray,
    ) -> np.ndarray:
        """
        Extract reference Respiratory Rate (rpm) from contact pulse-oximeter BVP
        waveform via RIIV + Hilbert RIAV cross-spectral fusion when a dedicated
        chest-belt respiration channel is absent in the dataset.
        """
        if len(bvp_timestamps) < 60 or len(eval_timestamps) == 0:
            return np.full(len(eval_timestamps), np.nan, dtype=np.float64)

        fs_ref = 30.0
        t_u = np.arange(bvp_timestamps[0], bvp_timestamps[-1], 1.0 / fs_ref)
        if len(t_u) < 360:
            return np.full(len(eval_timestamps), np.nan, dtype=np.float64)

        unique_mask = np.concatenate(([True], np.diff(bvp_timestamps) > 1e-6))
        t_clean = bvp_timestamps[unique_mask]
        w_clean = bvp_waveform[unique_mask]

        cs = CubicSpline(t_clean, w_clean, bc_type="natural")
        bvp_u = cs(t_u)

        b_rr, a_rr = butter(
            CONFIG.RR_FILTER_ORDER, CONFIG.RR_BAND_HZ, btype="bandpass", fs=fs_ref
        )
        b_hr, a_hr = butter(
            CONFIG.HR_FILTER_ORDER, CONFIG.HR_BAND_HZ, btype="bandpass", fs=fs_ref
        )

        win_samples = int(CONFIG.RR_WINDOW_SEC * fs_ref)
        freqs = np.fft.rfftfreq(CONFIG.N_FFT, d=1.0 / fs_ref)
        rr_mask = np.where(
            (freqs >= CONFIG.RR_BAND_HZ[0]) & (freqs <= CONFIG.RR_BAND_HZ[1])
        )[0]

        est_rr_list: list[float] = []
        for t_query in eval_timestamps:
            end_idx = int(np.searchsorted(t_u, t_query, side="right"))
            start_idx = max(0, end_idx - win_samples)
            seg = bvp_u[start_idx:end_idx]
            if len(seg) < int(CONFIG.MIN_RR_BUFFER_SEC * fs_ref):
                est_rr_list.append(np.nan)
                continue

            riiv = filtfilt(b_rr, a_rr, detrend(seg, type="linear"))
            cardiac = filtfilt(b_hr, a_hr, detrend(seg, type="linear"))
            env = np.abs(hilbert(cardiac))
            riav = filtfilt(b_rr, a_rr, detrend(env, type="linear"))

            win = np.hanning(len(seg))
            p1 = np.abs(np.fft.rfft(riiv * win, n=CONFIG.N_FFT)) ** 2
            p2 = np.abs(np.fft.rfft(riav * win, n=CONFIG.N_FFT)) ** 2
            p1 /= max(float(np.sum(p1[rr_mask])), CONFIG.EPSILON)
            p2 /= max(float(np.sum(p2[rr_mask])), CONFIG.EPSILON)
            fused = np.sqrt(p1 * p2)

            peak_idx = int(rr_mask[int(np.argmax(fused[rr_mask]))])
            f_rr = peak_idx * (fs_ref / CONFIG.N_FFT)
            est_rr_list.append(60.0 * f_rr)

        return np.array(est_rr_list, dtype=np.float64)

    def _load_ubfc_dataset(
        self, folder: Path
    ) -> tuple[DatasetVideoSource, dict[str, np.ndarray | str | None]]:
        """Parse UBFC-rPPG directory (`vid.avi` + `ground_truth.txt` or `gtdump.xmp`)."""
        video_candidates = [folder / "vid.avi", folder / "vid.mp4"]
        video_path = next((p for p in video_candidates if p.exists()), None)
        if video_path is None:
            avi_files = sorted(folder.glob("*.avi")) + sorted(folder.glob("*.mp4"))
            if not avi_files:
                raise DatasetFormatError(f"No video file found in UBFC folder: {folder}")
            video_path = avi_files[0]

        gt_txt = folder / "ground_truth.txt"
        gt_xmp = folder / "gtdump.xmp"

        if gt_txt.exists():
            raw = np.loadtxt(str(gt_txt))
            if raw.ndim != 2 or raw.shape[0] < 3:
                raise DatasetFormatError(
                    f"Invalid UBFC ground_truth.txt shape {raw.shape} in {gt_txt}"
                )
            bvp_wave = raw[0].astype(np.float64)
            gt_hr = raw[1].astype(np.float64)
            gt_ts = raw[2].astype(np.float64)
            gt_ts = gt_ts - gt_ts[0]
        elif gt_xmp.exists():
            raw = np.loadtxt(str(gt_xmp), delimiter=",")
            if raw.ndim != 2 or raw.shape[1] < 4:
                raise DatasetFormatError(
                    f"Invalid UBFC gtdump.xmp shape {raw.shape} in {gt_xmp}"
                )
            gt_ts = (raw[:, 0].astype(np.float64) - raw[0, 0]) / 1000.0
            gt_hr = raw[:, 1].astype(np.float64)
            bvp_wave = raw[:, 3].astype(np.float64)
        else:
            raise DatasetFormatError(
                f"Neither `ground_truth.txt` nor `gtdump.xmp` found in {folder}"
            )

        rr_file = folder / "rr_ground_truth.txt"
        if rr_file.exists():
            rr_data = np.loadtxt(str(rr_file))
            if rr_data.ndim == 2 and rr_data.shape[0] >= 2:
                gt_rr_ts = rr_data[1] - rr_data[1][0]
                gt_rr_vals = rr_data[0]
            else:
                gt_rr_ts = gt_ts
                gt_rr_vals = rr_data.ravel()
            rr_source = "Dedicated Ground-Truth Respiration File"
        else:
            gt_rr_ts = gt_ts
            gt_rr_vals = None
            rr_source = "Contact Oximeter BVP-Derived Reference (RIIV+RIAV)"

        source = DatasetVideoSource(source_path=video_path, realtime_pacing=False)
        ground_truth: dict[str, np.ndarray | str | None] = {
            "dataset_type": "UBFC-rPPG",
            "gt_ts": gt_ts,
            "gt_hr": gt_hr,
            "bvp_wave": bvp_wave,
            "gt_rr_ts": gt_rr_ts,
            "gt_rr": gt_rr_vals,
            "rr_source": rr_source,
        }
        return source, ground_truth

    def _load_pure_dataset(
        self, folder: Path
    ) -> tuple[DatasetVideoSource, dict[str, np.ndarray | str | None]]:
        """Parse PURE dataset directory (sequential PNG frames + `<id>.json`)."""
        json_files = sorted(folder.glob("*.json"))
        if not json_files:
            raise DatasetFormatError(f"No PURE JSON annotation found in {folder}")

        with open(json_files[0], "r", encoding="utf-8") as f:
            payload = json.load(f)

        full_pkg = payload.get("FullPackage", [])
        image_pkg = payload.get("Image", [])
        if not full_pkg:
            raise DatasetFormatError(f"`FullPackage` missing or empty in {json_files[0]}")

        pkg_ts_ns = np.array([item["Timestamp"] for item in full_pkg], dtype=np.float64)
        gt_hr = np.array(
            [item["Value"]["pulseRate"] for item in full_pkg], dtype=np.float64
        )
        bvp_wave = np.array(
            [item["Value"]["waveform"] for item in full_pkg], dtype=np.float64
        )

        if len(image_pkg) >= 2:
            img_ts_ns = np.array(
                [item["Timestamp"] for item in image_pkg], dtype=np.float64
            )
            t0_ns = min(pkg_ts_ns[0], img_ts_ns[0])
            dt_sec = np.diff(img_ts_ns) * 1e-9
            valid_dt = dt_sec[dt_sec > 1e-4]
            native_fps = float(1.0 / np.median(valid_dt)) if len(valid_dt) > 0 else 30.0
        else:
            t0_ns = pkg_ts_ns[0]
            native_fps = 30.0

        gt_ts = (pkg_ts_ns - t0_ns) * 1e-9

        img_subdir = folder / "Image"
        if not img_subdir.exists():
            nested_dirs = [d for d in folder.iterdir() if d.is_dir()]
            img_subdir = nested_dirs[0] if nested_dirs else folder

        source = DatasetVideoSource(
            source_path=img_subdir,
            realtime_pacing=False,
            override_fps=native_fps,
        )
        ground_truth: dict[str, np.ndarray | str | None] = {
            "dataset_type": "PURE",
            "gt_ts": gt_ts,
            "gt_hr": gt_hr,
            "bvp_wave": bvp_wave,
            "gt_rr_ts": gt_ts,
            "gt_rr": None,
            "rr_source": "Contact Oximeter BVP-Derived Reference (RIIV+RIAV)",
        }
        return source, ground_truth

    def _load_custom_csv_dataset(
        self, folder: Path
    ) -> tuple[DatasetVideoSource, dict[str, np.ndarray | str | None]]:
        """Parse custom benchmark folder containing a video file and `reference.csv`."""
        csv_files = sorted(folder.glob("*.csv"))
        video_files = sorted(folder.glob("*.avi")) + sorted(folder.glob("*.mp4"))
        if not csv_files or not video_files:
            raise DatasetFormatError(
                f"Folder {folder} does not match UBFC, PURE, or Custom (video + CSV) format."
            )

        df = pd.read_csv(csv_files[0])
        cols = {c.strip().lower(): c for c in df.columns}
        if "timestamp" not in cols or "hr" not in cols:
            raise DatasetFormatError(
                f"CSV file {csv_files[0]} must contain `timestamp` and `hr` columns."
            )

        gt_ts = df[cols["timestamp"]].to_numpy(dtype=np.float64)
        gt_ts = gt_ts - gt_ts[0]
        gt_hr = df[cols["hr"]].to_numpy(dtype=np.float64)

        if "rr" in cols:
            gt_rr: np.ndarray | None = df[cols["rr"]].to_numpy(dtype=np.float64)
            rr_source = "Reference CSV Respiration Channel"
        else:
            gt_rr = None
            rr_source = "Unavailable"

        source = DatasetVideoSource(source_path=video_files[0], realtime_pacing=False)
        ground_truth: dict[str, np.ndarray | str | None] = {
            "dataset_type": "CUSTOM_CSV",
            "gt_ts": gt_ts,
            "gt_hr": gt_hr,
            "bvp_wave": None,
            "gt_rr_ts": gt_ts,
            "gt_rr": gt_rr,
            "rr_source": rr_source,
        }
        return source, ground_truth

    def _detect_and_load_dataset(
        self, dataset_dir: Path
    ) -> tuple[DatasetVideoSource, dict[str, np.ndarray | str | None]]:
        """Auto-detect dataset schema (`UBFC-rPPG`, `PURE`, or `CUSTOM_CSV`)."""
        if not dataset_dir.exists() or not dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

        if (dataset_dir / "ground_truth.txt").exists() or (
            dataset_dir / "gtdump.xmp"
        ).exists():
            return self._load_ubfc_dataset(dataset_dir)

        if list(dataset_dir.glob("*.json")):
            return self._load_pure_dataset(dataset_dir)

        return self._load_custom_csv_dataset(dataset_dir)

    def run_validation(
        self,
        dataset_dir: str | Path,
        algorithm: AlgorithmType = "POS",
        eval_step_sec: float = 0.5,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> ValidationReport:
        """Run full offline benchmark validation and export aligned CSV + plots."""
        folder = Path(dataset_dir).resolve()
        if progress_callback:
            progress_callback(2, f"Loading dataset from {folder.name}...")

        source, gt = self._detect_and_load_dataset(folder)
        if not source.open():
            raise RuntimeError(f"Failed to open dataset video source: {folder}")

        extractor = MultiROIExtractor()
        dsp = DSPEngine(target_fs=CONFIG.TARGET_FS, algorithm=algorithm)

        total_frames = max(source.get_total_frames(), 1)
        first_ts: float | None = None
        last_eval_rel_ts: float = -eval_step_sec

        eval_rel_ts_list: list[float] = []
        est_hr_kalman_list: list[float] = []
        est_hr_raw_list: list[float] = []
        est_rr_fused_list: list[float] = []
        est_rr_riiv_list: list[float] = []
        est_rr_riav_list: list[float] = []
        sqi_list: list[float] = []
        sqi_status_list: list[str] = []
        snr_list: list[float] = []
        roi_spread_list: list[float] = []
        hr_fh_list: list[float] = []
        hr_lc_list: list[float] = []
        hr_rc_list: list[float] = []

        mid_snapshot: DSPResult | None = None
        mid_frame_target = max(int(total_frames * 0.55), 1)

        frame_idx = 0
        try:
            while True:
                ret, frame, raw_ts = source.read_frame()
                if not ret or frame is None:
                    break

                if first_ts is None:
                    first_ts = raw_ts
                rel_ts = raw_ts - first_ts

                extraction = extractor.process_frame(frame, raw_ts)
                dsp_res = dsp.process_extraction(extraction)

                if dsp_res.rr_ready and frame_idx >= mid_frame_target and mid_snapshot is None:
                    mid_snapshot = dsp_res

                if dsp_res.hr_ready and (rel_ts - last_eval_rel_ts) >= (
                    eval_step_sec - 1e-4
                ):
                    last_eval_rel_ts = rel_ts
                    eval_rel_ts_list.append(rel_ts)
                    est_hr_kalman_list.append(dsp_res.hr_kalman_bpm)
                    est_hr_raw_list.append(dsp_res.hr_raw_bpm)
                    est_rr_fused_list.append(dsp_res.rr_bpm if dsp_res.rr_ready else np.nan)
                    est_rr_riiv_list.append(
                        dsp_res.rr_riiv_bpm if dsp_res.rr_ready else np.nan
                    )
                    est_rr_riav_list.append(
                        dsp_res.rr_riav_bpm if dsp_res.rr_ready else np.nan
                    )
                    sqi_list.append(dsp_res.sqi)
                    sqi_status_list.append(dsp_res.sqi_status)
                    snr_list.append(dsp_res.snr_db)
                    roi_spread_list.append(dsp_res.roi_agreement_bpm)
                    hr_fh_list.append(dsp_res.roi_hrs.get("forehead", np.nan))
                    hr_lc_list.append(dsp_res.roi_hrs.get("cheek_left", np.nan))
                    hr_rc_list.append(dsp_res.roi_hrs.get("cheek_right", np.nan))

                frame_idx += 1
                if progress_callback and frame_idx % 15 == 0:
                    pct = min(90, int((frame_idx / total_frames) * 88) + 5)
                    progress_callback(
                        pct,
                        f"Processing frame {frame_idx}/{total_frames} "
                        f"(HR: {dsp_res.hr_kalman_bpm:.1f} bpm)...",
                    )
        finally:
            source.release()
            extractor.close()

        if len(eval_rel_ts_list) < 5:
            raise RuntimeError(
                "Insufficient valid evaluation windows extracted from dataset video."
            )

        if progress_callback:
            progress_callback(92, "Aligning ground-truth signals and computing statistics...")

        eval_ts = np.array(eval_rel_ts_list, dtype=np.float64)
        est_hr = np.array(est_hr_kalman_list, dtype=np.float64)
        est_hr_raw = np.array(est_hr_raw_list, dtype=np.float64)
        est_rr = np.array(est_rr_fused_list, dtype=np.float64)
        est_rr_riiv = np.array(est_rr_riiv_list, dtype=np.float64)
        est_rr_riav = np.array(est_rr_riav_list, dtype=np.float64)
        sqi_arr = np.array(sqi_list, dtype=np.float64)
        snr_arr = np.array(snr_list, dtype=np.float64)
        spread_arr = np.array(roi_spread_list, dtype=np.float64)
        hr_fh_arr = np.array(hr_fh_list, dtype=np.float64)
        hr_lc_arr = np.array(hr_lc_list, dtype=np.float64)
        hr_rc_arr = np.array(hr_rc_list, dtype=np.float64)
        status_arr = np.array(sqi_status_list, dtype=object)

        gt_ts = np.asarray(gt["gt_ts"], dtype=np.float64)
        gt_hr_raw = np.asarray(gt["gt_hr"], dtype=np.float64)

        hr_interp = interp1d(
            gt_ts,
            gt_hr_raw,
            kind="linear",
            bounds_error=False,
            fill_value=(gt_hr_raw[0], gt_hr_raw[-1]),
        )
        gt_hr = hr_interp(eval_ts)

        valid_hr_mask = (est_hr > 20.0) & (gt_hr > 20.0) & np.isfinite(est_hr)
        eval_ts = eval_ts[valid_hr_mask]
        est_hr = est_hr[valid_hr_mask]
        est_hr_raw = est_hr_raw[valid_hr_mask]
        gt_hr = gt_hr[valid_hr_mask]
        est_rr = est_rr[valid_hr_mask]
        est_rr_riiv = est_rr_riiv[valid_hr_mask]
        est_rr_riav = est_rr_riav[valid_hr_mask]
        sqi_arr = sqi_arr[valid_hr_mask]
        snr_arr = snr_arr[valid_hr_mask]
        spread_arr = spread_arr[valid_hr_mask]
        hr_fh_arr = hr_fh_arr[valid_hr_mask]
        hr_lc_arr = hr_lc_arr[valid_hr_mask]
        hr_rc_arr = hr_rc_arr[valid_hr_mask]
        status_arr = status_arr[valid_hr_mask]

        # 1. Kalman-filtered HR metrics
        hr_diff = est_hr - gt_hr
        abs_hr_err = np.abs(hr_diff)
        hr_mae = float(np.mean(abs_hr_err))
        hr_rmse = float(np.sqrt(np.mean(hr_diff ** 2)))
        hr_mean_bias = float(np.mean(hr_diff))
        hr_sd_diff = float(np.std(hr_diff, ddof=1)) if len(hr_diff) > 1 else 0.0
        hr_loa_upper = hr_mean_bias + 1.96 * hr_sd_diff
        hr_loa_lower = hr_mean_bias - 1.96 * hr_sd_diff

        if len(est_hr) >= 3 and np.std(est_hr) > 1e-6 and np.std(gt_hr) > 1e-6:
            r_val, p_val = pearsonr(gt_hr, est_hr)
            hr_pearson_r = float(r_val)
            hr_pearson_p = float(p_val)
        else:
            hr_pearson_r = 0.0
            hr_pearson_p = 1.0

        # 2. Unfiltered (Raw FFT) HR metrics
        raw_diff = est_hr_raw - gt_hr
        hr_raw_mae = float(np.mean(np.abs(raw_diff)))
        hr_raw_rmse = float(np.sqrt(np.mean(raw_diff ** 2)))
        if len(est_hr_raw) >= 3 and np.std(est_hr_raw) > 1e-6 and np.std(gt_hr) > 1e-6:
            hr_raw_pearson_r = float(pearsonr(gt_hr, est_hr_raw)[0])
        else:
            hr_raw_pearson_r = 0.0

        mae_imp_pct = (
            ((hr_raw_mae - hr_mae) / hr_raw_mae) * 100.0 if hr_raw_mae > 1e-6 else 0.0
        )
        rmse_imp_pct = (
            ((hr_raw_rmse - hr_rmse) / hr_raw_rmse) * 100.0 if hr_raw_rmse > 1e-6 else 0.0
        )

        # 3. Multi-ROI individual MAE breakdown
        roi_maes: dict[str, float] = {}
        for name, arr in (
            ("forehead", hr_fh_arr),
            ("cheek_left", hr_lc_arr),
            ("cheek_right", hr_rc_arr),
        ):
            m = np.isfinite(arr) & (arr > 20.0)
            if np.count_nonzero(m) >= 3:
                roi_maes[name] = round(float(np.mean(np.abs(arr[m] - gt_hr[m]))), 2)

        # 4. SQI error-prediction correlation & stratified error
        if len(sqi_arr) >= 4 and np.std(sqi_arr) > 1e-6 and np.std(abs_hr_err) > 1e-6:
            sqi_r, sqi_p = pearsonr(sqi_arr, abs_hr_err)
            sqi_rho, _ = spearmanr(sqi_arr, abs_hr_err)
            sqi_error_pearson_r = float(sqi_r)
            sqi_error_pearson_p = float(sqi_p)
            sqi_error_spearman_rho = float(sqi_rho)
        else:
            sqi_error_pearson_r = 0.0
            sqi_error_pearson_p = 1.0
            sqi_error_spearman_rho = 0.0

        valid_mask = status_arr == "VALID"
        noisy_mask = status_arr == "NOISY"
        valid_ratio_pct = float(np.mean(valid_mask) * 100.0)
        valid_hr_mae = (
            float(np.mean(abs_hr_err[valid_mask])) if np.any(valid_mask) else None
        )
        noisy_hr_mae = (
            float(np.mean(abs_hr_err[noisy_mask])) if np.any(noisy_mask) else None
        )

        # 5. Respiratory Rate metrics (Fused vs. standalone RIIV & RIAV)
        gt_rr: np.ndarray | None = None
        rr_mae: float | None = None
        rr_rmse: float | None = None
        rr_pearson_r: float | None = None
        rr_passed: bool | None = None
        rr_riiv_mae: float | None = None
        rr_riiv_rmse: float | None = None
        rr_riav_mae: float | None = None
        rr_riav_rmse: float | None = None

        if gt["gt_rr"] is not None:
            gt_rr_ts = np.asarray(gt["gt_rr_ts"], dtype=np.float64)
            gt_rr_raw = np.asarray(gt["gt_rr"], dtype=np.float64)
            rr_interp = interp1d(
                gt_rr_ts,
                gt_rr_raw,
                kind="linear",
                bounds_error=False,
                fill_value=(gt_rr_raw[0], gt_rr_raw[-1]),
            )
            gt_rr = rr_interp(eval_ts)
        elif gt["bvp_wave"] is not None:
            bvp_wave = np.asarray(gt["bvp_wave"], dtype=np.float64)
            gt_rr = self._derive_reference_rr_from_contact_bvp(
                gt_ts, bvp_wave, eval_ts
            )

        if gt_rr is not None:
            rr_valid = np.isfinite(gt_rr) & np.isfinite(est_rr) & (est_rr > 4.0)
            if np.count_nonzero(rr_valid) >= 3:
                rr_diff = est_rr[rr_valid] - gt_rr[rr_valid]
                rr_mae = float(np.mean(np.abs(rr_diff)))
                rr_rmse = float(np.sqrt(np.mean(rr_diff ** 2)))
                rr_passed = bool(rr_mae < CONFIG.TARGET_RR_MAE_RPM)
                if (
                    np.std(est_rr[rr_valid]) > 1e-6
                    and np.std(gt_rr[rr_valid]) > 1e-6
                ):
                    rr_pearson_r = float(
                        pearsonr(gt_rr[rr_valid], est_rr[rr_valid])[0]
                    )
                else:
                    rr_pearson_r = 0.0

                riiv_v = rr_valid & np.isfinite(est_rr_riiv) & (est_rr_riiv > 4.0)
                if np.count_nonzero(riiv_v) >= 3:
                    d_riiv = est_rr_riiv[riiv_v] - gt_rr[riiv_v]
                    rr_riiv_mae = float(np.mean(np.abs(d_riiv)))
                    rr_riiv_rmse = float(np.sqrt(np.mean(d_riiv ** 2)))

                riav_v = rr_valid & np.isfinite(est_rr_riav) & (est_rr_riav > 4.0)
                if np.count_nonzero(riav_v) >= 3:
                    d_riav = est_rr_riav[riav_v] - gt_rr[riav_v]
                    rr_riav_mae = float(np.mean(np.abs(d_riav)))
                    rr_riav_rmse = float(np.sqrt(np.mean(d_riav ** 2)))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"validation_{gt['dataset_type']}_{folder.name}_{algorithm}_{stamp}"
        csv_path = self._output_dir / f"{base_name}.csv"
        summary_csv_path = self._output_dir / f"{base_name}_summary.csv"
        plot_path = self._output_dir / f"{base_name}_main.png"
        diag_plot_path = self._output_dir / f"{base_name}_diagnostics.png"

        df_out = pd.DataFrame(
            {
                "Time_Sec": np.round(eval_ts, 3),
                "GT_HR_BPM": np.round(gt_hr, 2),
                "Est_HR_Raw_BPM": np.round(est_hr_raw, 2),
                "Est_HR_Kalman_BPM": np.round(est_hr, 2),
                "HR_Kalman_Err_BPM": np.round(hr_diff, 2),
                "HR_Raw_Err_BPM": np.round(raw_diff, 2),
                "HR_FH_BPM": np.round(hr_fh_arr, 2),
                "HR_LC_BPM": np.round(hr_lc_arr, 2),
                "HR_RC_BPM": np.round(hr_rc_arr, 2),
                "ROI_Spread_BPM": np.round(spread_arr, 2),
                "GT_RR_RPM": np.round(gt_rr, 2) if gt_rr is not None else np.nan,
                "Est_RR_RIIV_RPM": np.round(est_rr_riiv, 2),
                "Est_RR_RIAV_RPM": np.round(est_rr_riav, 2),
                "Est_RR_Fused_RPM": np.round(est_rr, 2),
                "SQI": np.round(sqi_arr, 1),
                "SQI_Status": status_arr,
                "SNR_dB": np.round(snr_arr, 2),
            }
        )
        df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

        summary_rows = [
            {"Metric_Category": "HR_Estimation", "Method": "Unfiltered_Raw_FFT", "MAE": round(hr_raw_mae, 3), "RMSE": round(hr_raw_rmse, 3), "Pearson_r": round(hr_raw_pearson_r, 4), "Notes": "Baseline spectral peak"},
            {"Metric_Category": "HR_Estimation", "Method": "Adaptive_Kalman_Filter", "MAE": round(hr_mae, 3), "RMSE": round(hr_rmse, 3), "Pearson_r": round(hr_pearson_r, 4), "Notes": f"MAE reduction: {mae_imp_pct:+.1f}%"},
            {"Metric_Category": "HR_Stratified_SQI", "Method": "VALID_Windows_Only", "MAE": round(valid_hr_mae, 3) if valid_hr_mae is not None else np.nan, "RMSE": np.nan, "Pearson_r": round(sqi_error_pearson_r, 4), "Notes": f"SQI-Err r={sqi_error_pearson_r:.3f}, rho={sqi_error_spearman_rho:.3f}"},
            {"Metric_Category": "HR_Stratified_SQI", "Method": "NOISY_Windows_Only", "MAE": round(noisy_hr_mae, 3) if noisy_hr_mae is not None else np.nan, "RMSE": np.nan, "Pearson_r": np.nan, "Notes": f"VALID ratio: {valid_ratio_pct:.1f}%"},
            {"Metric_Category": "Multi_ROI_HR", "Method": "Forehead_FH", "MAE": roi_maes.get("forehead", np.nan), "RMSE": np.nan, "Pearson_r": np.nan, "Notes": "Prior weight 0.40"},
            {"Metric_Category": "Multi_ROI_HR", "Method": "Left_Cheek_LC", "MAE": roi_maes.get("cheek_left", np.nan), "RMSE": np.nan, "Pearson_r": np.nan, "Notes": "Prior weight 0.30"},
            {"Metric_Category": "Multi_ROI_HR", "Method": "Right_Cheek_RC", "MAE": roi_maes.get("cheek_right", np.nan), "RMSE": np.nan, "Pearson_r": np.nan, "Notes": "Prior weight 0.30"},
            {"Metric_Category": "RR_Estimation", "Method": "RIIV_Only", "MAE": round(rr_riiv_mae, 3) if rr_riiv_mae is not None else np.nan, "RMSE": round(rr_riiv_rmse, 3) if rr_riiv_rmse is not None else np.nan, "Pearson_r": np.nan, "Notes": "Baseline intensity modulation"},
            {"Metric_Category": "RR_Estimation", "Method": "RIAV_Only_Hilbert", "MAE": round(rr_riav_mae, 3) if rr_riav_mae is not None else np.nan, "RMSE": round(rr_riav_rmse, 3) if rr_riav_rmse is not None else np.nan, "Pearson_r": np.nan, "Notes": "Hilbert envelope modulation"},
            {"Metric_Category": "RR_Estimation", "Method": "Cross_Spectral_Fused_RIIV_RIAV", "MAE": round(rr_mae, 3) if rr_mae is not None else np.nan, "RMSE": round(rr_rmse, 3) if rr_rmse is not None else np.nan, "Pearson_r": round(rr_pearson_r, 4) if rr_pearson_r is not None else np.nan, "Notes": str(gt["rr_source"])},
        ]
        pd.DataFrame(summary_rows).to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

        dataset_label = f"{gt['dataset_type']} ({folder.name}) | Algorithm: {algorithm}"
        self._generate_validation_figure(
            plot_path=plot_path,
            dataset_label=dataset_label,
            eval_ts=eval_ts,
            gt_hr=gt_hr,
            est_hr=est_hr,
            est_hr_raw=est_hr_raw,
            gt_rr=gt_rr,
            est_rr=est_rr,
            est_rr_riiv=est_rr_riiv,
            est_rr_riav=est_rr_riav,
            hr_mae=hr_mae,
            hr_rmse=hr_rmse,
            hr_raw_mae=hr_raw_mae,
            hr_r=hr_pearson_r,
            hr_bias=hr_mean_bias,
            hr_loa_upper=hr_loa_upper,
            hr_loa_lower=hr_loa_lower,
            rr_mae=rr_mae,
        )

        self._generate_supervisor_diagnostics_figure(
            plot_path=diag_plot_path,
            dataset_label=dataset_label,
            snapshot=mid_snapshot,
            sqi_arr=sqi_arr,
            abs_hr_err=abs_hr_err,
            status_arr=status_arr,
            sqi_r=sqi_error_pearson_r,
            sqi_rho=sqi_error_spearman_rho,
            roi_maes=roi_maes,
            fused_hr_mae=hr_mae,
        )

        if progress_callback:
            progress_callback(100, "Validation complete.")

        return ValidationReport(
            dataset_type=str(gt["dataset_type"]),
            dataset_path=str(folder),
            algorithm=algorithm,
            num_evaluated_windows=len(eval_ts),
            duration_sec=float(eval_ts[-1] - eval_ts[0]),
            hr_mae=hr_mae,
            hr_rmse=hr_rmse,
            hr_pearson_r=hr_pearson_r,
            hr_pearson_p=hr_pearson_p,
            hr_mean_bias=hr_mean_bias,
            hr_loa_upper=hr_loa_upper,
            hr_loa_lower=hr_loa_lower,
            hr_target_passed=bool(hr_mae < CONFIG.TARGET_HR_MAE_BPM),
            hr_raw_mae=hr_raw_mae,
            hr_raw_rmse=hr_raw_rmse,
            hr_raw_pearson_r=hr_raw_pearson_r,
            kalman_mae_improvement_pct=mae_imp_pct,
            kalman_rmse_improvement_pct=rmse_imp_pct,
            rr_mae=rr_mae,
            rr_rmse=rr_rmse,
            rr_pearson_r=rr_pearson_r,
            rr_target_passed=rr_passed,
            rr_reference_source=str(gt["rr_source"]),
            rr_riiv_mae=rr_riiv_mae,
            rr_riiv_rmse=rr_riiv_rmse,
            rr_riav_mae=rr_riav_mae,
            rr_riav_rmse=rr_riav_rmse,
            mean_sqi=float(np.mean(sqi_arr)),
            mean_snr_db=float(np.mean(snr_arr)),
            valid_ratio_pct=valid_ratio_pct,
            sqi_error_pearson_r=sqi_error_pearson_r,
            sqi_error_pearson_p=sqi_error_pearson_p,
            sqi_error_spearman_rho=sqi_error_spearman_rho,
            valid_hr_mae=valid_hr_mae,
            noisy_hr_mae=noisy_hr_mae,
            mean_roi_spread_bpm=float(np.mean(spread_arr)),
            roi_maes=roi_maes,
            timestamps=eval_ts,
            gt_hr=gt_hr,
            est_hr=est_hr,
            est_hr_raw=est_hr_raw,
            gt_rr=gt_rr,
            est_rr=est_rr,
            plot_path=plot_path,
            diagnostics_plot_path=diag_plot_path,
            csv_path=csv_path,
            summary_csv_path=summary_csv_path,
        )

    def _generate_validation_figure(
        self,
        plot_path: Path,
        dataset_label: str,
        eval_ts: np.ndarray,
        gt_hr: np.ndarray,
        est_hr: np.ndarray,
        est_hr_raw: np.ndarray,
        gt_rr: np.ndarray | None,
        est_rr: np.ndarray,
        est_rr_riiv: np.ndarray,
        est_rr_riav: np.ndarray,
        hr_mae: float,
        hr_rmse: float,
        hr_raw_mae: float,
        hr_r: float,
        hr_bias: float,
        hr_loa_upper: float,
        hr_loa_lower: float,
        rr_mae: float | None,
    ) -> None:
        """Render 4-panel primary benchmark figure (Kalman vs Raw, Bland-Altman, Correlation, RR)."""
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
        fig.suptitle(
            f"rPPG Workstation Benchmark Validation — {dataset_label}",
            fontsize=12,
            fontweight="bold",
        )

        # Panel 1: Ground Truth vs Raw FFT vs Adaptive Kalman HR
        ax1 = axes[0, 0]
        ax1.plot(eval_ts, gt_hr, label="Reference Oximeter (GT)", color="#1f77b4", lw=2.0)
        ax1.plot(
            eval_ts,
            est_hr_raw,
            label=f"Unfiltered Raw FFT (MAE={hr_raw_mae:.2f})",
            color="#94a3b8",
            lw=1.1,
            alpha=0.75,
        )
        ax1.plot(
            eval_ts,
            est_hr,
            label=f"Adaptive Kalman (MAE={hr_mae:.2f})",
            color="#d62728",
            lw=1.8,
            ls="--",
        )
        ax1.set_title(
            f"Heart Rate: Kalman vs. Unfiltered (RMSE={hr_rmse:.2f} bpm)",
            fontsize=10,
        )
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Heart Rate (bpm)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=8.0)

        # Panel 2: Bland-Altman Agreement
        ax2 = axes[0, 1]
        mean_hr = 0.5 * (gt_hr + est_hr)
        diff_hr = est_hr - gt_hr
        ax2.scatter(mean_hr, diff_hr, alpha=0.65, s=22, color="#2ca02c", edgecolors="none")
        ax2.axhline(hr_bias, color="#111111", lw=1.5, label=f"Mean Bias: {hr_bias:+.2f} bpm")
        ax2.axhline(hr_loa_upper, color="#d62728", ls="--", lw=1.2, label=f"+1.96 SD: {hr_loa_upper:+.2f}")
        ax2.axhline(hr_loa_lower, color="#d62728", ls="--", lw=1.2, label=f"-1.96 SD: {hr_loa_lower:+.2f}")
        ax2.set_title("Bland-Altman Agreement Analysis (Kalman HR)", fontsize=10)
        ax2.set_xlabel("Mean of Reference & rPPG (bpm)")
        ax2.set_ylabel("Difference: Est - Ref (bpm)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best", fontsize=8)

        # Panel 3: Correlation Plot
        ax3 = axes[1, 0]
        ax3.scatter(gt_hr, est_hr, alpha=0.65, s=22, color="#9467bd", edgecolors="none")
        min_val = float(min(np.min(gt_hr), np.min(est_hr))) - 2.0
        max_val = float(max(np.max(gt_hr), np.max(est_hr))) + 2.0
        ax3.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.2, label="Identity (y = x)")
        ax3.set_xlim(min_val, max_val)
        ax3.set_ylim(min_val, max_val)
        ax3.set_title(f"Correlation Analysis (Pearson r = {hr_r:.3f})", fontsize=10)
        ax3.set_xlabel("Reference HR (bpm)")
        ax3.set_ylabel("Estimated rPPG HR (bpm)")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="best", fontsize=8.5)

        # Panel 4: Respiratory Rate (RIIV vs RIAV vs Fused vs GT)
        ax4 = axes[1, 1]
        if gt_rr is not None and np.any(np.isfinite(gt_rr)):
            ax4.plot(eval_ts, gt_rr, label="Reference RR (rpm)", color="#1f77b4", lw=2.0)
        v_riiv = np.isfinite(est_rr_riiv) & (est_rr_riiv > 4.0)
        if np.any(v_riiv):
            ax4.plot(eval_ts[v_riiv], est_rr_riiv[v_riiv], label="RIIV Only", color="#94a3b8", lw=1.0, ls=":")
        v_riav = np.isfinite(est_rr_riav) & (est_rr_riav > 4.0)
        if np.any(v_riav):
            ax4.plot(eval_ts[v_riav], est_rr_riav[v_riav], label="RIAV Only", color="#2ca02c", lw=1.0, ls="-.")
        v_fused = np.isfinite(est_rr) & (est_rr > 4.0)
        if np.any(v_fused):
            ax4.plot(
                eval_ts[v_fused],
                est_rr[v_fused],
                label="Fused (RIIV + RIAV)",
                color="#ff7f0e",
                lw=1.8,
                ls="--",
            )
        rr_title = (
            f"Respiratory Rate: RIIV vs. RIAV vs. Fused (MAE = {rr_mae:.2f} rpm)"
            if rr_mae is not None
            else "Respiratory Rate Comparison (rpm)"
        )
        ax4.set_title(rr_title, fontsize=10)
        ax4.set_xlabel("Time (s)")
        ax4.set_ylabel("Respiratory Rate (rpm)")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="best", fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(plot_path), dpi=300)
        plt.close(fig)

    def _generate_supervisor_diagnostics_figure(
        self,
        plot_path: Path,
        dataset_label: str,
        snapshot: DSPResult | None,
        sqi_arr: np.ndarray,
        abs_hr_err: np.ndarray,
        status_arr: np.ndarray,
        sqi_r: float,
        sqi_rho: float,
        roi_maes: dict[str, float],
        fused_hr_mae: float,
    ) -> None:
        """
        Render 4-panel deep-dive diagnostic figure addressing:
        1. Multi-ROI time-domain rPPG waveforms (FH, LC, RC, Fused)
        2. Multi-ROI FFT spectra (FH, LC, RC, Fused)
        3. SQI vs. Absolute HR Error correlation & stratified MAE
        4. Separate RIIV vs. RIAV vs. Fused respiratory waveforms
        """
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
        fig.suptitle(
            f"Multi-ROI, SQI Error-Prediction & RIIV/RIAV Diagnostics — {dataset_label}",
            fontsize=11.5,
            fontweight="bold",
        )

        # Panel 1: Multi-ROI Time-Domain rPPG Waveforms
        ax1 = axes[0, 0]
        if snapshot is not None and len(snapshot.time_axis) > 0:
            t = snapshot.time_axis
            colors = {"forehead": "#10b981", "cheek_left": "#38bdf8", "cheek_right": "#f59e0b"}
            labels = {"forehead": "Forehead (FH)", "cheek_left": "Left Cheek (LC)", "cheek_right": "Right Cheek (RC)"}
            for k, sig in snapshot.roi_bvp_signals.items():
                if len(sig) == len(t):
                    w = snapshot.roi_weights.get(k, 0.0)
                    hr_k = snapshot.roi_hrs.get(k, 0.0)
                    ax1.plot(t, sig, lw=1.2, alpha=0.85, color=colors.get(k, "#64748b"),
                             label=f"{labels.get(k, k)} [HR={hr_k:.1f}, w={w:.2f}]")
            ax1.plot(t, snapshot.filtered_bvp_signal, color="#ef4444", lw=2.0, ls="--", label="SNR-Fused BVP")
            ax1.legend(loc="upper right", fontsize=7.5)
        ax1.set_title("Multi-ROI Filtered BVP Waveforms (Time Domain)", fontsize=10)
        ax1.set_xlabel("Relative Time (s)")
        ax1.set_ylabel("Normalized Amp (a.u.)")
        ax1.grid(True, alpha=0.3)

        # Panel 2: Multi-ROI FFT Spectra
        ax2 = axes[0, 1]
        if snapshot is not None and len(snapshot.fft_freqs_hz) > 0:
            f_hz = snapshot.fft_freqs_hz
            colors = {"forehead": "#10b981", "cheek_left": "#38bdf8", "cheek_right": "#f59e0b"}
            for k, psd_k in snapshot.roi_fft_powers.items():
                if len(psd_k) == len(f_hz):
                    snr_k = snapshot.roi_snrs.get(k, 0.0)
                    ax2.plot(f_hz, psd_k, lw=1.2, alpha=0.85, color=colors.get(k, "#64748b"),
                             label=f"{k} (SNR={snr_k:+.1f} dB)")
            ax2.plot(f_hz, snapshot.fft_power, color="#ef4444", lw=2.0, ls="--", label="Adaptive Fused PSD")
            ax2.set_xlim(0.5, 3.5)
            ax2.legend(loc="upper right", fontsize=7.5)
        ax2.set_title("Multi-ROI Power Spectral Density (Frequency Domain)", fontsize=10)
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Normalized PSD")
        ax2.grid(True, alpha=0.3)

        # Panel 3: SQI vs Absolute HR Error (Error Prediction Capability)
        ax3 = axes[1, 0]
        status_colors = {"VALID": "#10b981", "NOISY": "#f59e0b", "INVALID": "#ef4444"}
        for st, col in status_colors.items():
            m = status_arr == st
            if np.any(m):
                mae_st = float(np.mean(abs_hr_err[m]))
                ax3.scatter(
                    sqi_arr[m],
                    abs_hr_err[m],
                    c=col,
                    s=24,
                    alpha=0.75,
                    label=f"{st} (n={np.count_nonzero(m)}, MAE={mae_st:.2f} bpm)",
                )
        if len(sqi_arr) >= 3 and np.std(sqi_arr) > 1e-4:
            slope, intercept = np.polyfit(sqi_arr, abs_hr_err, 1)
            x_line = np.linspace(float(np.min(sqi_arr)), float(np.max(sqi_arr)), 50)
            ax3.plot(x_line, slope * x_line + intercept, "k--", lw=1.3, label="Linear Trend")
        ax3.set_title(
            f"SQI vs. Absolute HR Error (Pearson r={sqi_r:.3f}, Spearman ρ={sqi_rho:.3f})",
            fontsize=9.8,
        )
        ax3.set_xlabel("Signal Quality Index (SQI %)")
        ax3.set_ylabel("|Est HR - Ref HR| (bpm)")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper right", fontsize=7.5)

        # Panel 4: Separate RIIV vs RIAV vs Fused Respiratory Waveforms
        ax4 = axes[1, 1]
        if snapshot is not None and len(snapshot.resp_time_axis) > 0:
            tr = snapshot.resp_time_axis
            ax4.plot(tr, snapshot.riiv_signal, color="#64748b", lw=1.3, ls=":",
                     label=f"RIIV Wave ({snapshot.rr_riiv_bpm:.1f} rpm)")
            ax4.plot(tr, snapshot.riav_signal, color="#10b981", lw=1.3, ls="-.",
                     label=f"RIAV Hilbert Wave ({snapshot.rr_riav_bpm:.1f} rpm)")
            ax4.plot(tr, snapshot.resp_signal, color="#2563eb", lw=2.0,
                     label=f"Fused Resp Wave ({snapshot.rr_fused_bpm:.1f} rpm)")
            ax4.legend(loc="upper right", fontsize=7.5)
        ax4.set_title("Respiratory Decomposition: RIIV vs. RIAV vs. Fused", fontsize=10)
        ax4.set_xlabel("Relative Time (s)")
        ax4.set_ylabel("Normalized Amp (a.u.)")
        ax4.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(plot_path), dpi=300)
        plt.close(fig)
