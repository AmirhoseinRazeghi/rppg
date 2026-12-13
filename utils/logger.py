"""
Real-Time Session Telemetry Logger & Post-Session Laboratory Report Generator (v2.0).

Records frame-by-frame vital sign estimates, per-ROI metrics, separate RIIV/RIAV
respiratory estimates, SQI components, decision policy, experimental scenario tags,
and optional live pulse-oximeter/smartwatch reference values into UTF-8 CSV files.
Automatically computes live session MAE/RMSE when reference values are supplied
and renders two 300-DPI multi-panel diagnostic plots upon session completion.
"""

from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CONFIG
from core.dsp_engine import DSPResult


@dataclass
class SessionSummary:
    """Statistical summary produced when stopping a recorded monitoring session."""

    csv_path: Path
    summary_csv_path: Path | None
    plot_path: Path | None
    roi_plot_path: Path | None
    scenario: str
    total_records: int
    duration_sec: float
    mean_hr_bpm: float
    std_hr_bpm: float
    mean_hr_raw_bpm: float
    std_hr_raw_bpm: float
    mean_rr_rpm: float
    std_rr_rpm: float
    mean_rr_riiv_rpm: float
    mean_rr_riav_rpm: float
    mean_snr_db: float
    mean_sqi: float
    mean_roi_spread_bpm: float
    valid_ratio_pct: float
    hr_kalman_mae: float | None = None
    hr_kalman_rmse: float | None = None
    hr_raw_mae: float | None = None
    rr_fused_mae: float | None = None
    rr_riiv_mae: float | None = None
    rr_riav_mae: float | None = None


class SessionLogger:
    """
    Thread-safe CSV recorder and post-session graphical report generator.
    """

    CSV_HEADERS: tuple[str, ...] = (
        "Timestamp_ISO",
        "Elapsed_Sec",
        "Scenario",
        "Ref_HR_BPM",
        "HR_Raw_BPM",
        "HR_Kalman_BPM",
        "HR_Kalman_Abs_Err",
        "Ref_RR_RPM",
        "RR_RIIV_BPM",
        "RR_RIAV_BPM",
        "RR_Fused_BPM",
        "RR_BPM",
        "SNR_dB",
        "SQI",
        "SQI_Status",
        "Decision_Policy",
        "HR_FH_BPM",
        "HR_LC_BPM",
        "HR_RC_BPM",
        "ROI_Spread_BPM",
        "W_FH",
        "W_LC",
        "W_RC",
        "Motion_Velocity",
        "Valid_Skin_Ratio",
        "Algorithm",
    )

    def __init__(self, reports_dir: str | Path | None = None) -> None:
        self._reports_dir: Path = (
            Path(reports_dir) if reports_dir is not None else CONFIG.DATA_DIR / "reports"
        )
        self._reports_dir.mkdir(parents=True, exist_ok=True)

        self._lock: threading.RLock = threading.RLock()
        self._is_recording: bool = False
        self._csv_path: Path | None = None
        self._file_handle: object | None = None
        self._csv_writer: csv.writer | None = None
        self._start_perf: float = 0.0
        self._last_logged_perf: float = 0.0
        self._min_log_interval_sec: float = 0.20
        self._record_count: int = 0

        self._scenario: str = "Normal_Room_Light"
        self._ref_hr_bpm: float | None = None
        self._ref_rr_bpm: float | None = None

    def set_experiment_context(
        self,
        scenario: str | None = None,
        ref_hr_bpm: float | None = None,
        ref_rr_bpm: float | None = None,
    ) -> None:
        """Update active experimental scenario label and optional ground-truth reference."""
        with self._lock:
            if scenario is not None and scenario.strip():
                self._scenario = scenario.strip()
            self._ref_hr_bpm = ref_hr_bpm if (ref_hr_bpm is not None and ref_hr_bpm > 20.0) else None
            self._ref_rr_bpm = ref_rr_bpm if (ref_rr_bpm is not None and ref_rr_bpm > 4.0) else None

    def is_recording(self) -> bool:
        """Return True if an active CSV recording session is open."""
        with self._lock:
            return self._is_recording

    def get_current_csv_path(self) -> Path | None:
        """Return path to the currently active CSV file, or None."""
        with self._lock:
            return self._csv_path

    def start_session(
        self,
        session_tag: str = "live_session",
        scenario: str | None = None,
    ) -> Path:
        """Open a new timestamped CSV log file and start recording."""
        with self._lock:
            if self._is_recording:
                self.stop_session(generate_plot=False)

            if scenario is not None and scenario.strip():
                self._scenario = scenario.strip()

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_tag = "".join(
                ch if (ch.isalnum() or ch in ("_", "-")) else "_"
                for ch in f"{session_tag}_{self._scenario}".strip()
            ) or "session"
            csv_path = self._reports_dir / f"rppg_{safe_tag}_{stamp}.csv"

            fh = open(csv_path, mode="w", newline="", encoding="utf-8-sig")
            writer = csv.writer(fh)
            writer.writerow(self.CSV_HEADERS)
            fh.flush()

            self._csv_path = csv_path
            self._file_handle = fh
            self._csv_writer = writer
            self._start_perf = time.perf_counter()
            self._last_logged_perf = 0.0
            self._record_count = 0
            self._is_recording = True
            return csv_path

    def log_result(self, result: DSPResult) -> bool:
        """
        Append one telemetry row to the active CSV file if recording is enabled
        and at least `min_log_interval_sec` has elapsed since the previous row.
        """
        with self._lock:
            if (
                not self._is_recording
                or self._csv_writer is None
                or self._file_handle is None
            ):
                return False

            if not result.hr_ready:
                return False

            now_perf = time.perf_counter()
            if (
                self._record_count > 0
                and (now_perf - self._last_logged_perf) < self._min_log_interval_sec
            ):
                return False

            elapsed = now_perf - self._start_perf
            iso_now = datetime.now().isoformat(timespec="milliseconds")

            ref_hr_str = f"{self._ref_hr_bpm:.2f}" if self._ref_hr_bpm is not None else ""
            hr_err_str = (
                f"{abs(result.hr_kalman_bpm - self._ref_hr_bpm):.2f}"
                if self._ref_hr_bpm is not None
                else ""
            )
            ref_rr_str = f"{self._ref_rr_bpm:.2f}" if self._ref_rr_bpm is not None else ""

            fh_hr = result.roi_hrs.get("forehead", 0.0)
            lc_hr = result.roi_hrs.get("cheek_left", 0.0)
            rc_hr = result.roi_hrs.get("cheek_right", 0.0)

            row = [
                iso_now,
                f"{elapsed:.3f}",
                self._scenario,
                ref_hr_str,
                f"{result.hr_raw_bpm:.2f}",
                f"{result.hr_kalman_bpm:.2f}",
                hr_err_str,
                ref_rr_str,
                f"{result.rr_riiv_bpm:.2f}" if result.rr_ready else "0.00",
                f"{result.rr_riav_bpm:.2f}" if result.rr_ready else "0.00",
                f"{result.rr_fused_bpm:.2f}" if result.rr_ready else "0.00",
                f"{result.rr_bpm:.2f}" if result.rr_ready else "0.00",
                f"{result.snr_db:.2f}",
                f"{result.sqi:.1f}",
                result.sqi_status,
                result.decision_policy,
                f"{fh_hr:.2f}" if fh_hr > 0 else "",
                f"{lc_hr:.2f}" if lc_hr > 0 else "",
                f"{rc_hr:.2f}" if rc_hr > 0 else "",
                f"{result.roi_agreement_bpm:.2f}",
                f"{result.roi_weights.get('forehead', 0.0):.3f}",
                f"{result.roi_weights.get('cheek_left', 0.0):.3f}",
                f"{result.roi_weights.get('cheek_right', 0.0):.3f}",
                f"{result.motion_velocity:.4f}",
                f"{result.valid_skin_ratio:.4f}",
                result.algorithm,
            ]
            self._csv_writer.writerow(row)
            self._record_count += 1
            self._last_logged_perf = now_perf

            if self._record_count % 10 == 0:
                self._file_handle.flush()

            return True

    def stop_session(self, generate_plot: bool = True) -> SessionSummary | None:
        """
        Close the active CSV file, compute session statistics (including live
        MAE/RMSE if reference HR/RR was provided), and render 300-DPI charts.
        """
        with self._lock:
            if not self._is_recording or self._csv_path is None:
                return None

            csv_path = self._csv_path
            scenario = self._scenario
            try:
                if self._file_handle is not None:
                    self._file_handle.flush()
                    self._file_handle.close()
            except Exception:
                pass

            self._file_handle = None
            self._csv_writer = None
            self._is_recording = False
            self._csv_path = None

        if not csv_path.exists():
            return None

        try:
            df = pd.read_csv(csv_path)
        except Exception:
            return None

        if df.empty:
            return SessionSummary(
                csv_path=csv_path,
                summary_csv_path=None,
                plot_path=None,
                roi_plot_path=None,
                scenario=scenario,
                total_records=0,
                duration_sec=0.0,
                mean_hr_bpm=0.0,
                std_hr_bpm=0.0,
                mean_hr_raw_bpm=0.0,
                std_hr_raw_bpm=0.0,
                mean_rr_rpm=0.0,
                std_rr_rpm=0.0,
                mean_rr_riiv_rpm=0.0,
                mean_rr_riav_rpm=0.0,
                mean_snr_db=0.0,
                mean_sqi=0.0,
                mean_roi_spread_bpm=0.0,
                valid_ratio_pct=0.0,
            )

        elapsed_arr = df["Elapsed_Sec"].to_numpy(dtype=np.float64)
        hr_kalman = df["HR_Kalman_BPM"].to_numpy(dtype=np.float64)
        hr_raw = df["HR_Raw_BPM"].to_numpy(dtype=np.float64)
        rr_arr = df["RR_BPM"].to_numpy(dtype=np.float64)
        rr_riiv = df["RR_RIIV_BPM"].to_numpy(dtype=np.float64)
        rr_riav = df["RR_RIAV_BPM"].to_numpy(dtype=np.float64)
        snr_arr = df["SNR_dB"].to_numpy(dtype=np.float64)
        sqi_arr = df["SQI"].to_numpy(dtype=np.float64)
        spread_arr = df["ROI_Spread_BPM"].to_numpy(dtype=np.float64)
        status_series = df["SQI_Status"].astype(str)

        valid_hr = hr_kalman[hr_kalman > 20.0]
        valid_hr_raw = hr_raw[hr_raw > 20.0]
        valid_rr = rr_arr[rr_arr > 4.0]
        valid_riiv = rr_riiv[rr_riiv > 4.0]
        valid_riav = rr_riav[rr_riav > 4.0]
        valid_pct = float(np.mean(status_series == "VALID") * 100.0)

        # Optional ground-truth MAE/RMSE calculation when reference was entered
        hr_kalman_mae: float | None = None
        hr_kalman_rmse: float | None = None
        hr_raw_mae: float | None = None
        if "Ref_HR_BPM" in df.columns:
            ref_hr = pd.to_numeric(df["Ref_HR_BPM"], errors="coerce").to_numpy(dtype=np.float64)
            m_hr = np.isfinite(ref_hr) & (ref_hr > 20.0) & (hr_kalman > 20.0)
            if np.any(m_hr):
                diff_k = hr_kalman[m_hr] - ref_hr[m_hr]
                diff_r = hr_raw[m_hr] - ref_hr[m_hr]
                hr_kalman_mae = float(np.mean(np.abs(diff_k)))
                hr_kalman_rmse = float(np.sqrt(np.mean(diff_k ** 2)))
                hr_raw_mae = float(np.mean(np.abs(diff_r)))

        rr_fused_mae: float | None = None
        rr_riiv_mae: float | None = None
        rr_riav_mae: float | None = None
        if "Ref_RR_RPM" in df.columns:
            ref_rr = pd.to_numeric(df["Ref_RR_RPM"], errors="coerce").to_numpy(dtype=np.float64)
            m_rr = np.isfinite(ref_rr) & (ref_rr > 4.0) & (rr_arr > 4.0)
            if np.any(m_rr):
                rr_fused_mae = float(np.mean(np.abs(rr_arr[m_rr] - ref_rr[m_rr])))
                m_iv = m_rr & (rr_riiv > 4.0)
                if np.any(m_iv):
                    rr_riiv_mae = float(np.mean(np.abs(rr_riiv[m_iv] - ref_rr[m_iv])))
                m_av = m_rr & (rr_riav > 4.0)
                if np.any(m_av):
                    rr_riav_mae = float(np.mean(np.abs(rr_riav[m_av] - ref_rr[m_av])))

        summary_csv_path = csv_path.with_name(csv_path.stem + "_summary.csv")
        summary_table = pd.DataFrame(
            [
                {
                    "Scenario": scenario,
                    "Algorithm": str(df["Algorithm"].iloc[-1]),
                    "Duration_Sec": round(float(elapsed_arr[-1] - elapsed_arr[0]) if len(elapsed_arr) > 1 else 0.0, 2),
                    "Records": len(df),
                    "Mean_HR_Kalman": round(float(np.mean(valid_hr)), 2) if len(valid_hr) else 0.0,
                    "Std_HR_Kalman": round(float(np.std(valid_hr)), 2) if len(valid_hr) else 0.0,
                    "Std_HR_Raw": round(float(np.std(valid_hr_raw)), 2) if len(valid_hr_raw) else 0.0,
                    "HR_Kalman_MAE": round(hr_kalman_mae, 2) if hr_kalman_mae is not None else np.nan,
                    "HR_Raw_MAE": round(hr_raw_mae, 2) if hr_raw_mae is not None else np.nan,
                    "Mean_RR_Fused": round(float(np.mean(valid_rr)), 2) if len(valid_rr) else 0.0,
                    "Mean_RR_RIIV": round(float(np.mean(valid_riiv)), 2) if len(valid_riiv) else 0.0,
                    "Mean_RR_RIAV": round(float(np.mean(valid_riav)), 2) if len(valid_riav) else 0.0,
                    "RR_Fused_MAE": round(rr_fused_mae, 2) if rr_fused_mae is not None else np.nan,
                    "Mean_SNR_dB": round(float(np.mean(snr_arr)), 2),
                    "Mean_SQI": round(float(np.mean(sqi_arr)), 1),
                    "Mean_ROI_Spread_BPM": round(float(np.mean(spread_arr)), 2),
                    "VALID_Ratio_Pct": round(valid_pct, 1),
                }
            ]
        )
        summary_table.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

        plot_path: Path | None = None
        roi_plot_path: Path | None = None
        if generate_plot and len(df) >= 3:
            plot_path = csv_path.with_suffix(".png")
            roi_plot_path = csv_path.with_name(csv_path.stem + "_multi_roi.png")
            self._render_session_plot(df, plot_path)
            self._render_multi_roi_session_plot(df, roi_plot_path)

        return SessionSummary(
            csv_path=csv_path,
            summary_csv_path=summary_csv_path,
            plot_path=plot_path,
            roi_plot_path=roi_plot_path,
            scenario=scenario,
            total_records=len(df),
            duration_sec=float(elapsed_arr[-1] - elapsed_arr[0]) if len(elapsed_arr) > 1 else 0.0,
            mean_hr_bpm=float(np.mean(valid_hr)) if len(valid_hr) > 0 else 0.0,
            std_hr_bpm=float(np.std(valid_hr)) if len(valid_hr) > 0 else 0.0,
            mean_hr_raw_bpm=float(np.mean(valid_hr_raw)) if len(valid_hr_raw) > 0 else 0.0,
            std_hr_raw_bpm=float(np.std(valid_hr_raw)) if len(valid_hr_raw) > 0 else 0.0,
            mean_rr_rpm=float(np.mean(valid_rr)) if len(valid_rr) > 0 else 0.0,
            std_rr_rpm=float(np.std(valid_rr)) if len(valid_rr) > 0 else 0.0,
            mean_rr_riiv_rpm=float(np.mean(valid_riiv)) if len(valid_riiv) > 0 else 0.0,
            mean_rr_riav_rpm=float(np.mean(valid_riav)) if len(valid_riav) > 0 else 0.0,
            mean_snr_db=float(np.mean(snr_arr)),
            mean_sqi=float(np.mean(sqi_arr)),
            mean_roi_spread_bpm=float(np.mean(spread_arr)),
            valid_ratio_pct=valid_pct,
            hr_kalman_mae=hr_kalman_mae,
            hr_kalman_rmse=hr_kalman_rmse,
            hr_raw_mae=hr_raw_mae,
            rr_fused_mae=rr_fused_mae,
            rr_riiv_mae=rr_riiv_mae,
            rr_riav_mae=rr_riav_mae,
        )

    def _render_session_plot(self, df: pd.DataFrame, plot_path: Path) -> None:
        """Render 4-panel laboratory session report chart at 300 DPI."""
        t = df["Elapsed_Sec"].to_numpy(dtype=np.float64)
        hr_raw = df["HR_Raw_BPM"].to_numpy(dtype=np.float64)
        hr_kal = df["HR_Kalman_BPM"].to_numpy(dtype=np.float64)
        rr = df["RR_BPM"].to_numpy(dtype=np.float64)
        rr_riiv = df["RR_RIIV_BPM"].to_numpy(dtype=np.float64)
        rr_riav = df["RR_RIAV_BPM"].to_numpy(dtype=np.float64)
        sqi = df["SQI"].to_numpy(dtype=np.float64)
        snr = df["SNR_dB"].to_numpy(dtype=np.float64)
        motion = df["Motion_Velocity"].to_numpy(dtype=np.float64)
        algo = str(df["Algorithm"].iloc[-1])
        scenario = str(df["Scenario"].iloc[-1]) if "Scenario" in df.columns else "Live"

        fig, axes = plt.subplots(4, 1, figsize=(12.5, 10.5), sharex=True, dpi=300)
        fig.suptitle(
            f"rPPG Vital Signs Workstation — Session Report [{scenario} | {algo}]",
            fontsize=12,
            fontweight="bold",
        )

        # 1. HR Raw vs Kalman vs optional Reference
        axes[0].plot(t, hr_raw, color="#7f7f7f", alpha=0.55, lw=1.1, label="Raw Spectral HR (bpm)")
        axes[0].plot(t, hr_kal, color="#d62728", lw=2.0, label="Adaptive Kalman HR (bpm)")
        if "Ref_HR_BPM" in df.columns:
            ref_hr = pd.to_numeric(df["Ref_HR_BPM"], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isfinite(ref_hr)):
                axes[0].plot(t, ref_hr, color="#1f77b4", lw=1.6, ls="--", label="Reference HR (bpm)")
        axes[0].set_ylabel("HR (bpm)")
        axes[0].set_title("Heart Rate: Adaptive Kalman vs. Unfiltered Raw FFT", fontsize=9.5)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8.0)

        # 2. RR RIIV vs RIAV vs Fused vs optional Reference
        rr_mask = rr > 4.0
        if np.any(rr_mask):
            m_iv = rr_riiv > 4.0
            if np.any(m_iv):
                axes[1].plot(t[m_iv], rr_riiv[m_iv], color="#94a3b8", lw=1.0, ls=":", label="RIIV Only (rpm)")
            m_av = rr_riav > 4.0
            if np.any(m_av):
                axes[1].plot(t[m_av], rr_riav[m_av], color="#2ca02c", lw=1.0, ls="-.", label="RIAV Only (rpm)")
            axes[1].plot(t[rr_mask], rr[rr_mask], color="#1f77b4", lw=1.9, label="Fused RR (RIIV+RIAV)")
        if "Ref_RR_RPM" in df.columns:
            ref_rr = pd.to_numeric(df["Ref_RR_RPM"], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isfinite(ref_rr)):
                axes[1].plot(t, ref_rr, color="#ff7f0e", lw=1.6, ls="--", label="Reference RR (rpm)")
        axes[1].set_ylabel("RR (rpm)")
        axes[1].set_title("Respiratory Rate: Separate RIIV & RIAV vs. Fused Output", fontsize=9.5)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8.0)

        # 3. SQI & SNR
        ax3_twin = axes[2].twinx()
        l1 = axes[2].plot(t, sqi, color="#2ca02c", lw=1.6, label="SQI (0-100)")
        axes[2].axhline(CONFIG.SQI_VALID_THRESHOLD, color="#2ca02c", ls=":", lw=1.0, label="VALID Threshold")
        l2 = ax3_twin.plot(t, snr, color="#9467bd", lw=1.3, ls="--", label="Spectral SNR (dB)")
        axes[2].set_ylabel("SQI (%)")
        ax3_twin.set_ylabel("SNR (dB)")
        axes[2].set_ylim(0, 105)
        axes[2].set_title("Signal Quality Index (SQI) & Spectral SNR", fontsize=9.5)
        axes[2].grid(True, alpha=0.3)
        lines = l1 + l2
        labels = [line.get_label() for line in lines]
        axes[2].legend(lines, labels, loc="upper right", fontsize=8.0)

        # 4. Head Motion
        axes[3].plot(t, motion, color="#ff7f0e", lw=1.5, label="Head Velocity (IOD/s)")
        axes[3].axhline(
            CONFIG.MOTION_WARN_THRESHOLD,
            color="#d62728",
            ls="--",
            lw=1.1,
            label=f"Motion Threshold ({CONFIG.MOTION_WARN_THRESHOLD} IOD/s)",
        )
        axes[3].set_ylabel("Motion (IOD/s)")
        axes[3].set_xlabel("Elapsed Time (seconds)")
        axes[3].set_title("Normalized Head Motion Artifact Metric", fontsize=9.5)
        axes[3].grid(True, alpha=0.3)
        axes[3].legend(loc="upper right", fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(plot_path), dpi=300)
        plt.close(fig)

    def _render_multi_roi_session_plot(self, df: pd.DataFrame, plot_path: Path) -> None:
        """Render 3-panel Multi-ROI discrepancy and adaptive fusion weights chart at 300 DPI."""
        t = df["Elapsed_Sec"].to_numpy(dtype=np.float64)
        hr_kal = df["HR_Kalman_BPM"].to_numpy(dtype=np.float64)
        hr_fh = pd.to_numeric(df["HR_FH_BPM"], errors="coerce").to_numpy(dtype=np.float64)
        hr_lc = pd.to_numeric(df["HR_LC_BPM"], errors="coerce").to_numpy(dtype=np.float64)
        hr_rc = pd.to_numeric(df["HR_RC_BPM"], errors="coerce").to_numpy(dtype=np.float64)
        spread = df["ROI_Spread_BPM"].to_numpy(dtype=np.float64)
        w_fh = df["W_FH"].to_numpy(dtype=np.float64)
        w_lc = df["W_LC"].to_numpy(dtype=np.float64)
        w_rc = df["W_RC"].to_numpy(dtype=np.float64)

        fig, axes = plt.subplots(3, 1, figsize=(12.5, 9.0), sharex=True, dpi=300)
        fig.suptitle(
            "Multi-ROI Regional HR Comparison & Adaptive SNR Fusion Weights",
            fontsize=12,
            fontweight="bold",
        )

        axes[0].plot(t, hr_fh, color="#10b981", lw=1.3, label="Forehead HR (bpm)")
        axes[0].plot(t, hr_lc, color="#38bdf8", lw=1.3, label="Left Cheek HR (bpm)")
        axes[0].plot(t, hr_rc, color="#f59e0b", lw=1.3, label="Right Cheek HR (bpm)")
        axes[0].plot(t, hr_kal, color="#ef4444", lw=2.0, ls="--", label="Fused Kalman HR (bpm)")
        axes[0].set_ylabel("HR (bpm)")
        axes[0].set_title("Independent Regional Heart Rate Trajectories", fontsize=9.5)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="upper right", fontsize=8.0)

        axes[1].plot(t, w_fh, color="#10b981", lw=1.5, label="Weight: Forehead")
        axes[1].plot(t, w_lc, color="#38bdf8", lw=1.5, label="Weight: Left Cheek")
        axes[1].plot(t, w_rc, color="#f59e0b", lw=1.5, label="Weight: Right Cheek")
        axes[1].set_ylabel("Fusion Weight")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].set_title("SNR-Adaptive Spatial Fusion Weights (Automatic Shadow Attenuation)", fontsize=9.5)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="upper right", fontsize=8.0)

        axes[2].plot(t, spread, color="#8b5cf6", lw=1.5, label="Weighted Multi-ROI Spread (bpm)")
        axes[2].axhline(CONFIG.ROI_AGREEMENT_TOLERANCE_BPM, color="#10b981", ls="--", lw=1.1, label="Consensus Tolerance")
        axes[2].set_ylabel("Spread (bpm)")
        axes[2].set_xlabel("Elapsed Time (seconds)")
        axes[2].set_title("Inter-Region Frequency Discrepancy", fontsize=9.5)
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(loc="upper right", fontsize=8.0)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(plot_path), dpi=300)
        plt.close(fig)
