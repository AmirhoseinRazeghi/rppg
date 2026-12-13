"""
Streamlit Cloud Web Interface for Contactless rPPG Vital Signs Workstation (v2.0).

Provides an interactive, browser-accessible evaluation dashboard powered directly
by the core `MultiROIExtractor`, `DSPEngine`, `BenchmarkValidator`, and
`SessionLogger` modules without requiring local desktop installation.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import CONFIG
from core.dsp_engine import AlgorithmType, DSPEngine, DSPResult
from core.roi_extractor import MultiROIExtractor, ROIExtractionResult, ROIRegionData
from core.validator import BenchmarkValidator
from core.video_source import DatasetVideoSource
from utils.logger import SessionLogger

st.set_page_config(
    page_title="rPPG Vital Signs Workstation v2.0",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    .metric-card {
        background-color: #111827;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .metric-title {
        font-size: 0.82rem;
        color: #94a3b8;
        font-weight: 700;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 4px 0;
    }
    .metric-sub {
        font-size: 0.80rem;
        color: #cbd5e1;
    }
    .rtl-box {
        direction: rtl;
        text-align: right;
        background-color: #111827;
        border: 1px solid #1e293b;
        border-right: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 16px;
        line-height: 1.8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_metric_cards(res: DSPResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    sqi_color = (
        "#10b981"
        if res.sqi_status == "VALID"
        else ("#f59e0b" if res.sqi_status == "NOISY" else "#ef4444")
    )
    with c1:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 4px solid #10b981;">
                <div class="metric-title">HEART RATE (KALMAN)</div>
                <div class="metric-value" style="color: #10b981;">{res.hr_kalman_bpm:.1f} <span style="font-size:0.9rem;">BPM</span></div>
                <div class="metric-sub">Raw FFT: {res.hr_raw_bpm:.1f} bpm | {res.dominant_freq_hz:.2f} Hz</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        rr_txt = f"{res.rr_bpm:.1f}" if res.rr_ready else "--.-"
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 4px solid #38bdf8;">
                <div class="metric-title">RESPIRATORY RATE</div>
                <div class="metric-value" style="color: #38bdf8;">{rr_txt} <span style="font-size:0.9rem;">RPM</span></div>
                <div class="metric-sub">RIIV: {res.rr_riiv_bpm:.1f} | RIAV: {res.rr_riav_bpm:.1f} rpm</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 4px solid #a855f7;">
                <div class="metric-title">SPECTRAL SNR</div>
                <div class="metric-value" style="color: #a855f7;">{res.snr_db:+.1f} <span style="font-size:0.9rem;">dB</span></div>
                <div class="metric-sub">Algorithm: {res.algorithm} | Buffer: {res.buffer_duration_sec:.1f}s</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left: 4px solid {sqi_color};">
                <div class="metric-title">SIGNAL QUALITY (SQI)</div>
                <div class="metric-value" style="color: {sqi_color};">{res.sqi:.1f}% <span style="font-size:0.85rem;">[{res.sqi_status}]</span></div>
                <div class="metric-sub">Policy: {res.decision_policy} | Spread: {res.roi_agreement_bpm:.1f} bpm</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_dsp_snapshot_figure(res: DSPResult) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), dpi=160)
    fig.patch.set_facecolor("#0d131f")
    for ax in axes.flat:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, alpha=0.2, color="#64748b")

    # 1. Multi-ROI & Fused BVP Waveforms
    ax1 = axes[0, 0]
    t = res.time_axis
    if len(t) > 0:
        colors = {"forehead": "#10b981", "cheek_left": "#38bdf8", "cheek_right": "#f59e0b"}
        for k, sig in res.roi_bvp_signals.items():
            if len(sig) == len(t):
                ax1.plot(t, sig, lw=1.1, alpha=0.85, color=colors.get(k, "#94a3b8"), label=f"{k} ({res.roi_hrs.get(k, 0):.1f} bpm)")
        ax1.plot(t, res.filtered_bvp_signal, color="#f43f5e", lw=2.0, ls="--", label="SNR-Fused BVP")
        ax1.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", labelcolor="#e2e8f0")
    ax1.set_title("Multi-ROI Filtered BVP Waveforms (Time Domain)", fontsize=10)
    ax1.set_xlabel("Relative Time (s)")
    ax1.set_ylabel("Normalized Amp (a.u.)")

    # 2. Multi-ROI & Fused FFT Spectrum
    ax2 = axes[0, 1]
    f_hz = res.fft_freqs_hz
    if len(f_hz) > 0:
        colors = {"forehead": "#10b981", "cheek_left": "#38bdf8", "cheek_right": "#f59e0b"}
        for k, psd_k in res.roi_fft_powers.items():
            if len(psd_k) == len(f_hz):
                ax2.plot(f_hz, psd_k, lw=1.1, alpha=0.85, color=colors.get(k, "#94a3b8"), label=f"{k} (SNR {res.roi_snrs.get(k, 0):+.1f} dB)")
        ax2.plot(f_hz, res.fft_power, color="#c084fc", lw=2.0, label=f"Fused PSD ({res.dominant_freq_hz*60:.1f} bpm)")
        ax2.axvline(res.dominant_freq_hz, color="#f43f5e", ls="--", lw=1.3)
        ax2.set_xlim(0.5, 3.8)
        ax2.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", labelcolor="#e2e8f0")
    ax2.set_title("FFT Power Spectral Density (0.70 - 3.50 Hz Passband)", fontsize=10)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Normalized PSD")

    # 3. Respiratory Decomposition (RIIV vs RIAV vs Fused)
    ax3 = axes[1, 0]
    tr = res.resp_time_axis
    if res.rr_ready and len(tr) > 0:
        ax3.plot(tr, res.riiv_signal, color="#94a3b8", lw=1.2, ls=":", label=f"RIIV ({res.rr_riiv_bpm:.1f} rpm)")
        ax3.plot(tr, res.riav_signal, color="#10b981", lw=1.2, ls="-.", label=f"RIAV Hilbert ({res.rr_riav_bpm:.1f} rpm)")
        ax3.plot(tr, res.resp_signal, color="#38bdf8", lw=2.0, label=f"Fused Resp ({res.rr_fused_bpm:.1f} rpm)")
        ax3.legend(loc="upper right", fontsize=7.5, facecolor="#0f172a", labelcolor="#e2e8f0")
    ax3.set_title("Respiratory Wave Decomposition (RIIV vs. RIAV vs. Fused)", fontsize=10)
    ax3.set_xlabel("Relative Time (s)")
    ax3.set_ylabel("Normalized Amp (a.u.)")

    # 4. SQI Component Breakdown & Adaptive ROI Weights
    ax4 = axes[1, 1]
    comp = res.sqi_components
    wts = res.roi_weights
    labels = ["SNR\nScore", "ROI\nConsensus", "Head\nStability", "Skin\nCoverage", "W: FH", "W: LC", "W: RC"]
    vals = [
        comp.get("s_snr", 0.0),
        comp.get("s_roi", 0.0),
        comp.get("s_motion", 0.0),
        comp.get("s_skin", 0.0),
        wts.get("forehead", 0.0) * 100.0,
        wts.get("cheek_left", 0.0) * 100.0,
        wts.get("cheek_right", 0.0) * 100.0,
    ]
    bar_colors = ["#a855f7", "#38bdf8", "#10b981", "#22d3ee", "#f59e0b", "#fbbf24", "#fcd34d"]
    bars = ax4.bar(labels, vals, color=bar_colors, width=0.58)
    ax4.set_ylim(0, 115)
    for b, v in zip(bars, vals):
        ax4.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax4.set_title("SQI Sub-Scores & SNR-Adaptive ROI Fusion Weights (%)", fontsize=10)
    ax4.set_ylabel("Percentage (%)")

    plt.tight_layout()
    return fig


def _run_synthetic_simulation(
    true_hr_bpm: float,
    true_rr_rpm: float,
    scenario: str,
    algorithm: AlgorithmType,
    duration_sec: float = 18.0,
) -> tuple[DSPResult, pd.DataFrame, bytes | None, bytes | None]:
    dsp = DSPEngine(target_fs=30.0, algorithm=algorithm)
    tmp_dir = Path(tempfile.mkdtemp(prefix="rppg_sim_"))
    logger = SessionLogger(reports_dir=tmp_dir)
    logger.set_experiment_context(scenario=scenario, ref_hr_bpm=true_hr_bpm, ref_rr_bpm=true_rr_rpm)
    logger.start_session(session_tag=f"web_sim_{algorithm}")

    fs = 30.0
    hr_hz = true_hr_bpm / 60.0
    rr_hz = true_rr_rpm / 60.0
    rng = np.random.default_rng(101)
    poly = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], dtype=np.int32)

    last_res: DSPResult | None = None
    total_steps = int(duration_sec * fs)
    for i in range(total_steps):
        t = i / fs
        resp_mod = 1.0 + 0.25 * np.sin(2.0 * np.pi * rr_hz * t)
        pulse = resp_mod * np.sin(2.0 * np.pi * hr_hz * t)
        resp_base = 0.004 * np.sin(2.0 * np.pi * rr_hz * t)

        noise_fh, noise_lc, noise_rc = 0.03, 0.04, 0.04
        rc_pulse = pulse
        motion_v = 0.03
        skin_ratio = 0.92

        if scenario == "Shadowed_Right_Cheek":
            # Right cheek shadowed & oscillating at wrong frequency (108 bpm)
            rc_pulse = 0.25 * np.sin(2.0 * np.pi * (108.0 / 60.0) * t)
            noise_rc = 0.26
            skin_ratio = 0.74
        elif scenario == "Poor_Lighting":
            noise_fh, noise_lc, noise_rc = 0.14, 0.15, 0.16
            skin_ratio = 0.52
        elif scenario == "Intermittent_Head_Motion":
            if 7.0 <= t <= 10.5:
                motion_v = 0.42
                noise_fh, noise_lc, noise_rc = 0.24, 0.25, 0.25

        rgb_fh = np.array([142.0, 116.0 * (1.0 - 0.0042 * pulse - resp_base), 96.0]) + rng.normal(0, noise_fh, 3)
        rgb_lc = np.array([139.0, 114.0 * (1.0 - 0.0040 * pulse - resp_base), 95.0]) + rng.normal(0, noise_lc, 3)
        rgb_rc = np.array([136.0, 111.0 * (1.0 - 0.0039 * rc_pulse - resp_base), 93.0]) + rng.normal(0, noise_rc, 3)

        ext = ROIExtractionResult(
            face_detected=True,
            timestamp=t,
            forehead=ROIRegionData("forehead", rgb_fh, 620, 660, 0.94, True, poly),
            cheek_left=ROIRegionData("cheek_left", rgb_lc, 460, 500, 0.92, True, poly),
            cheek_right=ROIRegionData("cheek_right", rgb_rc, 430, 500, 0.86, True, poly),
            fused_rgb=0.4 * rgb_fh + 0.3 * rgb_lc + 0.3 * rgb_rc,
            total_valid_pixels=1510,
            overall_valid_ratio=skin_ratio,
            motion_velocity=motion_v,
            inter_ocular_px=86.0,
        )
        last_res = dsp.process_extraction(ext)
        logger.log_result(last_res)

    summary = logger.stop_session(generate_plot=True)
    assert last_res is not None and summary is not None
    df = pd.read_csv(summary.csv_path)
    plot_bytes = summary.plot_path.read_bytes() if (summary.plot_path and summary.plot_path.exists()) else None
    roi_plot_bytes = summary.roi_plot_path.read_bytes() if (summary.roi_plot_path and summary.roi_plot_path.exists()) else None
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return last_res, df, plot_bytes, roi_plot_bytes


def _rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def main() -> None:
    st.title("🫀 Contactless rPPG Vital Signs Workstation (v2.0)")
    st.caption(
        "Real-Time Biomedical DSP Pipeline: MediaPipe Multi-ROI Skin Extraction • "
        "POS / CHROM • Zero-Phase Butterworth • RIIV + Hilbert RIAV • FPS-Invariant Kalman"
    )

    st.markdown(
        """
        <div class="rtl-box">
            <strong>سامانه غیرتماسی پایش ضربان قلب (HR) و نرخ تنفس (RR) مبتنی بر بینایی ماشین و پردازش سیگنال (نسخه ۲.۰)</strong><br>
            این نسخه تحت وب مستقیماً از هسته پردازشی پروژه (<code>MultiROIExtractor</code>، <code>DSPEngine</code> و <code>BenchmarkValidator</code>) استفاده می‌کند.
            از تب‌های زیر می‌توانید <strong>شبیه‌ساز تعاملی Multi-ROI</strong> را با یک کلیک اجرا کنید، یک <strong>ویدیوی واقعی چهره</strong> آپلود نمایید یا <strong>اعتبارسنجی دیتاست مرجع</strong> را آزمایش کنید.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("⚙️ DSP Pipeline Settings")
        algorithm: AlgorithmType = st.selectbox("rPPG Extraction Algorithm", ["POS", "CHROM"], index=0)  # type: ignore[assignment]
        st.markdown("---")
        st.markdown(
            f"""
            **Pipeline Specifications:**
            - **Resampling Grid:** Cubic Spline @ `{CONFIG.TARGET_FS:.0f} Hz`
            - **HR Bandpass:** Butterworth Ord-{CONFIG.HR_FILTER_ORDER} `[{CONFIG.HR_BAND_HZ[0]}–{CONFIG.HR_BAND_HZ[1]} Hz]`
            - **RR Bandpass:** Butterworth Ord-{CONFIG.RR_FILTER_ORDER} `[{CONFIG.RR_BAND_HZ[0]}–{CONFIG.RR_BAND_HZ[1]} Hz]`
            - **FFT Length:** `{CONFIG.N_FFT}` pts (`~0.44 bpm/bin`)
            - **SQI Formula:** `0.50·SNR + 0.25·ROI + 0.15·Motion + 0.10·Skin`
            """
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "🧪 1. Instant Interactive Demo (شبیه‌ساز زنده)",
            "🎥 2. Analyze Face Video (آپلود ویدیو)",
            "📊 3. Scientific Benchmark Validator (اعتبارسنجی دیتاست)",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Instant Interactive Physiological Demo
    # -----------------------------------------------------------------------
    with tab1:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            sim_hr = st.slider("Simulated True Heart Rate (BPM)", 50.0, 155.0, 78.0, 0.5)
        with col_b:
            sim_rr = st.slider("Simulated True Respiratory Rate (RPM)", 10.0, 28.0, 16.0, 0.5)
        with col_c:
            sim_scenario = st.selectbox(
                "Test Condition Scenario",
                [
                    "Normal_Room_Light",
                    "Shadowed_Right_Cheek",
                    "Poor_Lighting",
                    "Intermittent_Head_Motion",
                ],
            )

        if st.button("▶️ Run DSP & Multi-ROI Simulation", type="primary", use_container_width=True):
            with st.spinner("Running 30 Hz Cubic-Spline Resampling, Multi-ROI FFT, Hilbert RIAV & Kalman Filter..."):
                res, df, plot_bytes, roi_plot_bytes = _run_synthetic_simulation(
                    true_hr_bpm=sim_hr,
                    true_rr_rpm=sim_rr,
                    scenario=sim_scenario,
                    algorithm=algorithm,
                )

            _render_metric_cards(res)

            roi_table = pd.DataFrame(
                [
                    {
                        "Facial Region": "Forehead (FH)",
                        "Estimated HR (bpm)": res.roi_hrs.get("forehead", np.nan),
                        "Spectral SNR (dB)": res.roi_snrs.get("forehead", np.nan),
                        "Adaptive Fusion Weight": res.roi_weights.get("forehead", np.nan),
                    },
                    {
                        "Facial Region": "Left Cheek (LC)",
                        "Estimated HR (bpm)": res.roi_hrs.get("cheek_left", np.nan),
                        "Spectral SNR (dB)": res.roi_snrs.get("cheek_left", np.nan),
                        "Adaptive Fusion Weight": res.roi_weights.get("cheek_left", np.nan),
                    },
                    {
                        "Facial Region": "Right Cheek (RC)",
                        "Estimated HR (bpm)": res.roi_hrs.get("cheek_right", np.nan),
                        "Spectral SNR (dB)": res.roi_snrs.get("cheek_right", np.nan),
                        "Adaptive Fusion Weight": res.roi_weights.get("cheek_right", np.nan),
                    },
                ]
            )
            st.subheader("Multi-ROI Spatial Consensus & Adaptive SNR Weights")
            st.dataframe(roi_table, use_container_width=True, hide_index=True)

            fig_snap = _render_dsp_snapshot_figure(res)
            st.pyplot(fig_snap, use_container_width=True)
            plt.close(fig_snap)

            if plot_bytes:
                st.subheader("4-Panel Laboratory Session Trajectory (Kalman vs. Raw, RIIV/RIAV, SQI, Motion)")
                st.image(plot_bytes, use_container_width=True)

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "⬇️ Download Telemetry CSV",
                    data=df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"rppg_sim_{sim_scenario}_{algorithm}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl2:
                if roi_plot_bytes:
                    st.download_button(
                        "⬇️ Download Multi-ROI Report (300 DPI PNG)",
                        data=roi_plot_bytes,
                        file_name=f"rppg_multi_roi_{sim_scenario}_{algorithm}.png",
                        mime="image/png",
                        use_container_width=True,
                    )

    # -----------------------------------------------------------------------
    # TAB 2: Upload & Process Real Face Video
    # -----------------------------------------------------------------------
    with tab2:
        uploaded_vid = st.file_uploader(
            "Upload a facial video (.mp4, .avi, .mov, .mkv — recommended 10 to 40 seconds)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        v1, v2, v3 = st.columns(3)
        with v1:
            rot_deg = st.selectbox("Frame Rotation", [0, 90, 180, 270], index=0)
        with v2:
            ref_hr_in = st.number_input("Optional Reference HR (bpm, 0 = none)", min_value=0.0, max_value=220.0, value=0.0, step=1.0)
        with v3:
            ref_rr_in = st.number_input("Optional Reference RR (rpm, 0 = none)", min_value=0.0, max_value=45.0, value=0.0, step=1.0)

        if uploaded_vid is not None and st.button("🚀 Process Uploaded Video", type="primary", use_container_width=True):
            tmp_dir = Path(tempfile.mkdtemp(prefix="rppg_vid_"))
            vid_path = tmp_dir / uploaded_vid.name
            vid_path.write_bytes(uploaded_vid.getvalue())

            source = DatasetVideoSource(source_path=vid_path, realtime_pacing=False)
            if not source.open():
                st.error("Could not decode the uploaded video file.")
            else:
                extractor = MultiROIExtractor()
                dsp = DSPEngine(target_fs=CONFIG.TARGET_FS, algorithm=algorithm)
                logger = SessionLogger(reports_dir=tmp_dir / "reports")
                logger.set_experiment_context(
                    scenario="Uploaded_Video",
                    ref_hr_bpm=ref_hr_in if ref_hr_in > 20 else None,
                    ref_rr_bpm=ref_rr_in if ref_rr_in > 4 else None,
                )
                logger.start_session(session_tag=f"web_video_{algorithm}")

                total_frames = max(source.get_total_frames(), 1)
                prog = st.progress(0, text="Extracting MediaPipe Multi-ROI skin signals...")
                last_res: DSPResult | None = None
                preview_rgb: np.ndarray | None = None

                idx = 0
                try:
                    while True:
                        ret, frame, ts = source.read_frame()
                        if not ret or frame is None:
                            break
                        if rot_deg != 0:
                            frame = _rotate_frame(frame, rot_deg)
                        ext = extractor.process_frame(frame, ts)
                        res = dsp.process_extraction(ext)
                        if res.hr_ready:
                            last_res = res
                            logger.log_result(res)
                        if ext.face_detected and (preview_rgb is None or idx == total_frames // 2):
                            overlay = extractor.render_overlay(frame, ext, sqi_status=res.sqi_status)
                            preview_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                        idx += 1
                        if idx % 10 == 0:
                            prog.progress(min(99, int((idx / total_frames) * 100)), text=f"Processed {idx}/{total_frames} frames...")
                finally:
                    source.release()
                    extractor.close()
                    summary = logger.stop_session(generate_plot=True)

                prog.progress(100, text="Processing complete!")

                if last_res is None or not last_res.hr_ready:
                    st.warning("Insufficient valid face frames detected (video should be at least 6 seconds long with a clear face).")
                else:
                    _render_metric_cards(last_res)
                    left_col, right_col = st.columns([1, 2])
                    with left_col:
                        if preview_rgb is not None:
                            st.image(preview_rgb, caption="MediaPipe Multi-ROI Skin Tracking Overlay", use_container_width=True)
                    with right_col:
                        fig_snap = _render_dsp_snapshot_figure(last_res)
                        st.pyplot(fig_snap, use_container_width=True)
                        plt.close(fig_snap)

                    if summary and summary.plot_path and summary.plot_path.exists():
                        st.image(summary.plot_path.read_bytes(), caption="Session Laboratory Report (300 DPI)", use_container_width=True)

                    if summary and summary.csv_path.exists():
                        st.download_button(
                            "⬇️ Download Video Analysis CSV",
                            data=summary.csv_path.read_bytes(),
                            file_name=summary.csv_path.name,
                            mime="text/csv",
                            use_container_width=True,
                        )
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # TAB 3: Scientific Benchmark Validation (Video + Ground Truth)
    # -----------------------------------------------------------------------
    with tab3:
        st.markdown(
            "Upload a benchmark video (`vid.avi` / `vid.mp4`) along with its ground-truth file "
            "(`reference.csv` with `timestamp,hr[,rr]` columns, or UBFC `ground_truth.txt` / `gtdump.xmp`)."
        )
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            bench_vid = st.file_uploader("1. Benchmark Video (.avi / .mp4)", type=["avi", "mp4"], key="bench_vid")
        with b_col2:
            bench_gt = st.file_uploader("2. Ground-Truth File (.csv / .txt / .xmp)", type=["csv", "txt", "xmp"], key="bench_gt")

        if bench_vid is not None and bench_gt is not None and st.button("🔬 Run Benchmark Validation", type="primary", use_container_width=True):
            tmp_dir = Path(tempfile.mkdtemp(prefix="rppg_bench_"))
            ds_dir = tmp_dir / "subject_01"
            ds_dir.mkdir(parents=True, exist_ok=True)
            (ds_dir / bench_vid.name).write_bytes(bench_vid.getvalue())
            (ds_dir / bench_gt.name).write_bytes(bench_gt.getvalue())

            try:
                validator = BenchmarkValidator(output_dir=tmp_dir / "out")
                with st.spinner("Running full benchmark validation and Bland-Altman statistics..."):
                    report = validator.run_validation(dataset_dir=ds_dir, algorithm=algorithm, eval_step_sec=0.5)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Kalman HR MAE", f"{report.hr_mae:.2f} bpm", f"{report.kalman_mae_improvement_pct:+.1f}% vs Raw")
                m2.metric("Kalman HR RMSE", f"{report.hr_rmse:.2f} bpm", f"Raw: {report.hr_raw_rmse:.2f} bpm")
                m3.metric("Pearson r", f"{report.hr_pearson_r:.3f}", f"Bias: {report.hr_mean_bias:+.2f} bpm")
                m4.metric("SQI-Error Corr (r)", f"{report.sqi_error_pearson_r:.3f}", f"VALID: {report.valid_ratio_pct:.1f}%")

                if report.plot_path.exists():
                    st.image(report.plot_path.read_bytes(), caption="Primary Validation (Bland-Altman, Correlation, Kalman vs Raw, RR)", use_container_width=True)
                if report.diagnostics_plot_path.exists():
                    st.image(report.diagnostics_plot_path.read_bytes(), caption="Multi-ROI & SQI Error-Prediction Diagnostics", use_container_width=True)

                st.download_button(
                    "⬇️ Download Aligned Validation CSV",
                    data=report.csv_path.read_bytes(),
                    file_name=report.csv_path.name,
                    mime="text/csv",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Validation failed: {exc}")
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
