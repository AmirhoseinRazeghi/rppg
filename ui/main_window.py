"""
Main Engineering Workstation Window & Offline Scientific Benchmark Dialog (v2.0).

Provides:
- `BenchmarkValidatorDialog`: Background execution of UBFC-rPPG / PURE / Custom
  validation with comprehensive metrics (Kalman vs. Unfiltered Raw FFT,
  RIIV vs. RIAV vs. Fused RR, SQI error-prediction correlation, Multi-ROI MAEs)
  and dual 300-DPI figure viewer (`Primary Validation` & `Multi-ROI/SQI Diagnostics`).
- `MainWindow`: Full-featured contactless vital signs monitoring workstation with
  input source selector (Webcam / Mobile IP Stream / Video File), one-click
  90° frame rotation button for portrait/landscape smartphones, live POS/CHROM
  algorithm switcher, Laboratory Scenario & Reference HR/RR bar for live MAE/RMSE
  experiments, CSV logger, and synchronized oscilloscope views.
"""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from config import CONFIG
from core.dsp_engine import AlgorithmType, DSPResult
from core.roi_extractor import ROIExtractionResult
from core.validator import BenchmarkValidator, ValidationReport
from ui.widgets import (
    FFTSpectrumWidget,
    RPPGOscilloscopeWidget,
    RespiratoryWaveWidget,
    SQIStatusBanner,
    VideoViewportWidget,
    VitalMetricCard,
)
from utils.logger import SessionLogger, SessionSummary


class _ValidationWorker(QThread):
    """Background worker thread running `BenchmarkValidator.run_validation()`."""

    progress_changed = pyqtSignal(int, str)
    validation_finished = pyqtSignal(object)
    validation_failed = pyqtSignal(str)

    def __init__(
        self,
        dataset_dir: str,
        algorithm: AlgorithmType,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dataset_dir = dataset_dir
        self._algorithm: AlgorithmType = algorithm

    def run(self) -> None:
        try:
            validator = BenchmarkValidator()
            report = validator.run_validation(
                dataset_dir=self._dataset_dir,
                algorithm=self._algorithm,
                eval_step_sec=0.5,
                progress_callback=lambda pct, msg: self.progress_changed.emit(pct, msg),
            )
            self.validation_finished.emit(report)
        except Exception as exc:
            self.validation_failed.emit(str(exc))


class BenchmarkValidatorDialog(QDialog):
    """
    Scientific Offline Dataset Validation Dialog (UBFC-rPPG / PURE / Custom CSV).
    """

    def __init__(
        self,
        default_algorithm: AlgorithmType = "POS",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Scientific Benchmark Validator — UBFC-rPPG / PURE / Custom Dataset")
        self.resize(1080, 820)
        self._worker: _ValidationWorker | None = None
        self._last_report: ValidationReport | None = None
        self._showing_diagnostics_plot: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        info_lbl = QLabel(
            "Select a benchmark subject folder (UBFC-rPPG with `vid.avi` + `ground_truth.txt`, "
            "PURE with image frames + `.json`, or Custom `video` + `reference.csv`) to generate "
            "Kalman vs. Unfiltered HR, RIIV vs. RIAV vs. Fused RR, Multi-ROI, and SQI error tables."
        )
        info_lbl.setWordWrap(True)
        info_lbl.setStyleSheet("color: #cbd5e1; font-size: 9.2pt;")
        layout.addWidget(info_lbl)

        ctrl_row = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Path to benchmark dataset subject folder...")
        browse_btn = QPushButton("Browse Folder...")
        browse_btn.clicked.connect(self._on_browse)

        self._algo_combo = QComboBox()
        self._algo_combo.addItems(["POS", "CHROM"])
        self._algo_combo.setCurrentText(default_algorithm)

        self._run_btn = QPushButton("Run Validation")
        self._run_btn.setObjectName("ValidatorButton")
        self._run_btn.clicked.connect(self._on_run_validation)

        self._switch_plot_btn = QPushButton("Switch Figure: Multi-ROI & SQI")
        self._switch_plot_btn.setEnabled(False)
        self._switch_plot_btn.clicked.connect(self._on_switch_plot)

        self._open_dir_btn = QPushButton("Open Output Folder")
        self._open_dir_btn.setEnabled(False)
        self._open_dir_btn.clicked.connect(self._on_open_output_dir)

        ctrl_row.addWidget(self._path_edit, stretch=1)
        ctrl_row.addWidget(browse_btn)
        ctrl_row.addWidget(QLabel("Algorithm:"))
        ctrl_row.addWidget(self._algo_combo)
        ctrl_row.addWidget(self._run_btn)
        ctrl_row.addWidget(self._switch_plot_btn)
        ctrl_row.addWidget(self._open_dir_btn)
        layout.addLayout(ctrl_row)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("Ready")
        layout.addWidget(self._progress_bar)

        self._metrics_frame = QFrame()
        self._metrics_frame.setStyleSheet(
            "background-color: #0d131f; border: 1px solid #1e293b; border-radius: 6px;"
        )
        m_grid = QGridLayout(self._metrics_frame)
        m_grid.setContentsMargins(12, 10, 12, 10)
        m_grid.setHorizontalSpacing(16)
        m_grid.setVerticalSpacing(6)

        self._hr_mae_lbl = QLabel("Kalman HR MAE: -- | Raw HR MAE: --")
        self._hr_rmse_lbl = QLabel("Kalman RMSE: -- | Raw RMSE: --")
        self._hr_r_lbl = QLabel("HR Pearson r: -- | Bland-Altman: --")
        self._rr_comp_lbl = QLabel("RR Fused MAE: -- | RIIV MAE: -- | RIAV MAE: --")
        self._sqi_pred_lbl = QLabel("SQI vs Error: -- | VALID MAE: -- | NOISY MAE: --")
        self._roi_mae_lbl = QLabel("Multi-ROI MAEs: FH -- | LC -- | RC --")
        self._status_summary_lbl = QLabel("Validation Status: Awaiting Dataset")

        for lbl in (
            self._hr_mae_lbl,
            self._hr_rmse_lbl,
            self._hr_r_lbl,
            self._rr_comp_lbl,
            self._sqi_pred_lbl,
            self._roi_mae_lbl,
            self._status_summary_lbl,
        ):
            lbl.setStyleSheet("font-weight: 700; font-size: 9.0pt; color: #e2e8f0;")

        m_grid.addWidget(self._hr_mae_lbl, 0, 0)
        m_grid.addWidget(self._hr_rmse_lbl, 0, 1)
        m_grid.addWidget(self._hr_r_lbl, 0, 2)
        m_grid.addWidget(self._rr_comp_lbl, 1, 0, 1, 2)
        m_grid.addWidget(self._roi_mae_lbl, 1, 2)
        m_grid.addWidget(self._sqi_pred_lbl, 2, 0, 1, 2)
        m_grid.addWidget(self._status_summary_lbl, 2, 2)
        layout.addWidget(self._metrics_frame)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background-color: #060911; border: 1px solid #1e293b;")
        self._plot_label = QLabel(
            "Validation figures (Bland-Altman, Kalman vs Raw, Multi-ROI, SQI Error Correlation, RIIV/RIAV) will appear here."
        )
        self._plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._plot_label.setStyleSheet("color: #64748b;")
        scroll.setWidget(self._plot_label)
        layout.addWidget(scroll, stretch=1)

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Benchmark Dataset Folder (UBFC-rPPG / PURE / Custom)",
            str(CONFIG.DATA_DIR),
        )
        if folder:
            self._path_edit.setText(folder)

    def _on_run_validation(self) -> None:
        dataset_path = self._path_edit.text().strip()
        if not dataset_path:
            QMessageBox.warning(
                self, "Missing Dataset", "Please select a valid dataset folder first."
            )
            return

        algo: AlgorithmType = self._algo_combo.currentText().strip().upper()  # type: ignore[assignment]
        self._run_btn.setEnabled(False)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("Starting validation...")

        self._worker = _ValidationWorker(dataset_path, algo, parent=self)
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.validation_finished.connect(self._on_finished)
        self._worker.validation_failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, pct: int, message: str) -> None:
        self._progress_bar.setValue(pct)
        self._progress_bar.setFormat(f"{pct}% — {message}")

    def _on_finished(self, report: ValidationReport) -> None:
        self._run_btn.setEnabled(True)
        self._switch_plot_btn.setEnabled(True)
        self._open_dir_btn.setEnabled(True)
        self._last_report = report
        self._showing_diagnostics_plot = False

        hr_color = "#34d399" if report.hr_target_passed else "#f87171"
        hr_badge = "PASS" if report.hr_target_passed else "CHECK"
        self._hr_mae_lbl.setStyleSheet(f"font-weight: 700; font-size: 9.0pt; color: {hr_color};")
        self._hr_mae_lbl.setText(
            f"Kalman HR MAE: {report.hr_mae:.2f} bpm [{hr_badge}] | Raw MAE: {report.hr_raw_mae:.2f} ({report.kalman_mae_improvement_pct:+.1f}%)"
        )
        self._hr_rmse_lbl.setText(
            f"Kalman RMSE: {report.hr_rmse:.2f} | Raw RMSE: {report.hr_raw_rmse:.2f} bpm"
        )
        self._hr_r_lbl.setText(
            f"r={report.hr_pearson_r:.3f} | BA Bias={report.hr_mean_bias:+.2f} [{report.hr_loa_lower:+.1f}, {report.hr_loa_upper:+.1f}]"
        )

        if report.rr_mae is not None:
            riiv_s = f"{report.rr_riiv_mae:.2f}" if report.rr_riiv_mae is not None else "--"
            riav_s = f"{report.rr_riav_mae:.2f}" if report.rr_riav_mae is not None else "--"
            self._rr_comp_lbl.setText(
                f"RR Fused MAE: {report.rr_mae:.2f} rpm | RIIV MAE: {riiv_s} | RIAV MAE: {riav_s}"
            )
        else:
            self._rr_comp_lbl.setText("RR Comparison: N/A")

        v_mae = f"{report.valid_hr_mae:.2f}" if report.valid_hr_mae is not None else "--"
        n_mae = f"{report.noisy_hr_mae:.2f}" if report.noisy_hr_mae is not None else "--"
        self._sqi_pred_lbl.setText(
            f"SQI-Err Corr: r={report.sqi_error_pearson_r:.2f}, ρ={report.sqi_error_spearman_rho:.2f} | VALID MAE={v_mae} | NOISY MAE={n_mae}"
        )

        rm = report.roi_maes
        self._roi_mae_lbl.setText(
            f"ROI MAEs: FH={rm.get('forehead', 0):.2f} | LC={rm.get('cheek_left', 0):.2f} | RC={rm.get('cheek_right', 0):.2f}"
        )

        self._status_summary_lbl.setText(
            f"{report.dataset_type} ({report.num_evaluated_windows} win) | VALID: {report.valid_ratio_pct:.1f}%"
        )
        self._render_current_plot()

    def _render_current_plot(self) -> None:
        if self._last_report is None:
            return
        target_path = (
            self._last_report.diagnostics_plot_path
            if self._showing_diagnostics_plot
            else self._last_report.plot_path
        )
        if target_path.exists():
            pix = QPixmap(str(target_path))
            scaled = pix.scaledToWidth(1000, Qt.TransformationMode.SmoothTransformation)
            self._plot_label.setPixmap(scaled)

    def _on_switch_plot(self) -> None:
        self._showing_diagnostics_plot = not self._showing_diagnostics_plot
        self._switch_plot_btn.setText(
            "Switch Figure: Primary Validation"
            if self._showing_diagnostics_plot
            else "Switch Figure: Multi-ROI & SQI"
        )
        self._render_current_plot()

    def _on_failed(self, err_msg: str) -> None:
        self._run_btn.setEnabled(True)
        self._progress_bar.setFormat("Validation Failed")
        QMessageBox.critical(
            self, "Validation Error", f"Benchmark validation failed:\n{err_msg}"
        )

    def _on_open_output_dir(self) -> None:
        if self._last_report is None:
            return
        folder = str(self._last_report.csv_path.parent)
        if platform.system() == "Windows":
            os.startfile(folder)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.run(["open", folder], check=False)
        else:
            subprocess.run(["xdg-open", folder], check=False)


class MainWindow(QMainWindow):
    """
    Primary Engineering Workstation Main Window for Real-Time Contactless rPPG
    Heart Rate & Respiratory Rate Monitoring (v2.0).
    """

    start_requested = pyqtSignal(dict)
    stop_requested = pyqtSignal()
    algorithm_changed = pyqtSignal(str)
    rotation_changed = pyqtSignal(int)
    reset_requested = pyqtSignal()

    def __init__(
        self,
        session_logger: SessionLogger,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._logger = session_logger
        self._selected_video_file: str = ""
        self._is_running: bool = False
        self._rotation_deg: int = 0
        self._stream_url_action: QAction | None = None
        self._browse_video_action: QAction | None = None

        self.setWindowTitle(
            "rPPG Vital Signs Workstation v2.0 — Contactless Heart Rate & Respiratory Rate DSP System"
        )
        self.resize(1400, 860)
        self.setMinimumSize(1180, 740)

        self._build_toolbar()
        self._build_central_workspace()
        self._build_status_bar()

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Engineering Controls")
        toolbar.setMovable(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        toolbar.addWidget(QLabel("Source:"))
        self._source_combo = QComboBox()
        self._source_combo.addItems(
            [
                "Webcam (Default #0)",
                "Webcam (External #1)",
                "Mobile Camera Stream (HTTP/RTSP)",
                "Video File (.avi / .mp4)",
            ]
        )
        self._source_combo.currentIndexChanged.connect(self._on_source_type_changed)
        toolbar.addWidget(self._source_combo)

        self._stream_url_edit = QLineEdit("http://192.168.1.100:4747/video")
        self._stream_url_edit.setFixedWidth(230)
        self._stream_url_edit.setPlaceholderText("http://192.168.1.100:4747/video")
        self._stream_url_action = toolbar.addWidget(self._stream_url_edit)
        if self._stream_url_action is not None:
            self._stream_url_action.setVisible(False)

        self._browse_video_btn = QPushButton("Select Video...")
        self._browse_video_btn.clicked.connect(self._on_browse_video_file)
        self._browse_video_action = toolbar.addWidget(self._browse_video_btn)
        if self._browse_video_action is not None:
            self._browse_video_action.setVisible(False)

        self._rotate_btn = QPushButton("Rotate: 0°")
        self._rotate_btn.setToolTip("Rotate incoming camera frames by 90° steps (fixes vertical/horizontal smartphone streams)")
        self._rotate_btn.clicked.connect(self._on_rotate_clicked)
        toolbar.addWidget(self._rotate_btn)

        self._start_btn = QPushButton("Start Monitoring")
        self._start_btn.setObjectName("StartButton")
        self._start_btn.setCheckable(True)
        self._start_btn.clicked.connect(self._on_start_stop_clicked)
        toolbar.addWidget(self._start_btn)

        toolbar.addSeparator()

        toolbar.addWidget(QLabel("Algorithm:"))
        self._algo_combo = QComboBox()
        self._algo_combo.addItems(["POS", "CHROM"])
        self._algo_combo.setToolTip(
            "POS: Plane-Orthogonal-to-Skin (Wang et al., 2017)\n"
            "CHROM: Chrominance-Based (De Haan & Jeanne, 2013)"
        )
        self._algo_combo.currentTextChanged.connect(self._on_algorithm_changed)
        toolbar.addWidget(self._algo_combo)

        self._reset_btn = QPushButton("Reset Buffers")
        self._reset_btn.clicked.connect(self.reset_requested.emit)
        toolbar.addWidget(self._reset_btn)

        toolbar.addSeparator()

        self._record_btn = QPushButton("Record CSV")
        self._record_btn.setObjectName("RecordButton")
        self._record_btn.setCheckable(True)
        self._record_btn.clicked.connect(self._on_record_toggled)
        toolbar.addWidget(self._record_btn)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)

        self._validator_btn = QPushButton("Benchmark Validator (UBFC / PURE)")
        self._validator_btn.setObjectName("ValidatorButton")
        self._validator_btn.clicked.connect(self._on_open_validator)
        toolbar.addWidget(self._validator_btn)

    def _build_central_workspace(self) -> None:
        root_widget = QWidget()
        root_layout = QVBoxLayout(root_widget)
        root_layout.setContentsMargins(10, 8, 10, 6)
        root_layout.setSpacing(6)

        # Compact Experiment Scenario & Ground-Truth Reference Bar
        exp_bar = QFrame()
        exp_bar.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #1e293b; border-radius: 6px;"
        )
        exp_layout = QHBoxLayout(exp_bar)
        exp_layout.setContentsMargins(10, 5, 10, 5)
        exp_layout.setSpacing(10)

        exp_title = QLabel("EXPERIMENT & REFERENCE LOGGING:")
        exp_title.setStyleSheet("border: none; color: #38bdf8; font-weight: 700; font-size: 8.5pt;")
        exp_layout.addWidget(exp_title)

        exp_layout.addWidget(QLabel("Condition:"))
        self._scenario_combo = QComboBox()
        self._scenario_combo.addItems(list(CONFIG.SCENARIO_PRESETS))
        self._scenario_combo.currentTextChanged.connect(self._sync_experiment_context)
        exp_layout.addWidget(self._scenario_combo)

        exp_layout.addWidget(QLabel("Ref HR (bpm):"))
        self._ref_hr_edit = QLineEdit()
        self._ref_hr_edit.setFixedWidth(72)
        self._ref_hr_edit.setPlaceholderText("e.g. 76")
        exp_layout.addWidget(self._ref_hr_edit)

        exp_layout.addWidget(QLabel("Ref RR (rpm):"))
        self._ref_rr_edit = QLineEdit()
        self._ref_rr_edit.setFixedWidth(72)
        self._ref_rr_edit.setPlaceholderText("e.g. 16")
        exp_layout.addWidget(self._ref_rr_edit)

        apply_ref_btn = QPushButton("Set Reference")
        apply_ref_btn.setStyleSheet("padding: 3px 10px; font-size: 8.5pt;")
        apply_ref_btn.clicked.connect(self._sync_experiment_context)
        exp_layout.addWidget(apply_ref_btn)

        exp_layout.addStretch()
        hint_lbl = QLabel("Optional: enter pulse oximeter / watch HR & RR to compute live MAE/RMSE in CSV reports")
        hint_lbl.setStyleSheet("border: none; color: #64748b; font-size: 8.2pt;")
        exp_layout.addWidget(hint_lbl)
        root_layout.addWidget(exp_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        self._viewport = VideoViewportWidget()
        left_layout.addWidget(self._viewport, stretch=1)

        spec_card = QFrame()
        spec_card.setStyleSheet(
            "background-color: #0d131f; border: 1px solid #1e293b; border-radius: 7px;"
        )
        spec_layout = QGridLayout(spec_card)
        spec_layout.setContentsMargins(12, 8, 12, 8)
        spec_layout.setHorizontalSpacing(12)
        spec_layout.setVerticalSpacing(4)

        spec_title = QLabel("DSP PIPELINE SPECIFICATIONS")
        spec_title.setStyleSheet(
            "border: none; color: #38bdf8; font-weight: 700; font-size: 8.5pt;"
        )
        spec_layout.addWidget(spec_title, 0, 0, 1, 2)

        items = [
            ("Resampling Grid:", f"Cubic Spline @ {CONFIG.TARGET_FS:.0f} Hz"),
            ("Multi-ROI Fusion:", "SNR-Adaptive Spatial Weighting"),
            ("HR Bandpass:", f"Butterworth Ord-{CONFIG.HR_FILTER_ORDER} [0.70–3.50 Hz]"),
            ("RR Extraction:", "RIIV + Hilbert RIAV [0.15–0.50 Hz]"),
        ]
        for idx, (k, v) in enumerate(items, start=1):
            kl = QLabel(k)
            kl.setStyleSheet("border: none; color: #94a3b8; font-size: 8.2pt;")
            vl = QLabel(v)
            vl.setStyleSheet("border: none; color: #e2e8f0; font-size: 8.2pt; font-weight: 600;")
            spec_layout.addWidget(kl, idx, 0)
            spec_layout.addWidget(vl, idx, 1)

        left_layout.addWidget(spec_card)
        splitter.addWidget(left_container)

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)

        self._hr_card = VitalMetricCard(
            title="HEART RATE (KALMAN)",
            unit="BPM",
            accent_color="#10b981",
        )
        self._rr_card = VitalMetricCard(
            title="RESPIRATORY RATE",
            unit="RPM",
            accent_color="#38bdf8",
        )
        self._snr_card = VitalMetricCard(
            title="SPECTRAL SNR",
            unit="dB",
            accent_color="#a855f7",
        )
        self._sqi_banner = SQIStatusBanner()

        cards_row.addWidget(self._hr_card, stretch=1)
        cards_row.addWidget(self._rr_card, stretch=1)
        cards_row.addWidget(self._snr_card, stretch=1)
        cards_row.addWidget(self._sqi_banner, stretch=2)
        right_layout.addLayout(cards_row)

        self._oscilloscope = RPPGOscilloscopeWidget()
        right_layout.addWidget(self._oscilloscope, stretch=3)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)
        self._resp_widget = RespiratoryWaveWidget()
        self._fft_widget = FFTSpectrumWidget()
        bottom_row.addWidget(self._resp_widget, stretch=1)
        bottom_row.addWidget(self._fft_widget, stretch=1)
        right_layout.addLayout(bottom_row, stretch=3)

        splitter.addWidget(right_container)
        splitter.setSizes([520, 880])
        root_layout.addWidget(splitter, stretch=1)
        self.setCentralWidget(root_widget)

    def _build_status_bar(self) -> None:
        status_bar = QStatusBar()
        self.setStatusBar(status_bar)
        self._status_lbl = QLabel("System Ready — Select camera source and click Start Monitoring.")
        self._rec_status_lbl = QLabel("CSV Recording: OFF")
        status_bar.addWidget(self._status_lbl, stretch=1)
        status_bar.addPermanentWidget(self._rec_status_lbl)

    def _sync_experiment_context(self) -> None:
        scenario = self._scenario_combo.currentText()
        ref_hr: float | None = None
        ref_rr: float | None = None
        try:
            txt_hr = self._ref_hr_edit.text().strip()
            if txt_hr:
                ref_hr = float(txt_hr)
        except ValueError:
            ref_hr = None
        try:
            txt_rr = self._ref_rr_edit.text().strip()
            if txt_rr:
                ref_rr = float(txt_rr)
        except ValueError:
            ref_rr = None

        self._logger.set_experiment_context(
            scenario=scenario,
            ref_hr_bpm=ref_hr,
            ref_rr_bpm=ref_rr,
        )
        ref_info = f"Ref HR={ref_hr:.1f} bpm" if ref_hr else "No Ref HR"
        self._status_lbl.setText(f"Experiment Context Updated: {scenario} ({ref_info})")

    def _on_rotate_clicked(self) -> None:
        self._rotation_deg = (self._rotation_deg + 90) % 360
        self._rotate_btn.setText(f"Rotate: {self._rotation_deg}°")
        self.rotation_changed.emit(self._rotation_deg)
        self._status_lbl.setText(f"Frame rotation set to {self._rotation_deg}°.")

    def _on_source_type_changed(self, index: int) -> None:
        if self._stream_url_action is not None:
            self._stream_url_action.setVisible(index == 2)
        if self._browse_video_action is not None:
            self._browse_video_action.setVisible(index == 3)

    def _on_browse_video_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Video File",
            str(CONFIG.DATA_DIR),
            "Video Files (*.avi *.mp4 *.mkv *.mov);;All Files (*.*)",
        )
        if file_path:
            self._selected_video_file = file_path
            self._browse_video_btn.setText(Path(file_path).name[:20])

    def _on_start_stop_clicked(self, checked: bool) -> None:
        if checked:
            idx = self._source_combo.currentIndex()
            source_cfg: dict[str, object] = {
                "algorithm": self._algo_combo.currentText(),
                "rotation_deg": self._rotation_deg,
            }
            if idx == 0:
                source_cfg["type"] = "webcam"
                source_cfg["camera_index"] = 0
            elif idx == 1:
                source_cfg["type"] = "webcam"
                source_cfg["camera_index"] = 1
            elif idx == 2:
                url = self._stream_url_edit.text().strip()
                if not url:
                    self._start_btn.setChecked(False)
                    QMessageBox.warning(
                        self, "Missing URL", "Enter a valid HTTP/RTSP mobile camera stream URL."
                    )
                    return
                source_cfg["type"] = "mobile"
                source_cfg["stream_url"] = url
            elif idx == 3:
                if not self._selected_video_file:
                    self._on_browse_video_file()
                if not self._selected_video_file:
                    self._start_btn.setChecked(False)
                    return
                source_cfg["type"] = "video_file"
                source_cfg["file_path"] = self._selected_video_file

            self._start_btn.setText("Stop Monitoring")
            self._source_combo.setEnabled(False)
            self._stream_url_edit.setEnabled(False)
            self._browse_video_btn.setEnabled(False)
            self.start_requested.emit(source_cfg)
        else:
            self.stop_requested.emit()
            self.set_stopped_state("Monitoring stopped by user.")

    def set_running_state(self, source_label: str) -> None:
        """Update UI controls when capture & DSP threads start successfully."""
        self._is_running = True
        self._viewport.set_source_label(source_label)
        self._status_lbl.setText(f"Active Pipeline: {source_label}")

    def set_stopped_state(self, reason: str = "Stopped") -> None:
        """Reset UI controls when capture stops or fails to open."""
        self._is_running = False
        self._start_btn.setChecked(False)
        self._start_btn.setText("Start Monitoring")
        self._source_combo.setEnabled(True)
        self._stream_url_edit.setEnabled(True)
        self._browse_video_btn.setEnabled(True)
        self._viewport.set_source_label("IDLE")
        self._viewport.clear_viewport(reason)
        self._status_lbl.setText(reason)

        if self._logger.is_recording():
            self._record_btn.setChecked(False)
            self._on_record_toggled(False)

    def _on_algorithm_changed(self, algo_text: str) -> None:
        self.algorithm_changed.emit(algo_text)
        self._status_lbl.setText(f"Switched active rPPG algorithm to {algo_text}.")

    def _on_record_toggled(self, checked: bool) -> None:
        if checked:
            self._sync_experiment_context()
            algo = self._algo_combo.currentText()
            scenario = self._scenario_combo.currentText()
            csv_path = self._logger.start_session(
                session_tag=f"session_{algo}",
                scenario=scenario,
            )
            self._record_btn.setText("Stop & Save Report")
            self._rec_status_lbl.setText(f"RECORDING: {csv_path.name}")
            self._rec_status_lbl.setStyleSheet("color: #f87171; font-weight: 700;")
        else:
            self._record_btn.setText("Record CSV")
            self._rec_status_lbl.setText("CSV Recording: OFF")
            self._rec_status_lbl.setStyleSheet("color: #94a3b8;")
            summary: SessionSummary | None = self._logger.stop_session(generate_plot=True)
            if summary is not None and summary.total_records > 0:
                ref_lines = ""
                if summary.hr_kalman_mae is not None:
                    ref_lines += (
                        f"Kalman HR MAE: {summary.hr_kalman_mae:.2f} bpm (RMSE: {summary.hr_kalman_rmse:.2f}) "
                        f"vs. Raw FFT MAE: {summary.hr_raw_mae:.2f} bpm\n"
                    )
                if summary.rr_fused_mae is not None:
                    ref_lines += (
                        f"RR MAE — Fused: {summary.rr_fused_mae:.2f} | "
                        f"RIIV: {summary.rr_riiv_mae:.2f} | RIAV: {summary.rr_riav_mae:.2f} rpm\n"
                    )
                msg = (
                    f"Laboratory session report saved [{summary.scenario}]!\n\n"
                    f"Records Logged: {summary.total_records} ({summary.duration_sec:.1f} s)\n"
                    f"Kalman HR: {summary.mean_hr_bpm:.1f} ± {summary.std_hr_bpm:.1f} bpm "
                    f"(Raw std: {summary.std_hr_raw_bpm:.1f} bpm)\n"
                    f"Fused RR: {summary.mean_rr_rpm:.1f} ± {summary.std_rr_rpm:.1f} rpm "
                    f"(RIIV: {summary.mean_rr_riiv_rpm:.1f}, RIAV: {summary.mean_rr_riav_rpm:.1f})\n"
                    f"Mean SNR: {summary.mean_snr_db:+.2f} dB | Mean SQI: {summary.mean_sqi:.1f}% | VALID: {summary.valid_ratio_pct:.1f}%\n"
                    f"{ref_lines}\n"
                    f"CSV Data: {summary.csv_path}\n"
                    f"Summary Table: {summary.summary_csv_path}\n"
                    f"300-DPI Charts: {summary.plot_path}"
                )
                QMessageBox.information(self, "Session Report Exported", msg)

    def _on_open_validator(self) -> None:
        current_algo: AlgorithmType = self._algo_combo.currentText().strip().upper()  # type: ignore[assignment]
        dlg = BenchmarkValidatorDialog(default_algorithm=current_algo, parent=self)
        dlg.exec()

    def update_telemetry(
        self,
        annotated_bgr: np.ndarray,
        fps: float,
        extraction: ROIExtractionResult,
        dsp_result: DSPResult,
    ) -> None:
        """Slot receiving processed frame and DSP results from background worker."""
        self._viewport.update_frame(
            frame_bgr=annotated_bgr,
            fps=fps,
            extraction=extraction,
            dsp_result=dsp_result,
        )

        if dsp_result.hr_ready and dsp_result.hr_kalman_bpm > 0.0:
            self._hr_card.set_reading(
                f"{dsp_result.hr_kalman_bpm:.1f}",
                f"Raw FFT: {dsp_result.hr_raw_bpm:.1f} bpm | {dsp_result.dominant_freq_hz:.2f} Hz",
            )
            self._snr_card.set_reading(
                f"{dsp_result.snr_db:+.1f}",
                f"Algo: {dsp_result.algorithm} | Win: {dsp_result.buffer_duration_sec:.1f}s",
            )
        else:
            self._hr_card.set_reading("--.-", dsp_result.status_message)
            self._snr_card.set_reading("--.-", f"Awaiting {CONFIG.MIN_HR_BUFFER_SEC:.0f}s initial buffer")

        if dsp_result.rr_ready and dsp_result.rr_bpm > 0.0:
            self._rr_card.set_reading(
                f"{dsp_result.rr_bpm:.1f}",
                f"RIIV: {dsp_result.rr_riiv_bpm:.1f} | RIAV: {dsp_result.rr_riav_bpm:.1f} rpm",
            )
        else:
            rem = max(0.0, CONFIG.MIN_RR_BUFFER_SEC - dsp_result.buffer_duration_sec)
            self._rr_card.set_reading("--.-", f"Buffering RR ({rem:.1f}s left)")

        self._sqi_banner.update_sqi(dsp_result)
        self._oscilloscope.update_waveforms(dsp_result)
        self._resp_widget.update_respiration(dsp_result)
        self._fft_widget.update_spectrum(dsp_result)

        if self._is_running:
            self._status_lbl.setText(
                f"{dsp_result.status_message}  |  Capture FPS: {fps:.1f} Hz"
            )

    def closeEvent(self, event: object) -> None:
        """Ensure background threads and active CSV files close cleanly on exit."""
        self.stop_requested.emit()
        if self._logger.is_recording():
            self._logger.stop_session(generate_plot=False)
        super().closeEvent(event)  # type: ignore[arg-type]
