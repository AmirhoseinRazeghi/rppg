"""
Hardware-Accelerated Biomedical DSP Oscilloscope & Telemetry Widgets (v2.0).

Built with PyQt6 and PyQtGraph in a high-contrast dark engineering theme:
- `VideoViewportWidget`: Live camera feed with ROI mesh overlay and capture telemetry
- `VitalMetricCard`: Digital vital-sign readout card (HR, RR, SNR)
- `SQIStatusBanner`: Real-time Signal Quality Index (SQI) indicator, decision policy,
  and per-ROI HR + adaptive weight breakdown
- `RPPGOscilloscopeWidget`: Switchable dual-trace (Raw vs Filtered BVP) OR
  Multi-ROI overlay (Forehead, Left Cheek, Right Cheek, Fused BVP)
- `RespiratoryWaveWidget`: Switchable Fused Respiratory Wave OR separate
  RIIV vs. RIAV vs. Fused curves with standalone RPM readouts
- `FFTSpectrumWidget`: Switchable Fused PSD OR Multi-ROI PSD overlay (FH / LC / RC)
"""

from __future__ import annotations

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config import CONFIG
from core.dsp_engine import DSPResult
from core.roi_extractor import ROIExtractionResult

pg.setConfigOptions(antialias=True, background="#0d131f", foreground="#cbd5e1")


DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #090d16;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 10pt;
}
QToolBar {
    background-color: #111827;
    border-bottom: 1px solid #1e293b;
    spacing: 8px;
    padding: 6px 10px;
}
QLabel {
    color: #e2e8f0;
}
QComboBox, QLineEdit {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 8px;
    min-height: 22px;
}
QComboBox:hover, QLineEdit:hover {
    border-color: #38bdf8;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QPushButton {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 12px;
    font-weight: 600;
    min-height: 22px;
}
QPushButton:hover {
    background-color: #273549;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1e293b;
}
QPushButton#StartButton {
    background-color: #059669;
    border-color: #10b981;
    color: #ffffff;
}
QPushButton#StartButton:hover {
    background-color: #047857;
}
QPushButton#StartButton:checked {
    background-color: #dc2626;
    border-color: #f87171;
}
QPushButton#RecordButton {
    background-color: #1d4ed8;
    border-color: #3b82f6;
    color: #ffffff;
}
QPushButton#RecordButton:hover {
    background-color: #1e40af;
}
QPushButton#RecordButton:checked {
    background-color: #b91c1c;
    border-color: #f87171;
}
QPushButton#ValidatorButton {
    background-color: #4338ca;
    border-color: #6366f1;
    color: #ffffff;
}
QPushButton#ValidatorButton:hover {
    background-color: #3730a3;
}
QProgressBar {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    color: #f8fafc;
    font-weight: 600;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #10b981;
    border-radius: 3px;
}
QStatusBar {
    background-color: #0f172a;
    color: #94a3b8;
    border-top: 1px solid #1e293b;
}
QSplitter::handle {
    background-color: #1e293b;
    width: 3px;
}
"""


class VideoViewportWidget(QFrame):
    """
    Live camera viewport displaying annotated facial ROI meshes along with
    real-time acquisition diagnostics (FPS, valid skin ratio, head motion, buffer).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoViewport")
        self.setStyleSheet(
            """
            QFrame#VideoViewport {
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        title_lbl = QLabel("LIVE OPTICAL SENSOR & MULTI-ROI TRACKER")
        title_lbl.setStyleSheet(
            "font-weight: 700; font-size: 9.5pt; color: #38bdf8; letter-spacing: 0.5px;"
        )
        self._source_badge = QLabel("IDLE")
        self._source_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; padding: 2px 8px; "
            "border-radius: 4px; font-size: 8.5pt; font-weight: 600;"
        )
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        header_row.addWidget(self._source_badge)
        layout.addLayout(header_row)

        self._image_label = QLabel("Camera Standby — Select Source & Press Start Monitoring")
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setMinimumSize(420, 300)
        self._image_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._image_label.setStyleSheet(
            "background-color: #060911; border: 1px solid #1e293b; "
            "border-radius: 6px; color: #64748b; font-size: 10.5pt;"
        )
        layout.addWidget(self._image_label, stretch=1)

        telemetry_frame = QFrame()
        telemetry_frame.setStyleSheet(
            "background-color: #111827; border: 1px solid #1e293b; border-radius: 6px;"
        )
        grid = QGridLayout(telemetry_frame)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)

        self._fps_lbl = QLabel("FPS: 0.0 Hz")
        self._skin_lbl = QLabel("Valid Skin: 0.0% (0 px)")
        self._motion_lbl = QLabel("Head Motion: 0.000 IOD/s")
        self._roi_detail_lbl = QLabel("ROIs: Forehead -- | L-Cheek -- | R-Cheek --")

        for lbl in (self._fps_lbl, self._skin_lbl, self._motion_lbl, self._roi_detail_lbl):
            lbl.setStyleSheet("color: #cbd5e1; font-size: 9pt; font-weight: 600;")

        grid.addWidget(self._fps_lbl, 0, 0)
        grid.addWidget(self._skin_lbl, 0, 1)
        grid.addWidget(self._motion_lbl, 1, 0)
        grid.addWidget(self._roi_detail_lbl, 1, 1)

        buf_row = QHBoxLayout()
        buf_title = QLabel("DSP Window Buffer:")
        buf_title.setStyleSheet("color: #94a3b8; font-size: 8.5pt;")
        self._buffer_bar = QProgressBar()
        self._buffer_bar.setRange(0, 100)
        self._buffer_bar.setValue(0)
        self._buffer_bar.setFormat("0.0s / 25.0s (%p%)")
        buf_row.addWidget(buf_title)
        buf_row.addWidget(self._buffer_bar, stretch=1)
        grid.addLayout(buf_row, 2, 0, 1, 2)

        layout.addWidget(telemetry_frame)

    def set_source_label(self, text: str) -> None:
        """Update the active input source badge."""
        self._source_badge.setText(text)

    def update_frame(
        self,
        frame_bgr: np.ndarray,
        fps: float,
        extraction: ROIExtractionResult | None = None,
        dsp_result: DSPResult | None = None,
    ) -> None:
        """Convert BGR frame to QPixmap and update optical telemetry indicators."""
        if frame_bgr is not None and frame_bgr.size > 0:
            rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(
                rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888
            ).copy()
            pixmap = QPixmap.fromImage(q_img)
            scaled = pixmap.scaled(
                self._image_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._image_label.setPixmap(scaled)

        self._fps_lbl.setText(f"Capture FPS: {fps:.1f} Hz")

        if extraction is not None:
            skin_pct = extraction.overall_valid_ratio * 100.0
            self._skin_lbl.setText(
                f"Valid Skin: {skin_pct:.1f}% ({extraction.total_valid_pixels} px)"
            )
            motion_val = extraction.motion_velocity
            motion_color = (
                "#f87171"
                if motion_val > CONFIG.MOTION_WARN_THRESHOLD
                else "#34d399"
            )
            self._motion_lbl.setStyleSheet(
                f"color: {motion_color}; font-size: 9pt; font-weight: 600;"
            )
            self._motion_lbl.setText(f"Head Motion: {motion_val:.3f} IOD/s")

            fh_ok = "OK" if extraction.forehead.is_valid else "LOW"
            lc_ok = "OK" if extraction.cheek_left.is_valid else "LOW"
            rc_ok = "OK" if extraction.cheek_right.is_valid else "LOW"
            self._roi_detail_lbl.setText(
                f"ROIs: FH[{fh_ok}] | LC[{lc_ok}] | RC[{rc_ok}]"
            )

        if dsp_result is not None:
            dur = min(dsp_result.buffer_duration_sec, CONFIG.RR_WINDOW_SEC)
            pct = int(np.clip((dur / CONFIG.RR_WINDOW_SEC) * 100.0, 0, 100))
            self._buffer_bar.setValue(pct)
            self._buffer_bar.setFormat(
                f"{dur:.1f}s / {CONFIG.RR_WINDOW_SEC:.0f}s (%p%)"
            )

    def clear_viewport(self, message: str = "Camera Stopped") -> None:
        """Reset image viewport to standby state."""
        self._image_label.clear()
        self._image_label.setText(message)
        self._buffer_bar.setValue(0)
        self._buffer_bar.setFormat("0.0s / 25.0s (0%)")


class VitalMetricCard(QFrame):
    """
    Digital vital sign display card with primary large value, unit badge,
    and secondary diagnostic sub-line.
    """

    def __init__(
        self,
        title: str,
        unit: str,
        accent_color: str = "#10b981",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._accent = accent_color
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-left: 4px solid {accent_color};
                border-radius: 7px;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(2)

        top_row = QHBoxLayout()
        self._title_lbl = QLabel(title)
        self._title_lbl.setStyleSheet(
            "border: none; color: #94a3b8; font-size: 8.5pt; font-weight: 700;"
        )
        self._unit_lbl = QLabel(unit)
        self._unit_lbl.setStyleSheet(
            f"border: none; color: {accent_color}; font-size: 8.5pt; font-weight: 700;"
        )
        top_row.addWidget(self._title_lbl)
        top_row.addStretch()
        top_row.addWidget(self._unit_lbl)
        layout.addLayout(top_row)

        self._value_lbl = QLabel("--.-")
        self._value_lbl.setStyleSheet(
            f"border: none; color: {accent_color}; font-size: 23pt; font-weight: 800;"
        )
        layout.addWidget(self._value_lbl)

        self._sub_lbl = QLabel("Awaiting signal buffer...")
        self._sub_lbl.setStyleSheet(
            "border: none; color: #64748b; font-size: 8.0pt;"
        )
        layout.addWidget(self._sub_lbl)

    def set_reading(self, value_text: str, sub_text: str) -> None:
        """Update primary digital readout and secondary subtitle."""
        self._value_lbl.setText(value_text)
        self._sub_lbl.setText(sub_text)


class SQIStatusBanner(QFrame):
    """
    Real-time Signal Quality Index (SQI) indicator displaying VALID / NOISY / INVALID
    classification, explicit decision policy, quality bar, and per-ROI HR + weights.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(
            """
            QFrame {
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-radius: 7px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(5)

        top_row = QHBoxLayout()
        title = QLabel("SIGNAL QUALITY INDEX (SQI)")
        title.setStyleSheet(
            "border: none; color: #94a3b8; font-size: 8.5pt; font-weight: 700;"
        )
        self._status_pill = QLabel("INITIALIZING")
        self._status_pill.setStyleSheet(
            "border: none; background-color: #334155; color: #f8fafc; "
            "padding: 2px 10px; border-radius: 4px; font-weight: 700; font-size: 8.2pt;"
        )
        top_row.addWidget(title)
        top_row.addStretch()
        top_row.addWidget(self._status_pill)
        layout.addLayout(top_row)

        self._sqi_bar = QProgressBar()
        self._sqi_bar.setRange(0, 100)
        self._sqi_bar.setValue(0)
        self._sqi_bar.setFormat("SQI: 0.0%")
        layout.addWidget(self._sqi_bar)

        self._roi_consensus_lbl = QLabel("Multi-ROI HR (w): FH -- | LC -- | RC --")
        self._roi_consensus_lbl.setStyleSheet(
            "border: none; color: #94a3b8; font-size: 8.0pt;"
        )
        layout.addWidget(self._roi_consensus_lbl)

    def update_sqi(self, dsp_result: DSPResult) -> None:
        """Update SQI bar color, classification pill, policy, and multi-ROI HR + weights."""
        status = dsp_result.sqi_status.upper()
        sqi_val = int(round(np.clip(dsp_result.sqi, 0.0, 100.0)))

        if status == "VALID":
            bg_pill = "#059669"
            bar_color = "#10b981"
        elif status == "NOISY":
            bg_pill = "#d97706"
            bar_color = "#f59e0b"
        else:
            bg_pill = "#dc2626"
            bar_color = "#ef4444"

        self._status_pill.setText(f"{status} [{dsp_result.decision_policy}]")
        self._status_pill.setStyleSheet(
            f"border: none; background-color: {bg_pill}; color: #ffffff; "
            "padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 8.0pt;"
        )
        self._sqi_bar.setStyleSheet(
            f"""
            QProgressBar {{
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 4px;
                text-align: center;
                color: #ffffff;
                font-weight: 700;
                height: 16px;
            }}
            QProgressBar::chunk {{
                background-color: {bar_color};
                border-radius: 3px;
            }}
            """
        )
        self._sqi_bar.setValue(sqi_val)
        self._sqi_bar.setFormat(
            f"SQI: {dsp_result.sqi:.1f}%  |  Weighted Spread: {dsp_result.roi_agreement_bpm:.1f} bpm"
        )

        hrs = dsp_result.roi_hrs
        wts = dsp_result.roi_weights
        fh_str = f"{hrs['forehead']:.1f}({wts.get('forehead', 0):.2f})" if "forehead" in hrs else "--"
        lc_str = f"{hrs['cheek_left']:.1f}({wts.get('cheek_left', 0):.2f})" if "cheek_left" in hrs else "--"
        rc_str = f"{hrs['cheek_right']:.1f}({wts.get('cheek_right', 0):.2f})" if "cheek_right" in hrs else "--"
        self._roi_consensus_lbl.setText(
            f"ROI HR(w): FH {fh_str} | LC {lc_str} | RC {rc_str}"
        )


class RPPGOscilloscopeWidget(QFrame):
    """
    Real-time biomedical oscilloscope with live mode switcher:
    - Mode 0 (Fused): Raw rPPG Projection vs. Zero-Phase Filtered BVP
    - Mode 1 (Multi-ROI): Forehead vs. Left Cheek vs. Right Cheek vs. Fused BVP
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._multi_roi_mode: bool = False
        self.setStyleSheet(
            """
            QFrame {
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        self._hdr_lbl = QLabel("rPPG Pulse Oscilloscope (Raw vs. Zero-Phase Filtered BVP)")
        self._hdr_lbl.setStyleSheet("border: none; color: #e2e8f0; font-weight: 700; font-size: 9.5pt;")
        self._toggle_btn = QPushButton("View: Multi-ROI Waveforms")
        self._toggle_btn.setStyleSheet("padding: 2px 8px; font-size: 8.0pt;")
        self._toggle_btn.clicked.connect(self._toggle_mode)
        hdr.addWidget(self._hdr_lbl)
        hdr.addStretch()
        hdr.addWidget(self._toggle_btn)
        layout.addLayout(hdr)

        self._plot = pg.PlotWidget()
        self._plot.setLabel("left", "Normalized Amp", units="a.u.")
        self._plot.setLabel("bottom", "Relative Time", units="s")
        self._plot.setXRange(-CONFIG.HR_WINDOW_SEC, 0.0, padding=0.01)
        self._plot.setYRange(-3.2, 3.2, padding=0.05)
        self._plot.showGrid(x=True, y=True, alpha=0.22)
        self._plot.setMouseEnabled(x=False, y=True)

        legend = self._plot.addLegend(offset=(10, 8))
        legend.setBrush(pg.mkBrush(15, 23, 42, 180))

        self._raw_curve = self._plot.plot(
            pen=pg.mkPen(color="#64748b", width=1.2, style=Qt.PenStyle.DashLine),
            name="Raw rPPG",
        )
        self._bvp_curve = self._plot.plot(
            pen=pg.mkPen(color="#10b981", width=2.2),
            name="Fused Filtered BVP",
        )
        self._fh_curve = self._plot.plot(
            pen=pg.mkPen(color="#34d399", width=1.4),
            name="Forehead (FH)",
        )
        self._lc_curve = self._plot.plot(
            pen=pg.mkPen(color="#38bdf8", width=1.4),
            name="Left Cheek (LC)",
        )
        self._rc_curve = self._plot.plot(
            pen=pg.mkPen(color="#f59e0b", width=1.4),
            name="Right Cheek (RC)",
        )
        self._apply_visibility()
        layout.addWidget(self._plot)

    def _toggle_mode(self) -> None:
        self._multi_roi_mode = not self._multi_roi_mode
        if self._multi_roi_mode:
            self._hdr_lbl.setText("Multi-ROI Filtered BVP Waveforms (FH vs. LC vs. RC vs. Fused)")
            self._toggle_btn.setText("View: Raw vs. Filtered BVP")
        else:
            self._hdr_lbl.setText("rPPG Pulse Oscilloscope (Raw vs. Zero-Phase Filtered BVP)")
            self._toggle_btn.setText("View: Multi-ROI Waveforms")
        self._apply_visibility()

    def _apply_visibility(self) -> None:
        self._raw_curve.setVisible(not self._multi_roi_mode)
        self._fh_curve.setVisible(self._multi_roi_mode)
        self._lc_curve.setVisible(self._multi_roi_mode)
        self._rc_curve.setVisible(self._multi_roi_mode)

    def update_waveforms(self, dsp_result: DSPResult) -> None:
        """Update oscilloscope curves with latest resampled waveforms."""
        t = dsp_result.time_axis
        if len(t) == 0:
            return
        self._bvp_curve.setData(t, dsp_result.filtered_bvp_signal)
        if not self._multi_roi_mode:
            self._raw_curve.setData(t, dsp_result.raw_rppg_signal)
        else:
            sigs = dsp_result.roi_bvp_signals
            self._fh_curve.setData(t, sigs["forehead"]) if "forehead" in sigs and len(sigs["forehead"]) == len(t) else self._fh_curve.setData([], [])
            self._lc_curve.setData(t, sigs["cheek_left"]) if "cheek_left" in sigs and len(sigs["cheek_left"]) == len(t) else self._lc_curve.setData([], [])
            self._rc_curve.setData(t, sigs["cheek_right"]) if "cheek_right" in sigs and len(sigs["cheek_right"]) == len(t) else self._rc_curve.setData([], [])
        self._plot.setXRange(float(t[0]), 0.0, padding=0.01)


class RespiratoryWaveWidget(QFrame):
    """
    Real-time Respiratory Waveform monitor with live mode switcher:
    - Mode 0: Cross-Spectral Fused Respiratory Wave
    - Mode 1: Separate RIIV vs. Hilbert RIAV vs. Fused Waveforms
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._decomp_mode: bool = False
        self.setStyleSheet(
            """
            QFrame {
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        self._hdr_lbl = QLabel("Respiratory Wave (RIIV + RIAV)")
        self._hdr_lbl.setStyleSheet("border: none; color: #e2e8f0; font-weight: 700; font-size: 9.0pt;")
        self._toggle_btn = QPushButton("RIIV / RIAV Split")
        self._toggle_btn.setStyleSheet("padding: 2px 7px; font-size: 7.8pt;")
        self._toggle_btn.clicked.connect(self._toggle_mode)
        hdr.addWidget(self._hdr_lbl)
        hdr.addStretch()
        hdr.addWidget(self._toggle_btn)
        layout.addLayout(hdr)

        self._plot = pg.PlotWidget()
        self._plot.setLabel("left", "Resp Amp", units="a.u.")
        self._plot.setLabel("bottom", "Time", units="s")
        self._plot.setXRange(-CONFIG.RR_WINDOW_SEC, 0.0, padding=0.01)
        self._plot.setYRange(-2.8, 2.8, padding=0.05)
        self._plot.showGrid(x=True, y=True, alpha=0.22)
        self._plot.setMouseEnabled(x=False, y=True)

        legend = self._plot.addLegend(offset=(8, 6))
        legend.setBrush(pg.mkBrush(15, 23, 42, 180))

        self._riiv_curve = self._plot.plot(
            pen=pg.mkPen(color="#94a3b8", width=1.2, style=Qt.PenStyle.DotLine),
            name="RIIV",
        )
        self._riav_curve = self._plot.plot(
            pen=pg.mkPen(color="#10b981", width=1.2, style=Qt.PenStyle.DashLine),
            name="RIAV (Hilbert)",
        )
        self._resp_curve = self._plot.plot(
            pen=pg.mkPen(color="#38bdf8", width=2.0),
            fillLevel=0.0,
            brush=pg.mkBrush(56, 189, 248, 35),
            name="Fused RR",
        )
        self._riiv_curve.setVisible(False)
        self._riav_curve.setVisible(False)

        self._warmup_text = pg.TextItem(
            text="Accumulating 12s window for respiratory extraction...",
            color="#94a3b8",
            anchor=(0.5, 0.5),
        )
        self._warmup_text.setPos(-CONFIG.RR_WINDOW_SEC * 0.5, 0.0)
        self._plot.addItem(self._warmup_text)

        layout.addWidget(self._plot)

    def _toggle_mode(self) -> None:
        self._decomp_mode = not self._decomp_mode
        self._riiv_curve.setVisible(self._decomp_mode)
        self._riav_curve.setVisible(self._decomp_mode)
        self._toggle_btn.setText("Fused View" if self._decomp_mode else "RIIV / RIAV Split")

    def update_respiration(self, dsp_result: DSPResult) -> None:
        """Update respiratory curves and toggle warm-up overlay notice."""
        if not dsp_result.rr_ready:
            self._warmup_text.setVisible(True)
            self._resp_curve.setData([], [])
            self._riiv_curve.setData([], [])
            self._riav_curve.setData([], [])
            return

        self._warmup_text.setVisible(False)
        t = dsp_result.resp_time_axis
        if len(t) > 0:
            self._resp_curve.setData(t, dsp_result.resp_signal)
            if self._decomp_mode:
                self._riiv_curve.setData(t, dsp_result.riiv_signal)
                self._riav_curve.setData(t, dsp_result.riav_signal)
                self._hdr_lbl.setText(
                    f"RIIV: {dsp_result.rr_riiv_bpm:.1f} | RIAV: {dsp_result.rr_riav_bpm:.1f} | Fused: {dsp_result.rr_fused_bpm:.1f}"
                )
            else:
                self._hdr_lbl.setText("Respiratory Wave (RIIV + RIAV, 0.15 - 0.50 Hz)")
            self._plot.setXRange(float(t[0]), 0.0, padding=0.01)


class FFTSpectrumWidget(QFrame):
    """
    Real-time Frequency Domain Power Spectral Density (PSD) analyzer over [0, 4] Hz
    with switchable Fused PSD vs. Multi-ROI PSD overlay (FH / LC / RC).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._multi_roi_psd: bool = False
        self.setStyleSheet(
            """
            QFrame {
                background-color: #0d131f;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        self._hdr_lbl = QLabel("FFT Power Spectral Density (0.70 - 3.50 Hz)")
        self._hdr_lbl.setStyleSheet("border: none; color: #e2e8f0; font-weight: 700; font-size: 9.0pt;")
        self._toggle_btn = QPushButton("Multi-ROI PSD")
        self._toggle_btn.setStyleSheet("padding: 2px 7px; font-size: 7.8pt;")
        self._toggle_btn.clicked.connect(self._toggle_mode)
        hdr.addWidget(self._hdr_lbl)
        hdr.addStretch()
        hdr.addWidget(self._toggle_btn)
        layout.addLayout(hdr)

        self._plot = pg.PlotWidget()
        self._plot.setLabel("left", "Norm. Power", units="PSD")
        self._plot.setLabel("bottom", "Frequency (Hz)  [1 Hz = 60 BPM]", units="Hz")
        self._plot.setXRange(0.0, 4.0, padding=0.01)
        self._plot.setYRange(0.0, 1.15, padding=0.02)
        self._plot.showGrid(x=True, y=True, alpha=0.22)
        self._plot.setMouseEnabled(x=False, y=False)

        band_region = pg.LinearRegionItem(
            values=CONFIG.HR_BAND_HZ,
            orientation="vertical",
            brush=pg.mkBrush(16, 185, 129, 24),
            pen=pg.mkPen(color="#10b981", width=1, style=Qt.PenStyle.DotLine),
            movable=False,
        )
        self._plot.addItem(band_region)

        self._psd_curve = self._plot.plot(
            pen=pg.mkPen(color="#a855f7", width=2.2),
            fillLevel=0.0,
            brush=pg.mkBrush(168, 85, 247, 45),
        )
        self._fh_psd = self._plot.plot(pen=pg.mkPen(color="#34d399", width=1.3))
        self._lc_psd = self._plot.plot(pen=pg.mkPen(color="#38bdf8", width=1.3))
        self._rc_psd = self._plot.plot(pen=pg.mkPen(color="#f59e0b", width=1.3))
        self._fh_psd.setVisible(False)
        self._lc_psd.setVisible(False)
        self._rc_psd.setVisible(False)

        self._peak_line = pg.InfiniteLine(
            pos=1.25,
            angle=90,
            movable=False,
            pen=pg.mkPen(color="#f43f5e", width=1.8, style=Qt.PenStyle.DashLine),
        )
        self._plot.addItem(self._peak_line)

        self._peak_label = pg.TextItem(
            text="Peak: --",
            color="#fda4af",
            fill=pg.mkBrush(15, 23, 42, 210),
            border=pg.mkPen("#f43f5e"),
            anchor=(0.0, 1.0),
        )
        self._peak_label.setPos(1.30, 1.08)
        self._plot.addItem(self._peak_label)

        layout.addWidget(self._plot)

    def _toggle_mode(self) -> None:
        self._multi_roi_psd = not self._multi_roi_psd
        self._fh_psd.setVisible(self._multi_roi_psd)
        self._lc_psd.setVisible(self._multi_roi_psd)
        self._rc_psd.setVisible(self._multi_roi_psd)
        self._toggle_btn.setText("Fused PSD" if self._multi_roi_psd else "Multi-ROI PSD")

    def update_spectrum(self, dsp_result: DSPResult) -> None:
        """Update PSD curves and dominant frequency peak indicator."""
        freqs = dsp_result.fft_freqs_hz
        psd = dsp_result.fft_power
        if len(freqs) == 0:
            return

        self._psd_curve.setData(freqs, psd)
        if self._multi_roi_psd:
            psds = dsp_result.roi_fft_powers
            self._fh_psd.setData(freqs, psds["forehead"]) if "forehead" in psds and len(psds["forehead"]) == len(freqs) else self._fh_psd.setData([], [])
            self._lc_psd.setData(freqs, psds["cheek_left"]) if "cheek_left" in psds and len(psds["cheek_left"]) == len(freqs) else self._lc_psd.setData([], [])
            self._rc_psd.setData(freqs, psds["cheek_right"]) if "cheek_right" in psds and len(psds["cheek_right"]) == len(freqs) else self._rc_psd.setData([], [])

        dom_hz = dsp_result.dominant_freq_hz
        if dsp_result.hr_ready and dom_hz > 0.0:
            self._peak_line.setVisible(True)
            self._peak_label.setVisible(True)
            self._peak_line.setPos(dom_hz)
            bpm_eq = dom_hz * 60.0
            self._peak_label.setText(f" {dom_hz:.2f} Hz ({bpm_eq:.1f} bpm) ")
            x_anchor = 1.0 if dom_hz > 2.7 else 0.0
            self._peak_label.setAnchor((x_anchor, 1.0))
            self._peak_label.setPos(dom_hz, 1.08)
        else:
            self._peak_line.setVisible(False)
            self._peak_label.setVisible(False)
