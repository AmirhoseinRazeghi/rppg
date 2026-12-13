"""Graphical User Interface (GUI) package built on PyQt6 and PyQtGraph."""

from ui.main_window import BenchmarkValidatorDialog, MainWindow
from ui.widgets import (
    DARK_STYLESHEET,
    FFTSpectrumWidget,
    RPPGOscilloscopeWidget,
    RespiratoryWaveWidget,
    SQIStatusBanner,
    VideoViewportWidget,
    VitalMetricCard,
)

__all__ = [
    "DARK_STYLESHEET", "MainWindow", "BenchmarkValidatorDialog",
    "VideoViewportWidget", "VitalMetricCard", "SQIStatusBanner",
    "RPPGOscilloscopeWidget", "RespiratoryWaveWidget", "FFTSpectrumWidget",
]
