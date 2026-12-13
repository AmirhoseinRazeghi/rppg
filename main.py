"""
Application Entry Point & Multi-Threaded Real-Time Execution Pipeline (v2.0).

Architecture:
1. `CaptureWorker (QThread)`: Acquires frames from `BaseVideoSource` with
   monotonic hardware timestamps and publishes the freshest frame into a
   single-slot `LatestFrameMailbox` (preventing queue lag on slower CPUs).
2. `ProcessingWorker (QThread)`: Consumes latest frames, applies optional 90°
   frame rotation, runs `MultiROIExtractor` and `DSPEngine`, renders annotated
   HUD overlays, logs telemetry via `SessionLogger`, and emits thread-safe
   `pyqtSignal` payloads to `MainWindow`.
3. `MainWindow (GUI Thread)`: Renders PyQt6 + PyQtGraph oscilloscopes at 30-60 FPS
   with zero blocking operations.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QMessageBox

from config import CONFIG
from core.dsp_engine import AlgorithmType, DSPEngine, DSPResult
from core.roi_extractor import MultiROIExtractor, ROIExtractionResult
from core.video_source import (
    BaseVideoSource,
    DatasetVideoSource,
    MobileStreamSource,
    WebcamSource,
)
from ui.main_window import MainWindow
from ui.widgets import DARK_STYLESHEET
from utils.logger import SessionLogger


class LatestFrameMailbox:
    """
    Thread-safe single-slot frame handoff buffer between CaptureWorker and
    ProcessingWorker. Guarantees zero stale frame accumulation.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._timestamp: float = 0.0
        self._fps: float = 0.0
        self._seq: int = 0
        self._closed: bool = False

    def put(self, frame: np.ndarray, timestamp: float, fps: float) -> None:
        with self._cond:
            if self._closed:
                return
            self._frame = frame
            self._timestamp = timestamp
            self._fps = fps
            self._seq += 1
            self._cond.notify()

    def get(
        self, last_seq: int, timeout: float = 0.05
    ) -> tuple[bool, np.ndarray | None, float, float, int]:
        with self._cond:
            if self._seq == last_seq and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._closed or self._frame is None or self._seq == last_seq:
                return False, None, 0.0, 0.0, last_seq
            return True, self._frame, self._timestamp, self._fps, self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._frame = None
            self._cond.notify_all()


class CaptureWorker(QThread):
    """Dedicated optical acquisition worker thread."""

    source_ready = pyqtSignal(bool, str)
    capture_ended = pyqtSignal(str)

    def __init__(
        self,
        source: BaseVideoSource,
        mailbox: LatestFrameMailbox,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._mailbox = mailbox
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            if not self._source.open():
                self.source_ready.emit(
                    False,
                    f"Failed to open video source: {self._source.get_metadata().get('source_name', 'Unknown')}",
                )
                return

            meta = self._source.get_metadata()
            w, h = self._source.get_resolution()
            label = f"{meta.get('source_name', 'Source')} ({w}x{h})"
            self.source_ready.emit(True, label)

            while not self._stop_event.is_set():
                ret, frame, ts = self._source.read_frame()
                if not ret or frame is None:
                    if isinstance(self._source, DatasetVideoSource):
                        self.capture_ended.emit("Video file playback finished.")
                        break
                    time.sleep(0.005)
                    continue

                self._mailbox.put(frame, ts, self._source.get_actual_fps())
        except Exception as exc:
            self.capture_ended.emit(f"Capture error: {exc}")
        finally:
            self._source.release()


class ProcessingWorker(QThread):
    """Dedicated Computer Vision (MediaPipe) & Physiological DSP worker thread."""

    telemetry_ready = pyqtSignal(object, float, object, object)
    worker_error = pyqtSignal(str)

    def __init__(
        self,
        mailbox: LatestFrameMailbox,
        logger: SessionLogger,
        initial_algorithm: AlgorithmType = "POS",
        initial_rotation_deg: int = 0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._mailbox = mailbox
        self._logger = logger
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._pending_algorithm: AlgorithmType = initial_algorithm
        self._rotation_deg: int = int(initial_rotation_deg) % 360
        self._reset_flag: bool = False

    def set_algorithm(self, algo: str) -> None:
        upper = algo.strip().upper()
        if upper in ("POS", "CHROM"):
            with self._state_lock:
                self._pending_algorithm = upper  # type: ignore[assignment]

    def set_rotation(self, degrees: int) -> None:
        with self._state_lock:
            self._rotation_deg = int(degrees) % 360

    def request_reset(self) -> None:
        with self._state_lock:
            self._reset_flag = True

    def stop(self) -> None:
        self._stop_event.set()

    @staticmethod
    def _rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
        if degrees == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if degrees == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if degrees == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def run(self) -> None:
        extractor: MultiROIExtractor | None = None
        try:
            extractor = MultiROIExtractor()
            with self._state_lock:
                start_algo = self._pending_algorithm
            dsp = DSPEngine(target_fs=CONFIG.TARGET_FS, algorithm=start_algo)

            last_seq = 0
            while not self._stop_event.is_set():
                with self._state_lock:
                    desired_algo = self._pending_algorithm
                    rot_deg = self._rotation_deg
                    do_reset = self._reset_flag
                    self._reset_flag = False

                if dsp.get_algorithm() != desired_algo:
                    dsp.set_algorithm(desired_algo)

                if do_reset:
                    extractor.reset_tracking()
                    dsp.reset()

                ok, frame, ts, fps, seq = self._mailbox.get(last_seq, timeout=0.05)
                if not ok or frame is None:
                    continue
                last_seq = seq

                if rot_deg != 0:
                    frame = self._rotate_frame(frame, rot_deg)

                extraction: ROIExtractionResult = extractor.process_frame(frame, ts)
                dsp_res: DSPResult = dsp.process_extraction(extraction)
                annotated_bgr = extractor.render_overlay(
                    frame_bgr=frame,
                    result=extraction,
                    sqi_status=dsp_res.sqi_status,
                    draw_mesh_points=True,
                )

                if self._logger.is_recording():
                    self._logger.log_result(dsp_res)

                self.telemetry_ready.emit(annotated_bgr, fps, extraction, dsp_res)
        except Exception as exc:
            self.worker_error.emit(f"DSP/Vision pipeline error: {exc}")
        finally:
            if extractor is not None:
                extractor.close()


class PipelineController(QObject):
    """Coordinates lifecycle of CaptureWorker and ProcessingWorker for MainWindow."""

    def __init__(self, window: MainWindow, logger: SessionLogger) -> None:
        super().__init__(window)
        self._window = window
        self._logger = logger
        self._mailbox: LatestFrameMailbox | None = None
        self._capture_worker: CaptureWorker | None = None
        self._proc_worker: ProcessingWorker | None = None

        self._window.start_requested.connect(self.start_pipeline)
        self._window.stop_requested.connect(self.stop_pipeline)
        self._window.algorithm_changed.connect(self._on_algorithm_changed)
        self._window.rotation_changed.connect(self._on_rotation_changed)
        self._window.reset_requested.connect(self._on_reset_requested)

    def _create_video_source(self, cfg: dict[str, Any]) -> BaseVideoSource:
        src_type = str(cfg.get("type", "webcam"))
        if src_type == "mobile":
            return MobileStreamSource(stream_url=str(cfg.get("stream_url", "")))
        if src_type == "video_file":
            return DatasetVideoSource(
                source_path=str(cfg.get("file_path", "")),
                realtime_pacing=True,
                loop=False,
            )
        cam_idx = int(cfg.get("camera_index", CONFIG.DEFAULT_CAMERA_INDEX))
        return WebcamSource(camera_index=cam_idx)

    def start_pipeline(self, cfg: dict[str, Any]) -> None:
        self.stop_pipeline()

        source = self._create_video_source(cfg)
        algo_str = str(cfg.get("algorithm", "POS")).upper()
        algo: AlgorithmType = algo_str if algo_str in ("POS", "CHROM") else "POS"  # type: ignore[assignment]
        rot_deg = int(cfg.get("rotation_deg", 0))

        self._mailbox = LatestFrameMailbox()
        self._proc_worker = ProcessingWorker(
            mailbox=self._mailbox,
            logger=self._logger,
            initial_algorithm=algo,
            initial_rotation_deg=rot_deg,
            parent=self,
        )
        self._capture_worker = CaptureWorker(
            source=source,
            mailbox=self._mailbox,
            parent=self,
        )

        self._capture_worker.source_ready.connect(self._on_source_ready)
        self._capture_worker.capture_ended.connect(self._on_capture_ended)
        self._proc_worker.telemetry_ready.connect(self._window.update_telemetry)
        self._proc_worker.worker_error.connect(self._on_worker_error)

        self._proc_worker.start()
        self._capture_worker.start()

    def stop_pipeline(self) -> None:
        if self._capture_worker is not None:
            self._capture_worker.stop()
        if self._proc_worker is not None:
            self._proc_worker.stop()
        if self._mailbox is not None:
            self._mailbox.close()

        if self._capture_worker is not None:
            self._capture_worker.wait(2000)
            self._capture_worker = None
        if self._proc_worker is not None:
            self._proc_worker.wait(2000)
            self._proc_worker = None
        self._mailbox = None

    def _on_source_ready(self, ok: bool, info: str) -> None:
        if ok:
            self._window.set_running_state(info)
        else:
            self.stop_pipeline()
            self._window.set_stopped_state(info)
            QMessageBox.warning(self._window, "Camera Connection Failed", info)

    def _on_capture_ended(self, reason: str) -> None:
        self.stop_pipeline()
        self._window.set_stopped_state(reason)

    def _on_worker_error(self, error_msg: str) -> None:
        self.stop_pipeline()
        self._window.set_stopped_state(error_msg)
        QMessageBox.critical(self._window, "Pipeline Error", error_msg)

    def _on_algorithm_changed(self, algo: str) -> None:
        if self._proc_worker is not None:
            self._proc_worker.set_algorithm(algo)

    def _on_rotation_changed(self, deg: int) -> None:
        if self._proc_worker is not None:
            self._proc_worker.set_rotation(deg)

    def _on_reset_requested(self) -> None:
        if self._proc_worker is not None:
            self._proc_worker.request_reset()


def main() -> int:
    """Initialize Qt Application and launch the rPPG Vital Signs Workstation."""
    CONFIG.DATA_DIR.mkdir(parents=True, exist_ok=True)
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("rPPG Vital Signs Workstation v2.0")
    app.setStyleSheet(DARK_STYLESHEET)

    logger = SessionLogger()
    window = MainWindow(session_logger=logger)
    controller = PipelineController(window=window, logger=logger)
    window._controller_ref = controller  # Keep strong reference alive

    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
