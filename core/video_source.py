"""
Decoupled video acquisition layer supporting local webcams, offline benchmark
datasets, and network mobile camera streams (HTTP/MJPEG/RTSP).

Includes:
- Warm-up frame capture prior to optional exposure locking on Windows DirectShow
  so webcams never lock onto dark uninitialized sensor frames.
- Automatic URL normalization for smartphone stream URLs (e.g., appending
  `/video` when only `http://IP:4747` is entered).
"""

from __future__ import annotations

import os
import platform
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from config import CONFIG


class VideoSourceError(RuntimeError):
    """Raised when a video acquisition source fails to initialize or read."""


class BaseVideoSource(ABC):
    """Abstract base class for all camera and video file inputs."""

    def __init__(self, source_name: str) -> None:
        self._source_name: str = source_name
        self._is_opened: bool = False
        self._frame_count: int = 0
        self._fps_ema: float = 0.0
        self._last_frame_ts: float | None = None
        self._resolution: tuple[int, int] = (0, 0)
        self._metadata: dict[str, Any] = {}
        self._lock: threading.RLock = threading.RLock()

    @abstractmethod
    def open(self) -> bool:
        """Initialize the underlying capture device or stream."""
        raise NotImplementedError("Subclasses must implement `open()`.")

    @abstractmethod
    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """
        Read a single BGR frame along with a monotonic timestamp in seconds.

        Returns:
            Tuple of `(success, frame_bgr, timestamp_sec)`.
        """
        raise NotImplementedError("Subclasses must implement `read_frame()`.")

    @abstractmethod
    def release(self) -> None:
        """Release all capture hardware or network resources cleanly."""
        raise NotImplementedError("Subclasses must implement `release()`.")

    def is_opened(self) -> bool:
        """Return True if the video source is currently active and open."""
        with self._lock:
            return self._is_opened

    def get_actual_fps(self) -> float:
        """Return exponentially smoothed real-time frames per second."""
        with self._lock:
            return self._fps_ema

    def get_resolution(self) -> tuple[int, int]:
        """Return current frame resolution as `(width, height)`."""
        with self._lock:
            return self._resolution

    def get_frame_count(self) -> int:
        """Return total number of frames read since `open()`."""
        with self._lock:
            return self._frame_count

    def get_metadata(self) -> dict[str, Any]:
        """Return diagnostic metadata dictionary for UI display and logging."""
        with self._lock:
            meta = dict(self._metadata)
            meta["source_name"] = self._source_name
            meta["is_opened"] = self._is_opened
            meta["actual_fps"] = round(self._fps_ema, 2)
            meta["resolution"] = self._resolution
            meta["frames_read"] = self._frame_count
            return meta

    def _update_fps_stats(self, current_ts: float) -> None:
        """Update internal FPS estimator using monotonic timestamp delta."""
        if self._last_frame_ts is not None:
            dt = current_ts - self._last_frame_ts
            if dt > 1e-6:
                inst_fps = 1.0 / dt
                if self._fps_ema <= 0.0:
                    self._fps_ema = inst_fps
                else:
                    self._fps_ema = 0.85 * self._fps_ema + 0.15 * inst_fps
        self._last_frame_ts = current_ts
        self._frame_count += 1

    def __enter__(self) -> BaseVideoSource:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class WebcamSource(BaseVideoSource):
    """
    Live local webcam capture source with Windows DirectShow optimization,
    sensor auto-exposure warm-up before optional locking, and low-latency buffering.
    """

    def __init__(
        self,
        camera_index: int = CONFIG.DEFAULT_CAMERA_INDEX,
        width: int = CONFIG.DEFAULT_FRAME_WIDTH,
        height: int = CONFIG.DEFAULT_FRAME_HEIGHT,
        target_fps: float = CONFIG.DEFAULT_CAMERA_FPS,
        lock_exposure: bool = False,
        lock_white_balance: bool = True,
    ) -> None:
        super().__init__(source_name=f"Webcam #{camera_index}")
        self._camera_index: int = int(camera_index)
        self._target_width: int = int(width)
        self._target_height: int = int(height)
        self._target_fps: float = float(target_fps)
        self._lock_exposure: bool = bool(lock_exposure)
        self._lock_white_balance: bool = bool(lock_white_balance)
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        """Open the local webcam, allow sensor exposure warm-up, and configure properties."""
        with self._lock:
            if self._is_opened and self._cap is not None:
                return True

            self.release()

            if platform.system() == "Windows":
                cap = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
                backend_used = "CAP_DSHOW"
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self._camera_index, cv2.CAP_ANY)
                    backend_used = "CAP_ANY"
            else:
                cap = cv2.VideoCapture(self._camera_index)
                backend_used = "DEFAULT"

            if not cap.isOpened():
                cap.release()
                self._is_opened = False
                return False

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_height)
            cap.set(cv2.CAP_PROP_FPS, self._target_fps)

            # Allow camera ISP / auto-exposure to settle across warm-up frames
            # before optionally locking white balance / exposure.
            actual_w, actual_h = self._target_width, self._target_height
            for _ in range(8):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    actual_h, actual_w = frame.shape[:2]

            exposure_locked = False
            if self._lock_exposure:
                manual_val = 0.25 if backend_used == "CAP_DSHOW" else 1.0
                exposure_locked = bool(cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_val))

            wb_locked = False
            if self._lock_white_balance:
                wb_locked = bool(cap.set(cv2.CAP_PROP_AUTO_WB, 0.0))

            self._cap = cap
            self._resolution = (actual_w, actual_h)
            self._is_opened = True
            self._frame_count = 0
            self._fps_ema = 0.0
            self._last_frame_ts = None
            self._metadata = {
                "type": "webcam",
                "camera_index": self._camera_index,
                "backend": backend_used,
                "reported_fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 2),
                "exposure_locked": exposure_locked,
                "wb_locked": wb_locked,
            }
            return True

    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """Grab the next webcam frame and stamp it immediately upon arrival."""
        with self._lock:
            if not self._is_opened or self._cap is None:
                return False, None, time.perf_counter()

            ret, frame = self._cap.read()
            ts = time.perf_counter()

            if not ret or frame is None or frame.size == 0:
                return False, None, ts

            self._resolution = (frame.shape[1], frame.shape[0])
            self._update_fps_stats(ts)
            return True, frame, ts

    def release(self) -> None:
        """Close the webcam capture handle."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._is_opened = False


class DatasetVideoSource(BaseVideoSource):
    """
    Offline video file or image-sequence reader for scientific dataset benchmarking
    (e.g., UBFC-rPPG `.avi`/`.mp4` or PURE image frame directories).

    Generates deterministic timestamps strictly aligned with the native frame rate
    of the recording, with optional real-time playback pacing for live GUI demos.
    """

    SUPPORTED_IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")

    def __init__(
        self,
        source_path: str | Path,
        realtime_pacing: bool = False,
        loop: bool = False,
        override_fps: float | None = None,
    ) -> None:
        path_obj = Path(source_path).resolve()
        super().__init__(source_name=f"Dataset: {path_obj.name}")
        self._path: Path = path_obj
        self._realtime_pacing: bool = bool(realtime_pacing)
        self._loop: bool = bool(loop)
        self._override_fps: float | None = override_fps

        self._cap: cv2.VideoCapture | None = None
        self._image_files: list[Path] = []
        self._is_image_sequence: bool = False
        self._native_fps: float = CONFIG.TARGET_FS
        self._total_frames: int = 0
        self._current_index: int = 0
        self._playback_start_perf: float = 0.0

    def open(self) -> bool:
        """Open a video file or directory of sequential PNG/JPG frames."""
        with self._lock:
            self.release()

            if not self._path.exists():
                return False

            if self._path.is_dir():
                files = sorted(
                    p
                    for p in self._path.iterdir()
                    if p.is_file() and p.suffix.lower() in self.SUPPORTED_IMAGE_EXTS
                )
                if not files:
                    return False

                sample = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
                if sample is None:
                    return False

                self._image_files = files
                self._is_image_sequence = True
                self._total_frames = len(files)
                self._native_fps = (
                    float(self._override_fps)
                    if self._override_fps and self._override_fps > 0
                    else CONFIG.TARGET_FS
                )
                self._resolution = (sample.shape[1], sample.shape[0])
            else:
                cap = cv2.VideoCapture(str(self._path))
                if not cap.isOpened():
                    cap.release()
                    return False

                reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
                if self._override_fps and self._override_fps > 0:
                    native_fps = float(self._override_fps)
                elif 1.0 <= reported_fps <= 240.0:
                    native_fps = reported_fps
                else:
                    native_fps = CONFIG.TARGET_FS

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                self._cap = cap
                self._is_image_sequence = False
                self._native_fps = native_fps
                self._total_frames = max(total, 0)
                self._resolution = (width, height)

            self._current_index = 0
            self._frame_count = 0
            self._fps_ema = self._native_fps
            self._last_frame_ts = None
            self._playback_start_perf = time.perf_counter()
            self._is_opened = True
            self._metadata = {
                "type": "dataset_sequence" if self._is_image_sequence else "dataset_video",
                "file_path": str(self._path),
                "native_fps": round(self._native_fps, 3),
                "total_frames": self._total_frames,
                "realtime_pacing": self._realtime_pacing,
            }
            return True

    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """Read the next frame with exact dataset-aligned timestamp."""
        with self._lock:
            if not self._is_opened:
                return False, None, time.perf_counter()

            if self._realtime_pacing and self._current_index > 0:
                target_wall_time = self._playback_start_perf + (
                    self._current_index / self._native_fps
                )
                remaining = target_wall_time - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(remaining)

            frame: np.ndarray | None = None
            if self._is_image_sequence:
                if self._current_index >= self._total_frames:
                    if self._loop and self._total_frames > 0:
                        self._current_index = 0
                        self._playback_start_perf = time.perf_counter()
                    else:
                        return False, None, time.perf_counter()

                frame = cv2.imread(
                    str(self._image_files[self._current_index]),
                    cv2.IMREAD_COLOR,
                )
                if frame is None:
                    return False, None, time.perf_counter()
            else:
                if self._cap is None:
                    return False, None, time.perf_counter()

                ret, frame = self._cap.read()
                if not ret or frame is None:
                    if self._loop and self._total_frames > 0:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._current_index = 0
                        self._playback_start_perf = time.perf_counter()
                        ret, frame = self._cap.read()
                    if not ret or frame is None:
                        return False, None, time.perf_counter()

            dataset_ts = self._playback_start_perf + (
                self._current_index / self._native_fps
            )
            self._current_index += 1
            self._resolution = (frame.shape[1], frame.shape[0])
            self._frame_count += 1
            self._fps_ema = self._native_fps
            self._last_frame_ts = dataset_ts
            return True, frame, dataset_ts

    def get_native_fps(self) -> float:
        """Return the native frame rate of the dataset video."""
        return self._native_fps

    def get_total_frames(self) -> int:
        """Return total number of frames in the dataset video."""
        return self._total_frames

    def get_progress(self) -> float:
        """Return playback completion percentage in range [0.0, 100.0]."""
        if self._total_frames <= 0:
            return 0.0
        return min(100.0, (self._current_index / self._total_frames) * 100.0)

    def release(self) -> None:
        """Release video file handle and clear sequence buffers."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._image_files = []
            self._is_opened = False


class MobileStreamSource(BaseVideoSource):
    """
    Universal network camera stream receiver for smartphone cameras
    (e.g., DroidCam HTTP/MJPEG or IP Webcam HTTP/RTSP URLs).

    Automatically normalizes bare HTTP host:port URLs by appending `/video`,
    and runs a dedicated non-blocking reader thread with automatic reconnect.
    """

    def __init__(
        self,
        stream_url: str,
        auto_reconnect: bool = True,
        reconnect_interval_sec: float = CONFIG.MOBILE_RECONNECT_INTERVAL_SEC,
        max_reconnect_attempts: int = CONFIG.MOBILE_MAX_RECONNECT_ATTEMPTS,
    ) -> None:
        cleaned_url = self._normalize_stream_url(stream_url)
        super().__init__(source_name=f"Mobile Stream ({cleaned_url})")
        self._stream_url: str = cleaned_url
        self._auto_reconnect: bool = bool(auto_reconnect)
        self._reconnect_interval_sec: float = float(reconnect_interval_sec)
        self._max_reconnect_attempts: int = int(max_reconnect_attempts)

        self._cap: cv2.VideoCapture | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event: threading.Event = threading.Event()
        self._frame_ready_event: threading.Event = threading.Event()

        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._last_consumed_seq: int = 0
        self._reconnect_count: int = 0

    @staticmethod
    def _normalize_stream_url(raw_url: str) -> str:
        """Ensure HTTP smartphone camera URLs include `/video` if path is omitted."""
        url = raw_url.strip()
        if not url:
            return ""
        if "://" not in url:
            url = f"http://{url}"
        parsed = urlparse(url)
        if parsed.scheme in ("http", "https") and parsed.path in ("", "/"):
            url = url.rstrip("/") + "/video"
        return url

    def _connect_capture(self) -> cv2.VideoCapture | None:
        """Attempt to open the network stream via OpenCV FFmpeg/default backend."""
        if not self._stream_url:
            return None

        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
        )
        cap = cv2.VideoCapture(self._stream_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self._stream_url)

        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def open(self) -> bool:
        """Connect to the mobile camera stream and start the background reader."""
        with self._lock:
            if self._is_opened:
                return True

            self.release()
            cap = self._connect_capture()
            if cap is None:
                return False

            ret, first_frame = cap.read()
            ts = time.perf_counter()
            if not ret or first_frame is None or first_frame.size == 0:
                cap.release()
                return False

            self._cap = cap
            self._latest_frame = first_frame
            self._latest_ts = ts
            self._latest_seq = 1
            self._last_consumed_seq = 0
            self._resolution = (first_frame.shape[1], first_frame.shape[0])
            self._is_opened = True
            self._reconnect_count = 0
            self._stop_event.clear()
            self._frame_ready_event.set()

            self._metadata = {
                "type": "mobile_stream",
                "stream_url": self._stream_url,
                "auto_reconnect": self._auto_reconnect,
                "reconnect_count": 0,
            }

            self._reader_thread = threading.Thread(
                target=self._stream_reader_loop,
                name="MobileStreamReader",
                daemon=True,
            )
            self._reader_thread.start()
            return True

    def _stream_reader_loop(self) -> None:
        """Continuously drain incoming network frames and handle reconnects."""
        attempts = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                if not self._auto_reconnect or attempts >= self._max_reconnect_attempts:
                    break
                attempts += 1
                self._reconnect_count += 1
                with self._lock:
                    self._metadata["reconnect_count"] = self._reconnect_count
                time.sleep(self._reconnect_interval_sec)
                new_cap = self._connect_capture()
                if new_cap is not None:
                    with self._lock:
                        self._cap = new_cap
                    attempts = 0
                continue

            ret, frame = cap.read()
            ts = time.perf_counter()
            if not ret or frame is None or frame.size == 0:
                cap.release()
                with self._lock:
                    self._cap = None
                continue

            attempts = 0
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = ts
                self._latest_seq += 1
                self._resolution = (frame.shape[1], frame.shape[0])
            self._frame_ready_event.set()

        with self._lock:
            self._is_opened = False

    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """Return the freshest network frame without stale queue latency."""
        if not self._is_opened:
            return False, None, time.perf_counter()

        if self._latest_seq == self._last_consumed_seq:
            self._frame_ready_event.wait(timeout=0.1)

        with self._lock:
            if self._latest_frame is None or self._latest_seq == self._last_consumed_seq:
                return False, None, time.perf_counter()

            frame_copy = self._latest_frame.copy()
            ts = self._latest_ts
            self._last_consumed_seq = self._latest_seq
            self._frame_ready_event.clear()
            self._update_fps_stats(ts)
            return True, frame_copy, ts

    def release(self) -> None:
        """Stop the network reader thread and release the stream socket."""
        self._stop_event.set()
        self._frame_ready_event.set()

        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None

        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._latest_frame = None
            self._is_opened = False
