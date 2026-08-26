"""
Webcam capture with graceful failure and automatic reconnection.

A webcam can vanish mid-session -- unplugged, grabbed by another app, or put
to sleep by the OS. This wrapper turns that from a crash into a status
message: the main loop keeps running, the UI says the camera is gone, the
gesture controller resets to IDLE, and capture resumes by itself when the
device comes back.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config import Config

log = logging.getLogger(__name__)

RECONNECT_INTERVAL = 1.5   # seconds between reconnection attempts
FAILURE_THRESHOLD = 15     # consecutive bad reads before declaring it lost


class CameraError(RuntimeError):
    """Raised only when the camera cannot be opened at startup."""


class Camera:
    """Blocking VideoCapture wrapper with reconnect support."""

    def __init__(self, config: Config):
        self.config = config
        self._capture: Optional[cv2.VideoCapture] = None
        self._failures = 0
        self._last_attempt = 0.0
        self.connected = False
        self.width = config.camera_width
        self.height = config.camera_height

    # -- lifecycle ----------------------------------------------------------
    def open(self) -> None:
        """Open the camera, raising CameraError with real advice on failure."""
        capture = self._try_open()
        if capture is None:
            raise CameraError(
                f"Could not open camera index {self.config.camera_index}.\n"
                "Things to check:\n"
                "  * Another app (Zoom, Teams, Camera, OBS) may be using it.\n"
                "  * Windows Settings > Privacy & security > Camera:\n"
                "    'Let desktop apps access your camera' must be On.\n"
                "  * Try a different index: --camera 1\n"
                "  * A USB webcam may need to be replugged."
            )
        self._bind(capture)
        log.info("Camera %d opened at %dx%d (requested %dx%d @ %d fps)",
                 self.config.camera_index, self.width, self.height,
                 self.config.camera_width, self.config.camera_height,
                 self.config.camera_fps)

    def _try_open(self) -> Optional[cv2.VideoCapture]:
        cfg = self.config
        # CAP_DSHOW opens far faster than MSMF on Windows and is less fussy
        # about resolution changes. Fall back to the default backend for any
        # camera DirectShow refuses.
        backends: Tuple = (cv2.CAP_DSHOW, cv2.CAP_ANY)

        for backend in backends:
            try:
                capture = cv2.VideoCapture(cfg.camera_index, backend)
            except Exception:
                log.debug("VideoCapture raised for backend %s", backend,
                          exc_info=True)
                continue

            if not capture or not capture.isOpened():
                if capture:
                    capture.release()
                continue

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
            capture.set(cv2.CAP_PROP_FPS, cfg.camera_fps)
            # A 1-frame buffer keeps latency down; ignored by some drivers.
            try:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            ok, frame = capture.read()
            if not ok or frame is None:
                capture.release()
                continue

            return capture

        return None

    def _bind(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture
        self.connected = True
        self._failures = 0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        # Fall back to the requested size if the driver reports nothing.
        self.width = width or self.config.camera_width
        self.height = height or self.config.camera_height

    # -- per-frame ----------------------------------------------------------
    def read(self) -> Optional[np.ndarray]:
        """
        Grab a frame, or None if the camera is unavailable right now.

        Never raises: a disconnected camera is a normal condition here.
        """
        if self._capture is None:
            self._attempt_reconnect()
            return None

        try:
            ok, frame = self._capture.read()
        except Exception:
            log.debug("Frame read raised", exc_info=True)
            ok, frame = False, None

        if not ok or frame is None:
            self._failures += 1
            if self._failures >= FAILURE_THRESHOLD:
                log.warning("Camera stopped delivering frames; disconnecting")
                self._drop()
            return None

        if self._failures:
            log.info("Camera recovered after %d bad frames", self._failures)
        self._failures = 0

        if self.config.mirror_view:
            frame = cv2.flip(frame, 1)
        return frame

    def _drop(self) -> None:
        self.connected = False
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass
            self._capture = None
        self._last_attempt = time.monotonic()

    def _attempt_reconnect(self) -> None:
        now = time.monotonic()
        if now - self._last_attempt < RECONNECT_INTERVAL:
            return
        self._last_attempt = now
        log.info("Attempting to reconnect to camera %d...",
                 self.config.camera_index)
        capture = self._try_open()
        if capture is not None:
            self._bind(capture)
            log.info("Camera reconnected")

    # -- teardown -----------------------------------------------------------
    def release(self) -> None:
        self._drop()
        self.connected = False

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()
