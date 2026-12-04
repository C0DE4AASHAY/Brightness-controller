"""
Double Close-and-Open Fist Gesture  ->  Take screenshot and save to Desktop.

Sequence:
  Close fist (1) -> Open hand (1) -> Close fist (2) -> Open hand (2)
  => Captures a screenshot and saves it as a PNG file on the user's Desktop.

Guards:
  * Consecutive frame confirmation (SCREENSHOT_POSE_CONFIRM_FRAMES) for both
    closed-fist and open-hand poses so single-frame noise cannot count.
  * Transitional frames between fist and open hand are ignored smoothly.
  * Sequence timeout (SCREENSHOT_SEQUENCE_TIMEOUT) ensures an old single close
    does not pair with a later gesture.
  * Long fist holds (> SCREENSHOT_MAX_CLOSE_DURATION) or active window dragging
    reset the sequence so moving a window never triggers a screenshot.
  * Cooldown (SCREENSHOT_COOLDOWN) prevents duplicate screenshots.
  * Asynchronous background save so camera FPS never stalls.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable, Optional

import cv2
import numpy as np

from config import Config
from finger_state import (
    get_fist_center,
    is_closed_fist_pose,
    is_open_hand_pose,
)
from hand_tracker import HandData

log = logging.getLogger(__name__)

# Windows SHGetFolderPathW CSIDL for the user's real Desktop directory.
_CSIDL_DESKTOPDIRECTORY = 0x0010
_MAX_PATH = 260

# Maximum time without any hand detection before resetting an in-progress cycle.
_HAND_LOST_RESET_TIMEOUT = 0.6


class _CycleState(Enum):
    IDLE = 0
    CLOSED_1 = 1
    OPEN_1 = 2
    CLOSED_2 = 3


@dataclass
class ScreenshotResult:
    """Per-frame status for the double close/open fist screenshot gesture."""

    enabled: bool = True
    cycles_completed: int = 0             # 0, 1, or 2 (on trigger frame)
    in_fist: bool = False                 # currently holding closed phase
    sequence_active: bool = False         # True once first close begins
    progress: float = 0.0                 # 0.0 -> 0.25 -> 0.50 -> 0.75 -> 1.0
    triggered: bool = False               # True only on the frame screenshot fires
    saved_path: str = ""                  # Path of saved screenshot on trigger frame
    cooldown_remaining: float = 0.0
    hand_center: Optional[np.ndarray] = None


def get_desktop_directory() -> str:
    """Resolve the user's Desktop folder cleanly (handles OneDrive relocation on Windows)."""
    if sys.platform.startswith("win"):
        try:
            buf = ctypes.create_unicode_buffer(_MAX_PATH)
            res = ctypes.windll.shell32.SHGetFolderPathW(
                None, _CSIDL_DESKTOPDIRECTORY, None, 0, buf
            )
            if res == 0 and buf.value and os.path.isdir(buf.value):
                return buf.value
        except Exception:
            pass
    return os.path.join(os.path.expanduser("~"), "Desktop")


def _next_screenshot_path(desktop_dir: str) -> str:
    """Generate a unique timestamped PNG path on Desktop."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base = f"screenshot_{stamp}"
    candidate = os.path.join(desktop_dir, f"{base}.png")
    idx = 1
    while os.path.exists(candidate):
        candidate = os.path.join(desktop_dir, f"{base}_{idx:02d}.png")
        idx += 1
    return candidate


def _grab_and_save_sync(path: str) -> bool:
    """Capture the full screen and save to `path`. Returns True on success."""
    try:
        from PIL import ImageGrab

        try:
            img = ImageGrab.grab(all_screens=True)
        except TypeError:
            img = ImageGrab.grab()
        img.save(path, format="PNG")
        log.info("Screenshot saved to %s", path)
        return True
    except Exception as exc:
        log.debug("PIL.ImageGrab failed (%s); trying Win32 GDI fallback", exc)

    if not sys.platform.startswith("win"):
        log.warning("Screenshot failed: no non-Windows fallback available")
        return False

    return _grab_win32_gdi(path)


def _grab_win32_gdi(path: str) -> bool:
    """Pure Win32 GDI screenshot fallback -> PNG via OpenCV."""
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    vx = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
    vy = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
    vw = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
    vh = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
    if vw <= 0 or vh <= 0:
        vx, vy = 0, 0
        vw = int(user32.GetSystemMetrics(0))
        vh = int(user32.GetSystemMetrics(1))

    hdc_screen = user32.GetDC(None)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
    hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, vw, vh)
    old_obj = gdi32.SelectObject(hdc_mem, hbmp)

    SRCCOPY = 0x00CC0020
    CAPTUREBLT = 0x40000000
    gdi32.BitBlt(hdc_mem, 0, 0, vw, vh, hdc_screen, vx, vy, SRCCOPY | CAPTUREBLT)

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.c_uint32),
            ("biWidth", ctypes.c_int32),
            ("biHeight", ctypes.c_int32),
            ("biPlanes", ctypes.c_uint16),
            ("biBitCount", ctypes.c_uint16),
            ("biCompression", ctypes.c_uint32),
            ("biSizeImage", ctypes.c_uint32),
            ("biXPelsPerMeter", ctypes.c_int32),
            ("biYPelsPerMeter", ctypes.c_int32),
            ("biClrUsed", ctypes.c_uint32),
            ("biClrImportant", ctypes.c_uint32),
        ]

    bmi = _BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.biWidth = vw
    bmi.biHeight = -vh  # top-down DIB
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bmi.biCompression = 0  # BI_RGB

    buf = ctypes.create_string_buffer(vw * vh * 4)
    lines = gdi32.GetDIBits(hdc_mem, hbmp, 0, vh, buf, ctypes.byref(bmi), 0)

    gdi32.SelectObject(hdc_mem, old_obj)
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(None, hdc_screen)

    if lines != vh:
        log.error("Win32 GDI GetDIBits failed (lines=%d expected=%d)", lines, vh)
        return False

    arr = np.frombuffer(buf, dtype=np.uint8).reshape((vh, vw, 4))
    bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    ok = cv2.imwrite(path, bgr)
    if ok:
        log.info("Screenshot saved (GDI) to %s", path)
    else:
        log.error("cv2.imwrite failed writing screenshot to %s", path)
    return bool(ok)


def capture_screenshot_async(desktop_dir: Optional[str] = None) -> str:
    """
    Determine destination Desktop path and capture/save on a background thread
    so the webcam loop never stalls. Returns the target file path.
    """
    target_dir = desktop_dir or get_desktop_directory()
    os.makedirs(target_dir, exist_ok=True)
    path = _next_screenshot_path(target_dir)

    threading.Thread(
        target=_grab_and_save_sync,
        args=(path,),
        name="screenshot-capture",
        daemon=True,
    ).start()
    return path


class ScreenshotDetector:
    """
    Detects closing and opening the fist 2 times to take a screenshot and save
    it to the Desktop.
    """

    def __init__(
        self,
        config: Config,
        capture_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.config = config
        self._capture_fn: Callable[[], str] = (
            capture_fn if capture_fn is not None else capture_screenshot_async
        )
        self._state: _CycleState = _CycleState.IDLE
        self._closed_confirm: int = 0
        self._open_confirm: int = 0
        self._sequence_start: Optional[float] = None
        self._close_started_at: Optional[float] = None
        self._hand_lost_since: Optional[float] = None
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        self._state = _CycleState.IDLE
        self._closed_confirm = 0
        self._open_confirm = 0
        self._sequence_start = None
        self._close_started_at = None
        self._hand_lost_since = None

    def update(
        self,
        hand: HandData,
        now: float,
        suppressed: bool = False,
        window_moved: bool = False,
    ) -> ScreenshotResult:
        """Advance double fist close/open detection by one frame."""
        cfg = self.config
        if not cfg.screenshot_enabled or suppressed or window_moved:
            self.reset()
            return ScreenshotResult(enabled=cfg.screenshot_enabled)

        cooldown_rem = max(0.0, self._cooldown_until - now)
        if now < self._cooldown_until:
            self.reset()
            return ScreenshotResult(enabled=True, cooldown_remaining=cooldown_rem)

        if not hand.detected or hand.landmarks is None:
            if self._state is not _CycleState.IDLE:
                if self._hand_lost_since is None:
                    self._hand_lost_since = now
                elif (now - self._hand_lost_since) > _HAND_LOST_RESET_TIMEOUT:
                    self.reset()
            self._closed_confirm = 0
            self._open_confirm = 0
            return self._build_result(hand_center=None)

        self._hand_lost_since = None

        # Sequence timeout check
        if (
            self._state is not _CycleState.IDLE
            and self._sequence_start is not None
            and (now - self._sequence_start) > cfg.screenshot_sequence_timeout
        ):
            self.reset()

        # Long single-close timeout (distinguishes window dragging hold from quick pump)
        if (
            self._state in (_CycleState.CLOSED_1, _CycleState.CLOSED_2)
            and self._close_started_at is not None
            and (now - self._close_started_at) > cfg.screenshot_max_close_duration
        ):
            self.reset()

        closed_pose = is_closed_fist_pose(hand)
        open_pose = is_open_hand_pose(hand)
        center = get_fist_center(hand)

        if closed_pose:
            self._closed_confirm += 1
            self._open_confirm = 0
        elif open_pose:
            self._open_confirm += 1
            self._closed_confirm = 0
        else:
            # Transitional frame: clear raw frame counters without wiping sequence
            self._closed_confirm = 0
            self._open_confirm = 0

        needed = max(1, cfg.screenshot_pose_confirm_frames)
        closed_confirmed = self._closed_confirm >= needed
        open_confirmed = self._open_confirm >= needed

        triggered = False
        saved_path = ""

        if self._state is _CycleState.IDLE:
            if closed_confirmed:
                self._state = _CycleState.CLOSED_1
                self._sequence_start = now
                self._close_started_at = now
                self._closed_confirm = 0
        elif self._state is _CycleState.CLOSED_1:
            if open_confirmed:
                self._state = _CycleState.OPEN_1
                self._close_started_at = None
                self._open_confirm = 0
        elif self._state is _CycleState.OPEN_1:
            if closed_confirmed:
                self._state = _CycleState.CLOSED_2
                self._close_started_at = now
                self._closed_confirm = 0
        elif self._state is _CycleState.CLOSED_2:
            if open_confirmed:
                triggered = True
                saved_path = self._capture_fn()
                self._cooldown_until = now + cfg.screenshot_cooldown
                log.info("Double fist close/open confirmed -> screenshot: %s", saved_path)
                self.reset()
                return ScreenshotResult(
                    enabled=True,
                    cycles_completed=2,
                    in_fist=False,
                    sequence_active=True,
                    progress=1.0,
                    triggered=True,
                    saved_path=saved_path,
                    cooldown_remaining=cfg.screenshot_cooldown,
                    hand_center=center,
                )

        return self._build_result(hand_center=center)

    def _build_result(self, hand_center: Optional[np.ndarray]) -> ScreenshotResult:
        progress_map = {
            _CycleState.IDLE: 0.0,
            _CycleState.CLOSED_1: 0.25,
            _CycleState.OPEN_1: 0.50,
            _CycleState.CLOSED_2: 0.75,
        }
        cycles = 1 if self._state in (_CycleState.OPEN_1, _CycleState.CLOSED_2) else 0
        return ScreenshotResult(
            enabled=True,
            cycles_completed=cycles,
            in_fist=self._state in (_CycleState.CLOSED_1, _CycleState.CLOSED_2),
            sequence_active=self._state is not _CycleState.IDLE,
            progress=progress_map[self._state],
            triggered=False,
            hand_center=hand_center,
        )
