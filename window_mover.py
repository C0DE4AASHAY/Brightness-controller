"""
Closed-fist gesture -> Windowed mode + real-time active window movement.

Behavior:
  1. Closed Fist Detection:
     When all five fingers are closed into a fist for FIST_CONFIRM_FRAMES
     consecutive frames:
       * Inspect the active foreground window (Windows).
       * If it is maximized, switch it to windowed mode (SW_RESTORE) without
         minimizing or closing it.
  2. Real-Time Window Movement:
     While the closed fist remains held, continuously track the fist's palm
     center relative to its initial reference position and move the active
     window smoothly left, right, up, or down in real time.

Guards against jitter and sudden jumps:
  * Multi-frame confirmation (FIST_CONFIRM_FRAMES) rejects brief hand closing.
  * Waits for maximized -> windowed transition to finish before anchoring
    initial reference coordinates (zero initial jump).
  * ExponentialSmoother + per-frame step cap + spatial deadzone eliminate
    jitter while keeping latency low.
  * Uses SWP_ASYNCWINDOWPOS + SWP_NOSIZE + SWP_NOZORDER + SWP_NOACTIVATE so
    the camera/detection loop never stalls waiting on another app's UI thread.
"""

from __future__ import annotations

import ctypes
import logging
import math
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np

from config import Config
from filters import ExponentialSmoother
from finger_state import get_fist_center, is_closed_fist_pose
from hand_tracker import HandData

log = logging.getLogger(__name__)

# Win32 constants
SW_RESTORE = 9

SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_ASYNCWINDOWPOS = 0x4000

SM_CXSCREEN = 0
SM_CYSCREEN = 1
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# Window classes that represent desktop/shell surfaces and should never be moved.
_IGNORED_WINDOW_CLASSES = frozenset({
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow",
})

# How long to wait (seconds) for an asynchronous un-maximize to settle.
_RESTORE_WAIT_TIMEOUT = 0.35

# Minimum pixels of window width/titlebar kept inside screen bounds.
_SCREEN_EDGE_MARGIN_X = 100
_SCREEN_EDGE_MARGIN_Y = 60


class WindowBackend(Protocol):
    """Abstraction over OS window APIs (real Win32 or mock for self-tests)."""

    def get_foreground_window(self) -> Optional[int]: ...
    def is_valid_window(self, hwnd: int) -> bool: ...
    def is_maximized(self, hwnd: int) -> bool: ...
    def restore_window(self, hwnd: int) -> bool: ...
    def get_window_rect(self, hwnd: int) -> Optional[Tuple[int, int, int, int]]: ...
    def move_window(self, hwnd: int, x: int, y: int) -> bool: ...
    def get_screen_metrics(self) -> Tuple[int, int, int, int, int, int]: ...


class _Win32WindowBackend:
    """Windows user32 backend for inspecting and moving foreground windows."""

    def __init__(self) -> None:
        self._user32 = None
        if sys.platform.startswith("win"):
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.IsWindow.argtypes = [wintypes.HWND]
            user32.IsWindow.restype = wintypes.BOOL
            user32.IsWindowVisible.argtypes = [wintypes.HWND]
            user32.IsWindowVisible.restype = wintypes.BOOL
            user32.IsIconic.argtypes = [wintypes.HWND]
            user32.IsIconic.restype = wintypes.BOOL
            user32.IsZoomed.argtypes = [wintypes.HWND]
            user32.IsZoomed.restype = wintypes.BOOL
            user32.ShowWindowAsync.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.ShowWindowAsync.restype = wintypes.BOOL
            user32.GetWindowRect.argtypes = [
                wintypes.HWND, ctypes.POINTER(wintypes.RECT)
            ]
            user32.GetWindowRect.restype = wintypes.BOOL
            user32.SetWindowPos.argtypes = [
                wintypes.HWND, wintypes.HWND,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = wintypes.BOOL
            user32.GetClassNameW.argtypes = [
                wintypes.HWND, wintypes.LPWSTR, ctypes.c_int
            ]
            user32.GetClassNameW.restype = ctypes.c_int
            user32.GetSystemMetrics.argtypes = [ctypes.c_int]
            user32.GetSystemMetrics.restype = ctypes.c_int
            self._user32 = user32

    def get_foreground_window(self) -> Optional[int]:
        if self._user32 is None:
            return None
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd or not self.is_valid_window(int(hwnd)):
            return None
        buf = ctypes.create_unicode_buffer(128)
        self._user32.GetClassNameW(hwnd, buf, 128)
        if buf.value in _IGNORED_WINDOW_CLASSES:
            return None
        return int(hwnd)

    def is_valid_window(self, hwnd: int) -> bool:
        if self._user32 is None or not hwnd:
            return False
        h = wintypes.HWND(hwnd)
        return bool(
            self._user32.IsWindow(h)
            and self._user32.IsWindowVisible(h)
            and not self._user32.IsIconic(h)
        )

    def is_maximized(self, hwnd: int) -> bool:
        if self._user32 is None or not hwnd:
            return False
        return bool(self._user32.IsZoomed(wintypes.HWND(hwnd)))

    def restore_window(self, hwnd: int) -> bool:
        """Restore a maximized window to normal windowed mode (never minimize/close)."""
        if self._user32 is None or not hwnd:
            return False
        return bool(self._user32.ShowWindowAsync(wintypes.HWND(hwnd), SW_RESTORE))

    def get_window_rect(self, hwnd: int) -> Optional[Tuple[int, int, int, int]]:
        if self._user32 is None or not hwnd:
            return None
        rect = wintypes.RECT()
        if not self._user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return None
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))

    def move_window(self, hwnd: int, x: int, y: int) -> bool:
        if self._user32 is None or not hwnd:
            return False
        flags = SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS
        return bool(
            self._user32.SetWindowPos(
                wintypes.HWND(hwnd), None, int(x), int(y), 0, 0, flags
            )
        )

    def get_screen_metrics(self) -> Tuple[int, int, int, int, int, int]:
        if self._user32 is None:
            return (1920, 1080, 0, 0, 1920, 1080)
        pw = max(1, int(self._user32.GetSystemMetrics(SM_CXSCREEN)))
        ph = max(1, int(self._user32.GetSystemMetrics(SM_CYSCREEN)))
        vx = int(self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = max(pw, int(self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
        vh = max(ph, int(self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
        return (pw, ph, vx, vy, vw, vh)


@dataclass
class WindowMoveResult:
    """Per-frame status for closed-fist windowed mode & window tracking."""

    enabled: bool = True
    fist_detected: bool = False
    confirm_progress: float = 0.0
    active: bool = False
    windowed_triggered: bool = False
    moved: bool = False
    fist_center: Optional[np.ndarray] = None
    window_pos: Optional[Tuple[int, int]] = None
    delta_px: Tuple[int, int] = (0, 0)


class FistWindowController:
    """
    Detects a closed fist to switch a maximized window to windowed mode and
    smoothly move the active window along with the fist in real time.
    """

    def __init__(
        self,
        config: Config,
        backend: Optional[WindowBackend] = None,
    ) -> None:
        self.config = config
        self._backend: WindowBackend = (
            backend if backend is not None else _Win32WindowBackend()
        )
        self._confirm_count: int = 0
        self._active: bool = False
        self._hwnd: Optional[int] = None
        self._anchor_pending: bool = False
        self._restore_started_at: Optional[float] = None
        self._lost_since: Optional[float] = None
        self._resuming_from_gap: bool = False

        self._ref_fist_pos: Optional[np.ndarray] = None
        self._ref_win_pos: Optional[np.ndarray] = None
        self._win_size: Tuple[int, int] = (800, 600)
        self._last_applied_pos: Optional[Tuple[int, int]] = None
        self._pos_smoother = ExponentialSmoother(config.fist_smoothing_tau)

    @property
    def active(self) -> bool:
        return self._active

    def reset(self) -> None:
        """Stop fist tracking and clear anchor state."""
        self._confirm_count = 0
        self._active = False
        self._hwnd = None
        self._anchor_pending = False
        self._restore_started_at = None
        self._lost_since = None
        self._resuming_from_gap = False
        self._ref_fist_pos = None
        self._ref_win_pos = None
        self._last_applied_pos = None
        self._pos_smoother.reset()

    def update(
        self,
        hand: HandData,
        dt: float,
        now: float,
        suppressed: bool = False,
        frame_size: Optional[Tuple[int, int]] = None,
    ) -> WindowMoveResult:
        """Advance closed-fist detection and window tracking by one frame."""
        cfg = self.config
        if not cfg.window_move_enabled or suppressed:
            self.reset()
            return WindowMoveResult(enabled=cfg.window_move_enabled)

        is_fist = hand.detected and is_closed_fist_pose(hand)
        fist_center = get_fist_center(hand) if is_fist else None

        if not is_fist or fist_center is None:
            return self._handle_non_fist(now)

        # Fist pose is present this frame.
        self._lost_since = None

        if not self._active:
            self._confirm_count += 1
            needed = max(1, cfg.fist_confirm_frames)
            progress = min(1.0, self._confirm_count / float(needed))
            if self._confirm_count < needed:
                return WindowMoveResult(
                    fist_detected=True,
                    confirm_progress=progress,
                    fist_center=fist_center,
                )
            return self._activate(fist_center, dt, now)

        # Currently active: validate target window is still alive.
        if self._hwnd is None or not self._backend.is_valid_window(self._hwnd):
            self.reset()
            return WindowMoveResult(enabled=True)

        # If waiting for asynchronous SW_RESTORE to finish, anchor once un-maximized.
        if self._anchor_pending:
            timed_out = (
                self._restore_started_at is not None
                and (now - self._restore_started_at) >= _RESTORE_WAIT_TIMEOUT
            )
            if not self._backend.is_maximized(self._hwnd) or timed_out:
                self._capture_anchor(fist_center, dt)
            return WindowMoveResult(
                fist_detected=True,
                confirm_progress=1.0,
                active=True,
                fist_center=fist_center,
                window_pos=self._last_applied_pos,
            )

        if self._ref_fist_pos is None or self._ref_win_pos is None:
            self._capture_anchor(fist_center, dt)
            return WindowMoveResult(
                fist_detected=True,
                confirm_progress=1.0,
                active=True,
                fist_center=fist_center,
                window_pos=self._last_applied_pos,
            )

        # If recovering from a brief tracking gap, re-anchor seamlessly so the
        # window never jumps on resume.
        if self._resuming_from_gap:
            self._resuming_from_gap = False
            self._reanchor_at_current_pos(fist_center, dt)
            return WindowMoveResult(
                fist_detected=True,
                confirm_progress=1.0,
                active=True,
                fist_center=fist_center,
                window_pos=self._last_applied_pos,
            )

        return self._track_movement(fist_center, dt, frame_size)

    # -- internal state transitions -----------------------------------------
    def _handle_non_fist(self, now: float) -> WindowMoveResult:
        if not self._active:
            self._confirm_count = 0
            return WindowMoveResult(enabled=True)

        # Active tracking: hold state across brief frame dropouts.
        if self._lost_since is None:
            self._lost_since = now
        if (now - self._lost_since) <= self.config.fist_lost_grace:
            self._resuming_from_gap = True
            return WindowMoveResult(
                fist_detected=False,
                confirm_progress=1.0,
                active=True,
                window_pos=self._last_applied_pos,
            )

        self.reset()
        return WindowMoveResult(enabled=True)

    def _activate(
        self, fist_center: np.ndarray, dt: float, now: float
    ) -> WindowMoveResult:
        hwnd = self._backend.get_foreground_window()
        if hwnd is None:
            # Stay armed without crashing; retry next frame if a window focuses.
            return WindowMoveResult(
                fist_detected=True,
                confirm_progress=1.0,
                fist_center=fist_center,
            )

        self._active = True
        self._hwnd = hwnd
        self._resuming_from_gap = False

        windowed_triggered = False
        if self._backend.is_maximized(hwnd):
            self._backend.restore_window(hwnd)
            windowed_triggered = True
            log.info("Closed fist confirmed -> switched window (hwnd=%s) to windowed mode", hwnd)
        else:
            log.info("Closed fist confirmed -> tracking active window (hwnd=%s)", hwnd)

        if self._backend.is_maximized(hwnd):
            # OS is still asynchronously un-maximizing; defer anchor to avoid jumping.
            self._anchor_pending = True
            self._restore_started_at = now
        else:
            self._capture_anchor(fist_center, dt)

        return WindowMoveResult(
            fist_detected=True,
            confirm_progress=1.0,
            active=True,
            windowed_triggered=windowed_triggered,
            fist_center=fist_center,
            window_pos=self._last_applied_pos,
        )

    def _capture_anchor(self, fist_center: np.ndarray, dt: float) -> None:
        self._anchor_pending = False
        self._restore_started_at = None
        if self._hwnd is None:
            return
        rect = self._backend.get_window_rect(self._hwnd)
        if rect is None:
            self.reset()
            return

        left, top, right, bottom = rect
        self._win_size = (max(100, right - left), max(60, bottom - top))
        self._ref_win_pos = np.array([float(left), float(top)], dtype=np.float64)
        self._ref_fist_pos = fist_center.astype(np.float64).copy()
        self._last_applied_pos = (int(left), int(top))
        self._pos_smoother.tau = self.config.fist_smoothing_tau
        self._pos_smoother.reset()
        self._pos_smoother.update(self._ref_win_pos, dt)

    def _reanchor_at_current_pos(self, fist_center: np.ndarray, dt: float) -> None:
        if self._last_applied_pos is not None:
            self._ref_win_pos = np.array(
                [float(self._last_applied_pos[0]), float(self._last_applied_pos[1])],
                dtype=np.float64,
            )
            self._ref_fist_pos = fist_center.astype(np.float64).copy()
            self._pos_smoother.reset()
            self._pos_smoother.update(self._ref_win_pos, dt)
        else:
            self._capture_anchor(fist_center, dt)

    def _track_movement(
        self,
        fist_center: np.ndarray,
        dt: float,
        frame_size: Optional[Tuple[int, int]],
    ) -> WindowMoveResult:
        cfg = self.config
        frame_w = float(frame_size[0] if frame_size else cfg.camera_width)
        frame_h = float(frame_size[1] if frame_size else cfg.camera_height)
        frame_w = max(1.0, frame_w)
        frame_h = max(1.0, frame_h)

        primary_w, primary_h, vx, vy, vw, vh = self._backend.get_screen_metrics()

        dx_norm = (float(fist_center[0]) - float(self._ref_fist_pos[0])) / frame_w
        dy_norm = (float(fist_center[1]) - float(self._ref_fist_pos[1])) / frame_h

        raw_x = float(self._ref_win_pos[0]) + dx_norm * primary_w * cfg.fist_move_sensitivity
        raw_y = float(self._ref_win_pos[1]) + dy_norm * primary_h * cfg.fist_move_sensitivity

        # Keep titlebar visible and accessible within virtual screen bounds.
        win_w, _ = self._win_size
        min_x = float(vx - win_w + _SCREEN_EDGE_MARGIN_X)
        max_x = float(vx + vw - _SCREEN_EDGE_MARGIN_X)
        min_y = float(vy)
        max_y = float(vy + vh - _SCREEN_EDGE_MARGIN_Y)

        clamped_target = np.array(
            [
                min(max(raw_x, min_x), max_x),
                min(max(raw_y, min_y), max_y),
            ],
            dtype=np.float64,
        )

        self._pos_smoother.tau = cfg.fist_smoothing_tau
        smoothed = np.asarray(
            self._pos_smoother.update(clamped_target, dt), dtype=np.float64
        )

        # Cap single-frame jumps in case a landmark glitches.
        if self._last_applied_pos is not None:
            prev = np.array(
                [float(self._last_applied_pos[0]), float(self._last_applied_pos[1])],
                dtype=np.float64,
            )
            step = smoothed - prev
            step_len = float(np.linalg.norm(step))
            if step_len > cfg.fist_max_step_px:
                smoothed = prev + step * (cfg.fist_max_step_px / step_len)

        new_x = int(round(smoothed[0]))
        new_y = int(round(smoothed[1]))

        moved = False
        if self._last_applied_pos is None:
            moved = True
        else:
            dist = math.hypot(
                new_x - self._last_applied_pos[0],
                new_y - self._last_applied_pos[1],
            )
            if dist >= cfg.fist_move_deadzone_px:
                moved = True

        if moved and self._hwnd is not None:
            self._backend.move_window(self._hwnd, new_x, new_y)
            self._last_applied_pos = (new_x, new_y)

        cur_pos = self._last_applied_pos if self._last_applied_pos else (new_x, new_y)
        delta_px = (
            cur_pos[0] - int(round(self._ref_win_pos[0])),
            cur_pos[1] - int(round(self._ref_win_pos[1])),
        )

        return WindowMoveResult(
            fist_detected=True,
            confirm_progress=1.0,
            active=True,
            moved=moved,
            fist_center=fist_center,
            window_pos=cur_pos,
            delta_px=delta_px,
        )
