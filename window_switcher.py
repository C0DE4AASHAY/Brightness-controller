"""
Window / application switching via gestures:

1. Gesture: Index Finger Only + Horizontal Swipe (Primary)
   → Extend ONLY the index finger and move horizontally left/right.
   → Move left: previous application (Alt+Shift+Tab).
   → Move right: next application (Alt+Tab).
   → Vertical finger movement is ignored.

2. Gesture: Five Fingers Come Together (5-Finger Gather)
   → Touch all five fingertips together into a cluster.
   → Switches to the next application (Alt+Tab).

3. Gesture: Swipe Left / Right while pinching
   → Switch to previous / next application.

Guards against accidental triggers:
  * Multi-frame pose confirmation (WINDOW_SWITCH_CONFIRM_FRAMES) for index-only.
  * Minimum gather hold time (multi-frame confirmation) for 5-finger gather.
  * Minimum horizontal swipe distance (in hand-lengths) and directional consistency.
  * Minimum time window -- a one-frame glitch cannot trigger.
  * Cooldown after each switch to prevent rapid repeated switching.
  * Straightness gate: vertical deviation must be small relative to
    horizontal travel (rejects vertical movement, circles, and random waving).
"""

from __future__ import annotations

import ctypes
import logging
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Optional, Tuple

import numpy as np

from config import Config
from finger_state import detect_five_finger_gather, is_index_only_pose
from hand_tracker import HandData

log = logging.getLogger(__name__)


class SwipeDirection(Enum):
    NONE = "NONE"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


@dataclass
class WindowSwitchResult:
    """Per-frame result from the window switch detector."""

    enabled: bool = True
    pinch_active: bool = False
    index_only_active: bool = False
    five_finger_active: bool = False
    gather_progress: float = 0.0      # 0..1 progress through 5-finger hold time
    gather_centroid: Optional[np.ndarray] = None
    swiping: bool = False
    direction: SwipeDirection = SwipeDirection.NONE
    progress: float = 0.0             # 0..1 fraction of minimum swipe distance
    triggered: bool = False           # True only on the trigger frame
    trigger_type: str = ""            # "Index Swipe RIGHT", "5-Finger Gather", etc.
    cooldown_remaining: float = 0.0   # seconds until next switch allowed



# Minimum frames needed to consider a swipe valid.
MIN_SWIPE_SAMPLES = 5

# Minimum time (seconds) a swipe must span.
MIN_SWIPE_TIME = 0.10

# A swipe faster than this (hand-lengths/sec) is probably a tracking glitch.
MAX_SWIPE_VELOCITY = 25.0

# Grace period (seconds) to keep index-only pose state across 1-2 dropped frames.
_INDEX_POSE_GRACE = 0.08


class WindowSwitchDetector:
    """
    Detects window switching gestures:
      1. Index finger only + horizontal swipe → Alt+Tab / Alt+Shift+Tab
      2. Five fingers coming together (5-Finger Gather) → Alt+Tab
      3. Horizontal swipe while pinching/gathered → Alt+Tab or Alt+Shift+Tab

    One instance per session. Feed it every frame's HandData + pinch state.
    """

    def __init__(self, config: Config):
        self.config = config
        self._samples: Deque[Tuple[float, np.ndarray]] = deque()
        self._cooldown_until: float = 0.0
        self._last_direction: SwipeDirection = SwipeDirection.NONE
        self._gather_since: Optional[float] = None
        self._gather_latched: bool = False
        self._index_confirm_count: int = 0
        self._index_lost_since: Optional[float] = None

    def reset(self) -> None:
        self._samples.clear()
        self._last_direction = SwipeDirection.NONE
        self._gather_since = None
        self._gather_latched = False
        self._index_confirm_count = 0
        self._index_lost_since = None

    def update(
        self,
        hand: HandData,
        pinch_active: bool,
        now: float,
        suppressed: bool = False,
    ) -> WindowSwitchResult:
        """Advance by one frame."""
        cfg = self.config

        if not cfg.window_switch_enabled or suppressed:
            self.reset()
            return WindowSwitchResult(enabled=cfg.window_switch_enabled)

        # In cooldown
        in_cooldown = now < self._cooldown_until
        cooldown_rem = max(0.0, self._cooldown_until - now)

        # 1. Check 5-finger gather
        is_five_finger = False
        centroid = None
        if cfg.five_finger_gather_enabled and hand.detected:
            is_five_finger, _, centroid = detect_five_finger_gather(
                hand,
                start_threshold=cfg.five_finger_gather_start,
                release_threshold=cfg.five_finger_gather_release,
                currently_latched=self._gather_latched,
            )

        gather_progress = 0.0
        if is_five_finger:
            if self._gather_since is None:
                self._gather_since = now
            hold_time = max(1e-4, cfg.five_finger_gather_hold_time)
            gather_progress = min(1.0, (now - self._gather_since) / hold_time)
        else:
            self._gather_since = None
            self._gather_latched = False

        # 2. Check Index-Finger-Only pose (with multi-frame confirmation & flicker grace)
        raw_index_only = (
            hand.detected
            and not is_five_finger
            and not pinch_active
            and is_index_only_pose(hand)
        )
        index_only_confirmed = False
        if raw_index_only:
            self._index_lost_since = None
            self._index_confirm_count += 1
            if self._index_confirm_count >= max(1, cfg.window_switch_confirm_frames):
                index_only_confirmed = True
        else:
            if self._index_confirm_count >= max(1, cfg.window_switch_confirm_frames):
                if self._index_lost_since is None:
                    self._index_lost_since = now
                if (now - self._index_lost_since) <= _INDEX_POSE_GRACE:
                    # Keep confirmed state across brief 1-2 frame flicker, without
                    # adding invalid samples.
                    index_only_confirmed = True
                else:
                    self._index_confirm_count = 0
                    self._index_lost_since = None
            else:
                self._index_confirm_count = 0
                self._index_lost_since = None

        # Active modes for horizontal swipe tracking:
        #   - Index finger only (confirmed)
        #   - 5-finger gather
        #   - Thumb-index pinch
        active_for_switch = index_only_confirmed or is_five_finger or pinch_active

        if not (hand.detected and active_for_switch):
            self._samples.clear()
            return WindowSwitchResult(
                pinch_active=pinch_active,
                index_only_active=index_only_confirmed,
                five_finger_active=is_five_finger,
                gather_progress=gather_progress,
                gather_centroid=centroid,
                cooldown_remaining=cooldown_rem,
            )

        # Do not accumulate swipe samples during cooldown so leftover motion
        # cannot immediately trigger another switch when cooldown ends.
        if in_cooldown:
            self._samples.clear()
            return WindowSwitchResult(
                pinch_active=pinch_active,
                index_only_active=index_only_confirmed,
                five_finger_active=is_five_finger,
                gather_progress=gather_progress,
                gather_centroid=centroid,
                cooldown_remaining=cooldown_rem,
            )

        # Pick tracking point: index tip for index-only, centroid for 5F, else pinch midpoint
        if index_only_confirmed:
            sample_point = hand.index_tip.copy() if raw_index_only else None
        elif is_five_finger and centroid is not None:
            sample_point = centroid
        else:
            sample_point = hand.midpoint.copy()

        if sample_point is not None:
            self._samples.append((now, sample_point))
        self._prune(now)

        # Evaluate horizontal swipe motion
        direction = SwipeDirection.NONE
        swipe_progress = 0.0
        swipe_triggered = False

        if len(self._samples) >= MIN_SWIPE_SAMPLES:
            pts = np.array([p for _, p in self._samples], dtype=np.float64)
            scale = hand.hand_scale if hand.hand_scale > 0.0 else 1.0

            x_start = float(pts[0, 0])
            x_end = float(pts[-1, 0])
            horizontal_displacement = (x_end - x_start) / scale

            x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
            horizontal_travel = (x_max - x_min) / scale

            y_start = float(pts[0, 1])
            y_spread = float(pts[:, 1].max() - pts[:, 1].min()) / scale
            y_dev_from_start = float(np.abs(pts[:, 1] - y_start).max()) / scale
            max_vertical = max(y_spread, y_dev_from_start)

            straight_ok = (
                horizontal_travel > 0.0
                and max_vertical <= cfg.window_switch_max_vertical_ratio * horizontal_travel
            )
            directional_ok = abs(horizontal_displacement) >= 0.70 * horizontal_travel

            min_dist = cfg.window_switch_min_distance
            swipe_progress = (
                min(1.0, abs(horizontal_displacement) / max(1e-6, min_dist))
                if straight_ok
                else 0.0
            )

            if (
                abs(horizontal_displacement) >= min_dist
                and straight_ok
                and directional_ok
            ):
                direction = (
                    SwipeDirection.RIGHT
                    if horizontal_displacement > 0
                    else SwipeDirection.LEFT
                )

            span = self._samples[-1][0] - self._samples[0][0]
            velocity = abs(horizontal_displacement) / max(span, 1e-6)

            if (
                velocity <= MAX_SWIPE_VELOCITY
                and direction is not SwipeDirection.NONE
                and span >= MIN_SWIPE_TIME
            ):
                swipe_triggered = True

        # Determine trigger
        triggered = False
        trigger_type = ""

        # Case A: Horizontal swipe triggered (Index-only, 5-finger, or pinch)
        if swipe_triggered:
            triggered = True
            mode_label = "Index Swipe" if index_only_confirmed else "Swipe"
            trigger_type = f"{mode_label} {direction.value}"
            self._cooldown_until = now + cfg.window_switch_cooldown
            self._last_direction = direction
            self._gather_latched = is_five_finger
            self._samples.clear()
            log.info("Window switch: %s", trigger_type)
            _perform_window_switch(direction)

        # Case B: 5-finger gather held long enough without swiping
        elif is_five_finger and not self._gather_latched and gather_progress >= 1.0:
            triggered = True
            trigger_type = "5-Finger Gather"
            direction = SwipeDirection.RIGHT
            self._cooldown_until = now + cfg.window_switch_cooldown
            self._last_direction = direction
            self._gather_latched = True
            self._samples.clear()
            log.info("Window switch: 5-finger gather confirmed → next window")
            _perform_window_switch(direction)

        return WindowSwitchResult(
            pinch_active=pinch_active,
            index_only_active=index_only_confirmed,
            five_finger_active=is_five_finger,
            gather_progress=gather_progress,
            gather_centroid=centroid,
            swiping=len(self._samples) >= MIN_SWIPE_SAMPLES and swipe_progress > 0.05,
            direction=direction,
            progress=swipe_progress,
            triggered=triggered,
            trigger_type=trigger_type,
            cooldown_remaining=cooldown_rem,
        )

    def _prune(self, now: float) -> None:
        window = self.config.window_switch_swipe_window
        while self._samples and (now - self._samples[0][0]) > window:
            self._samples.popleft()


def _perform_window_switch(direction: SwipeDirection) -> None:
    """
    Simulate Alt+Tab (next) or Alt+Shift+Tab (previous) using SendInput.

    Uses ctypes + user32 SendInput for reliability on Windows.
    """
    import sys

    if not sys.platform.startswith("win"):
        log.warning("Window switching is Windows-only (platform=%s)", sys.platform)
        return

    try:
        _send_alt_tab(direction == SwipeDirection.LEFT)
    except Exception:
        log.exception("Failed to perform window switch")


# --- Low-level keyboard simulation via SendInput ---

VK_MENU = 0x12      # Alt
VK_TAB = 0x09       # Tab
VK_SHIFT = 0x10     # Shift

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002

ULONG_PTR = ctypes.c_size_t


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", _INPUT_UNION),
    ]


def _make_key_event(vk: int, up: bool = False) -> _INPUT:
    flags = KEYEVENTF_KEYUP if up else 0
    inp = _INPUT(type=INPUT_KEYBOARD)
    inp.union.ki.wVk = vk
    inp.union.ki.wScan = 0
    inp.union.ki.dwFlags = flags
    inp.union.ki.time = 0
    inp.union.ki.dwExtraInfo = 0
    return inp


def _send_alt_tab(shift: bool = False) -> None:
    """Send Alt+Tab (or Alt+Shift+Tab) via SendInput with keybd_event fallback."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    events = []
    # Key down: Alt, [Shift], Tab
    events.append(_make_key_event(VK_MENU, False))
    if shift:
        events.append(_make_key_event(VK_SHIFT, False))
    events.append(_make_key_event(VK_TAB, False))

    # Key up: Tab, [Shift], Alt  (reverse order)
    events.append(_make_key_event(VK_TAB, True))
    if shift:
        events.append(_make_key_event(VK_SHIFT, True))
    events.append(_make_key_event(VK_MENU, True))

    n = len(events)
    arr = (_INPUT * n)(*events)
    user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int]
    user32.SendInput.restype = ctypes.c_uint
    result = user32.SendInput(n, arr, ctypes.sizeof(_INPUT))

    if result != n:
        err = ctypes.get_last_error()
        log.warning(
            "SendInput returned %d (expected %d), error=%d; falling back to keybd_event",
            result, n, err,
        )
        _send_alt_tab_keybd_event(shift)


def _send_alt_tab_keybd_event(shift: bool = False) -> None:
    """Fallback using keybd_event in case SendInput is blocked."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.keybd_event(VK_MENU, 0, 0, 0)
    if shift:
        user32.keybd_event(VK_SHIFT, 0, 0, 0)
    user32.keybd_event(VK_TAB, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(VK_TAB, 0, KEYEVENTF_KEYUP, 0)
    if shift:
        user32.keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
