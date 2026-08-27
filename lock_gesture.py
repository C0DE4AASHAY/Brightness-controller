"""
Horizontal swipe  ->  lock the workstation (Windows).

A self-contained gesture detector that runs *alongside* the brightness state
machine. Point with your index finger and swipe horizontally in the air
and the screen locks. It shares no state with gesture_controller.py -- it only
reads the same per-frame HandData -- so the brightness pinch and this lock
gesture cannot interfere with each other.

How the swipe is detected
-------------------------
Every frame the index fingertip's recent path (the last LOCK_LINE_WINDOW
seconds) is kept in a ring buffer. Each frame we:

  1. measure the total horizontal displacement (max_x - min_x) in
     hand-lengths,
  2. measure the maximum vertical deviation from the starting Y position,
  3. check that the path is "straight enough" by requiring the vertical
     deviation to be a small fraction of the horizontal travel.

When the horizontal displacement reaches LOCK_LINE_MIN_LENGTH hand-lengths
and the path passes the straightness check, the gesture fires.

Three guards stop it firing during normal use:

  * Pointing-pose gate: a path is collected only while the hand is pointing
    (index extended, the other fingers curled). A thumb-index pinch drag -- the
    brightness gesture -- is never a pointing pose, so its motion is never fed
    to the swipe detector at all.
  * Straightness gate: the vertical deviation relative to horizontal travel
    must stay below LOCK_LINE_MAX_VERTICAL_RATIO.  A circle or random waving
    produces too much vertical spread to pass.
  * Cooldown: after a lock the detector sleeps for LOCK_LINE_COOLDOWN seconds
    and restarts from an empty path, so one swipe locks exactly once.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

from config import Config
from hand_tracker import (
    HandData,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    WRIST,
)

log = logging.getLogger(__name__)

# A path shorter than this (seconds) cannot be a deliberate swipe; it guards
# against a one-frame tracking glitch momentarily satisfying the length test.
MIN_PATH_TIME = 0.15

# The displacement sum is meaningless with only a handful of points.
MIN_SAMPLES = 6

# Index-extended margin: the index tip must be at least this much farther from
# the wrist than its PIP joint to count as "pointing".
_INDEX_EXTEND_MARGIN = 1.05


@dataclass
class LockGestureResult:
    """Per-frame lock-gesture status, for the UI and the logger."""

    enabled: bool = True
    pointing: bool = False
    progress: float = 0.0          # 0..1 fraction of the required travel
    shape_ok: bool = False         # straightness gate satisfied
    triggered: bool = False        # True only on the frame the lock fires
    center: Optional[np.ndarray] = None   # midpoint of the swipe, pixels (for UI)
    normalized_length: float = 0.0        # horizontal travel / hand length


def lock_workstation() -> bool:
    """
    Lock the screen. Windows-only; a logged no-op elsewhere.

    Uses the standard Win32 call user32.LockWorkStation() -- exactly what
    Win+L does. Fully reversible (the user just signs back in) and needs no
    elevation.
    """
    import sys

    if not sys.platform.startswith("win"):
        log.warning("Lock gesture ignored: locking is Windows-only "
                    "(platform=%s)", sys.platform)
        return False
    try:
        import ctypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        if user32.LockWorkStation():
            return True
        log.error("LockWorkStation() failed (error %d)",
                  ctypes.get_last_error())
        return False
    except Exception:
        log.exception("Could not lock the workstation")
        return False


class LineLockDetector:
    """
    Detects a horizontal swipe of the index fingertip.

    One instance per session. Feed it every frame's HandData via update(); when
    the returned result.triggered is True, the caller locks the screen (see
    main.py). Holds its own path history and cooldown; reset() clears them.
    """

    def __init__(self, config: Config):
        self.config = config
        self._samples: Deque[Tuple[float, np.ndarray]] = deque()
        self._cooldown_until: float = 0.0

    def reset(self) -> None:
        """Forget the current path (called when the hand is lost)."""
        self._samples.clear()

    def update(self, hand: HandData, now: float) -> LockGestureResult:
        """Advance the detector by one frame."""
        cfg = self.config

        if not cfg.lock_gesture_enabled:
            self._samples.clear()
            return LockGestureResult(enabled=False)

        # In cooldown after a lock: ignore input and rebuild from scratch.
        if now < self._cooldown_until:
            self._samples.clear()
            return LockGestureResult()

        if not (hand.detected and self._is_pointing(hand)):
            # Collect a path only while pointing, so a pinch drag (the
            # brightness gesture) is never mistaken for the start of a swipe.
            self._samples.clear()
            return LockGestureResult(pointing=False)

        self._samples.append(
            (now, np.asarray(hand.index_tip, dtype=np.float64).copy()))
        self._prune(now)

        if len(self._samples) < MIN_SAMPLES:
            return LockGestureResult(pointing=True)

        pts = np.array([p for _, p in self._samples], dtype=np.float64)
        scale = hand.hand_scale if hand.hand_scale > 0.0 else 1.0

        # Horizontal displacement in hand-lengths
        x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
        horizontal = (x_max - x_min) / scale

        # Vertical deviation: max spread from starting Y
        y_start = float(pts[0, 1])
        y_deviations = np.abs(pts[:, 1] - y_start)
        max_vertical = float(y_deviations.max()) / scale

        # Straightness check: vertical deviation must be small relative
        # to horizontal travel
        straight_ok = (
            horizontal > 0.0
            and max_vertical <= cfg.lock_line_max_vertical_ratio * horizontal
        )

        # Length check
        length_ok = horizontal >= cfg.lock_line_min_length

        shape_ok = straight_ok and length_ok

        required = max(1e-6, cfg.lock_line_min_length)
        progress = min(1.0, horizontal / required) if straight_ok else 0.0

        span = self._samples[-1][0] - self._samples[0][0]

        triggered = (
            shape_ok
            and span >= MIN_PATH_TIME
        )

        if triggered:
            self._cooldown_until = now + cfg.lock_line_cooldown
            self._samples.clear()
            log.debug("Swipe recognised: travel=%.2f hand-lengths, "
                      "v_ratio=%.2f",
                      horizontal,
                      max_vertical / horizontal if horizontal > 0 else 0)

        # Midpoint of the swipe for UI drawing
        center = pts.mean(axis=0) if len(pts) > 0 else None

        return LockGestureResult(
            pointing=True,
            progress=progress,
            shape_ok=shape_ok,
            triggered=triggered,
            center=center,
            normalized_length=horizontal,
        )

    # -- helpers ------------------------------------------------------------
    def _prune(self, now: float) -> None:
        window = self.config.lock_line_window
        while self._samples and (now - self._samples[0][0]) > window:
            self._samples.popleft()

    def _is_pointing(self, hand: HandData) -> bool:
        """
        True when the hand is an index-finger point: index extended, the other
        fingers curled.

        Uses distance-from-wrist, which is orientation independent: an extended
        finger's tip is farther from the wrist than its PIP joint, while a
        curled finger's tip folds back and comes closer.
        """
        if not self.config.lock_require_pointing:
            return True

        lm = hand.landmarks
        if lm is None:
            # No landmarks (e.g. a synthetic minimal hand): the pose cannot be
            # evaluated, so do not block. Real tracking always supplies them.
            return True

        wrist = lm[WRIST]

        def extended(tip_i: int, pip_i: int, margin: float = 1.0) -> bool:
            d_tip = np.linalg.norm(lm[tip_i] - wrist)
            d_pip = np.linalg.norm(lm[pip_i] - wrist)
            return d_tip > d_pip * margin

        index_out = extended(INDEX_TIP, INDEX_PIP, _INDEX_EXTEND_MARGIN)
        curled = sum(
            not extended(tip_i, pip_i)
            for tip_i, pip_i in (
                (MIDDLE_TIP, MIDDLE_PIP),
                (RING_TIP, RING_PIP),
                (PINKY_TIP, PINKY_PIP),
            )
        )
        # Index clearly out and at least two of the remaining fingers curled --
        # lenient enough for a natural point (the pinky often drifts) yet
        # distinct from an open hand (nothing curled) or a pinch (index in).
        return index_out and curled >= 2
