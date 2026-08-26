"""
Air-drawn circle  ->  lock the workstation (Windows).

A self-contained gesture detector that runs *alongside* the brightness state
machine. Point with your index finger and draw a circle ("O" / "0") in the air
and the screen locks. It shares no state with gesture_controller.py -- it only
reads the same per-frame HandData -- so the brightness pinch and this lock
gesture cannot interfere with each other.

How the circle is detected -- winding number, not shape matching
----------------------------------------------------------------
Every frame the index fingertip's recent path (the last LOCK_CIRCLE_WINDOW
seconds) is kept in a ring buffer. Each frame we:

  1. take the centroid of those points,
  2. sum the *signed* turning angle of the fingertip around that centroid,
     unwrapping each step into (-pi, pi] so one full loop accumulates 2*pi.

When |accumulated angle| reaches LOCK_CIRCLE_TURNS full turns the gesture
fires. This is robust in ways naive shape matching is not:

  * A back-and-forth wave has a turning angle that oscillates around zero and
    can never accumulate a full turn in one direction.
  * The circle's size does not matter -- angle is scale free. A radius gate
    (normalized by hand size) only rejects circles too small to be deliberate.

Three guards stop it firing during normal use:

  * Pointing-pose gate: a path is collected only while the hand is pointing
    (index extended, the other fingers curled). A thumb-index pinch drag -- the
    brightness gesture -- is never a pointing pose, so its motion is never fed
    to the circle detector at all.
  * Roundness gate: the winding sum around a centroid is ill-defined when the
    path runs *through* the centroid (a straight wave does exactly that, and it
    can spuriously accumulate turning). Requiring every path point to stay a
    reasonable fraction of the mean radius away from the centroid rejects that
    degenerate case -- a real circle keeps a near-constant radius; a wave does
    not.
  * Cooldown: after a lock the detector sleeps for LOCK_CIRCLE_COOLDOWN seconds
    and restarts from an empty path, so one circle locks exactly once.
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

TWO_PI = 2.0 * math.pi

# A path shorter than this (seconds) cannot be a deliberate circle; it guards
# against a one-frame tracking glitch momentarily satisfying the angle test.
MIN_PATH_TIME = 0.25

# The winding sum is meaningless with only a handful of points.
MIN_SAMPLES = 8

# Every point of a real circle stays at roughly the mean radius. If the closest
# point falls below this fraction of the mean, the path ran through its own
# centre (a wave, not a loop) and the turning angle cannot be trusted.
MIN_RADIUS_RATIO = 0.35

# Index-extended margin: the index tip must be at least this much farther from
# the wrist than its PIP joint to count as "pointing".
_INDEX_EXTEND_MARGIN = 1.05


@dataclass
class LockGestureResult:
    """Per-frame lock-gesture status, for the UI and the logger."""

    enabled: bool = True
    pointing: bool = False
    progress: float = 0.0          # 0..1 fraction of the required turning
    shape_ok: bool = False         # radius + roundness gates both satisfied
    triggered: bool = False        # True only on the frame the lock fires
    center: Optional[np.ndarray] = None   # path centroid, pixels (for the UI)
    normalized_radius: float = 0.0        # mean radius / hand length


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


class CircleLockDetector:
    """
    Detects an air-drawn circle of the index fingertip.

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
            # brightness gesture) is never mistaken for the start of a circle.
            self._samples.clear()
            return LockGestureResult(pointing=False)

        self._samples.append(
            (now, np.asarray(hand.index_tip, dtype=np.float64).copy()))
        self._prune(now)

        if len(self._samples) < MIN_SAMPLES:
            return LockGestureResult(pointing=True)

        pts = np.array([p for _, p in self._samples], dtype=np.float64)
        center = pts.mean(axis=0)
        distances = np.linalg.norm(pts - center, axis=1)
        mean_radius = float(distances.mean())
        scale = hand.hand_scale if hand.hand_scale > 0.0 else 1.0
        normalized_radius = mean_radius / scale

        radius_ok = normalized_radius >= cfg.lock_circle_min_radius
        round_ok = (
            mean_radius > 0.0
            and float(distances.min()) >= MIN_RADIUS_RATIO * mean_radius
        )
        shape_ok = radius_ok and round_ok

        winding = self._winding_angle(pts, center)
        span = self._samples[-1][0] - self._samples[0][0]
        required = max(1e-6, cfg.lock_circle_turns * TWO_PI)
        progress = min(1.0, abs(winding) / required) if shape_ok else 0.0

        triggered = (
            shape_ok
            and span >= MIN_PATH_TIME
            and abs(winding) >= required
        )
        if triggered:
            self._cooldown_until = now + cfg.lock_circle_cooldown
            self._samples.clear()
            log.debug("Circle recognised: winding=%.2f rad, r=%.2f hand-lengths",
                      winding, normalized_radius)

        return LockGestureResult(
            pointing=True,
            progress=progress,
            shape_ok=shape_ok,
            triggered=triggered,
            center=center,
            normalized_radius=normalized_radius,
        )

    # -- geometry -----------------------------------------------------------
    def _prune(self, now: float) -> None:
        window = self.config.lock_circle_window
        while self._samples and (now - self._samples[0][0]) > window:
            self._samples.popleft()

    @staticmethod
    def _winding_angle(pts: np.ndarray, center: np.ndarray) -> float:
        """
        Signed total turning of the points around `center`, in radians.

        Each step's angle change is unwrapped into (-pi, pi] before summing, so
        a genuine loop accumulates +/-2*pi while a wave cancels out near zero.
        """
        rel = pts - center
        angles = np.arctan2(rel[:, 1], rel[:, 0])
        diffs = np.diff(angles)
        diffs = (diffs + math.pi) % TWO_PI - math.pi   # wrap into (-pi, pi]
        return float(np.sum(diffs))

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
