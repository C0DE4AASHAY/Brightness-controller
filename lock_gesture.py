"""
Thumb + Index + Pinky Up (🤟)  ->  lock the workstation (Windows).

Replaces the old horizontal swipe gesture with an instant pose gesture:
when the webcam detects thumb, index, and pinky extended while middle
and ring are curled/folded, the workstation is locked immediately (Win+L).

Guards:
  * Strict pose classification: Thumb=UP, Index=UP, Pinky=UP, Middle=FOLDED, Ring=FOLDED.
  * Instant / short confirmation dwell (~0.05s) to reject single-frame tracking glitches.
  * Single-shot latch: will not trigger repeatedly while the hand is held in the pose.
  * Cooldown (3.0s): after locking, sleeps to prevent accidental double-locking.
  * 5-Finger Gather / Pinch protection: any pinch or 5-finger cluster disables the gesture.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import Config
from finger_state import detect_finger_states, detect_five_finger_gather
from hand_tracker import (
    HandData,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)

log = logging.getLogger(__name__)


@dataclass
class LockGestureResult:
    """Per-frame lock-gesture status, for the UI and the logger."""

    enabled: bool = True
    gesture_active: bool = False          # True when thumb + index + pinky are up
    progress: float = 0.0                 # 0..1 confirmation progress
    triggered: bool = False               # True only on the frame the lock fires
    center: Optional[np.ndarray] = None  # hand center for UI drawing
    cooldown_remaining: float = 0.0

    # Backward compatibility properties for UI and callers
    @property
    def pointing(self) -> bool:
        return self.gesture_active

    @property
    def shape_ok(self) -> bool:
        return self.gesture_active

    @property
    def normalized_length(self) -> float:
        return 1.0 if self.gesture_active else 0.0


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
    Detects the 'Thumb + Index + Pinky Up' (🤟) pose to lock the workstation.

    When thumb, index, and pinky are extended and middle and ring are folded,
    locks the screen instantly.
    """

    def __init__(self, config: Config):
        self.config = config
        self._cooldown_until: float = 0.0
        self._pose_since: Optional[float] = None
        self._latched: bool = False

    def reset(self) -> None:
        """Reset gesture detection state."""
        self._pose_since = None
        self._latched = False

    def update(
        self,
        hand: HandData,
        now: float,
        suppressed: bool = False,
    ) -> LockGestureResult:
        """
        Advance the detector by one frame.

        Parameters:
            hand: Current frame's hand tracking data.
            now: Monotonic timestamp in seconds.
            suppressed: When True, the detector is immediately reset and silenced.
                        Used to disable lock gesture during five-finger pinch/gather
                        or whenever non-lock fingers are active.
        """
        cfg = self.config

        if not cfg.lock_gesture_enabled or suppressed:
            self._pose_since = None
            self._latched = False
            return LockGestureResult(enabled=cfg.lock_gesture_enabled, gesture_active=False)

        # In cooldown after a lock: ignore input
        if now < self._cooldown_until:
            self._pose_since = None
            cooldown_rem = max(0.0, self._cooldown_until - now)
            return LockGestureResult(
                enabled=True,
                gesture_active=False,
                cooldown_remaining=cooldown_rem,
            )

        is_pose = hand.detected and self._is_lock_pose(hand)

        if not is_pose:
            self._pose_since = None
            self._latched = False
            return LockGestureResult(enabled=True, gesture_active=False)

        center = (
            hand.landmarks[INDEX_TIP].copy()
            if hand.landmarks is not None
            else hand.index_tip.copy()
        )

        # If already triggered for this gesture instance, wait until released
        if self._latched:
            return LockGestureResult(
                enabled=True,
                gesture_active=True,
                progress=1.0,
                triggered=False,
                center=center,
            )

        if self._pose_since is None:
            self._pose_since = now

        hold_time = getattr(cfg, "lock_hold_time", 0.05)
        elapsed = now - self._pose_since
        progress = 1.0 if hold_time <= 0 else min(1.0, elapsed / max(1e-6, hold_time))

        triggered = elapsed >= hold_time

        if triggered:
            self._latched = True
            cooldown = getattr(
                cfg, "lock_cooldown", getattr(cfg, "lock_line_cooldown", 3.0)
            )
            self._cooldown_until = now + cooldown
            self._pose_since = None
            log.info("Thumb + Index + Pinky (🤟) lock gesture recognized → locking workstation")

        return LockGestureResult(
            enabled=True,
            gesture_active=True,
            progress=progress,
            triggered=triggered,
            center=center,
        )

    def _is_lock_pose(self, hand: HandData) -> bool:
        """
        True when index, thumb, and pinky are UP (extended),
        and middle and ring are DOWN (curled/folded).
        """
        if not hand.detected or hand.landmarks is None:
            return False

        # Guard 1: Five-finger gather or pinch must never trigger lock
        is_gathered, _, _ = detect_five_finger_gather(hand)
        if is_gathered:
            return False

        # Guard 2: High-level finger states: thumb=True, index=True, pinky=True, middle=False, ring=False
        fs = detect_finger_states(hand)
        if fs is not None:
            if not (fs.thumb and fs.index and fs.pinky and not fs.middle and not fs.ring):
                return False

        lm = hand.landmarks
        wrist = lm[WRIST]

        def extended(tip_i: int, pip_i: int, margin: float = 1.05) -> bool:
            d_tip = np.linalg.norm(lm[tip_i] - wrist)
            d_pip = np.linalg.norm(lm[pip_i] - wrist)
            return d_tip > d_pip * margin

        # Index and Pinky MUST be extended
        if not extended(INDEX_TIP, INDEX_PIP):
            return False
        if not extended(PINKY_TIP, PINKY_PIP):
            return False

        # Middle and Ring MUST be folded (curled)
        if extended(MIDDLE_TIP, MIDDLE_PIP, 1.0):
            return False
        if extended(RING_TIP, RING_PIP, 1.0):
            return False

        # Thumb MUST be extended outward (not tucked/folded into palm)
        if len(lm) > THUMB_TIP:
            cmc = lm[THUMB_CMC]
            d_tip = float(np.linalg.norm(lm[THUMB_TIP] - cmc))
            d_ip = float(np.linalg.norm(lm[THUMB_IP] - cmc))
            if d_ip > 1e-4 and d_tip <= d_ip * 1.05:
                return False

        # Thumb and index must not be pinched together
        scale = hand.hand_scale if hand.hand_scale > 0.0 else 100.0
        gap = float(np.linalg.norm(lm[THUMB_TIP] - lm[INDEX_TIP]))
        if (gap / scale) < 0.35:
            return False

        return True


# Alias for backward compatibility
LockGestureDetector = LineLockDetector
