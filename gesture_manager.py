"""
Central gesture coordinator.

Owns all gesture detectors and dispatches hand data to them each frame.
Provides a single update() call that the main loop uses, returning a
unified result that covers every gesture.

Design:
  * Brightness control (GestureController) has highest priority and runs
    every frame, unchanged from the original project.
  * Window switching (WindowSwitchDetector) runs in parallel but only
    triggers when horizontal swipe is detected during a pinch.
  * App launcher (AppLaunchDetector) runs when no other gesture is active.
  * Lock gesture (LineLockDetector) runs independently as before.
  * Emergency stop pauses all gesture recognition.

The GestureManager is the ONLY new integration point in main.py -- the
existing brightness pipeline is preserved exactly.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app_launcher import AppLaunchDetector, AppLaunchResult
from config import Config
from finger_state import FingerStates, detect_finger_states
from gesture_controller import GestureController, GestureResult, GestureState
from hand_tracker import HandData
from lock_gesture import LineLockDetector, LockGestureResult
from window_switcher import WindowSwitchDetector, WindowSwitchResult

log = logging.getLogger(__name__)


@dataclass
class GestureManagerResult:
    """Combined result from all gesture detectors."""

    # Brightness (unchanged from original)
    brightness: GestureResult = field(default_factory=GestureResult)

    # Window switching
    window_switch: WindowSwitchResult = field(default_factory=WindowSwitchResult)

    # App launcher
    app_launch: AppLaunchResult = field(default_factory=AppLaunchResult)

    # Lock gesture
    lock: LockGestureResult = field(default_factory=LockGestureResult)

    # Finger states for display
    finger_states: Optional[FingerStates] = None

    # Overall status
    paused: bool = False
    active_gesture: str = "None"

    @property
    def any_triggered(self) -> bool:
        return (
            self.window_switch.triggered
            or self.app_launch.triggered
            or self.lock.triggered
        )


class GestureManager:
    """
    Coordinates all gesture detectors.

    The main loop calls update() once per frame and gets back everything
    it needs: brightness deltas, window switch triggers, app launch triggers,
    lock triggers, and display metadata.
    """

    def __init__(self, config: Config):
        self.config = config

        # Original gesture controllers (untouched)
        self.brightness_controller = GestureController(config)
        self.lock_detector = LineLockDetector(config)

        # New gesture detectors
        self.window_switcher = WindowSwitchDetector(config)
        self.app_launcher = AppLaunchDetector(config)

        # State
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

    def toggle_pause(self) -> bool:
        """Toggle pause state.  Returns the new state."""
        self._paused = not self._paused
        if self._paused:
            self.reset(hard=True)
            log.info("Gesture recognition PAUSED")
        else:
            log.info("Gesture recognition RESUMED")
        return self._paused

    def reset(self, hard: bool = True) -> None:
        """Reset all gesture detectors."""
        self.brightness_controller.reset(hard=hard)
        self.lock_detector.reset()
        self.window_switcher.reset()
        self.app_launcher.reset()

    def update(
        self,
        hand: HandData,
        dt: float,
        now: float,
    ) -> GestureManagerResult:
        """
        Process one frame through all gesture detectors.

        When paused, all detectors are skipped and a neutral result is returned.
        """
        if self._paused:
            return GestureManagerResult(
                brightness=GestureResult(),
                paused=True,
                active_gesture="PAUSED",
            )

        # 1. Finger state detection (needed by downstream detectors)
        finger_states = detect_finger_states(hand) if hand.detected else None

        # 2. Brightness gesture (highest priority)
        brightness_result = self.brightness_controller.update(hand, dt, now)

        # 3. Window switching: runs on 5-finger gather or horizontal swipe
        window_result = self.window_switcher.update(
            hand,
            pinch_active=brightness_result.pinch_active,
            now=now,
        )

        # If five fingers are gathered together, suppress brightness modification!
        # This prevents accidental brightness drift when using the 5-finger gesture.
        if window_result.five_finger_active:
            brightness_result.brightness_delta = 0.0
            brightness_result.brightness_set = None
            self.brightness_controller.reset(hard=False)

        # 4. Lock gesture: Thumb + Index + Pinky extended, Middle + Ring folded (🤟)
        # Suppressed if five-finger gather or brightness pinch is active.
        is_lock_pose = (
            finger_states is not None
            and finger_states.thumb
            and finger_states.index
            and finger_states.pinky
            and not finger_states.middle
            and not finger_states.ring
        )
        suppress_lock = (
            window_result.five_finger_active
            or brightness_result.pinch_active
            or (hand.detected and not is_lock_pose)
        )
        lock_result = self.lock_detector.update(
            hand, now, suppressed=suppress_lock
        )

        # 5. App launcher: runs when no other gesture is active
        #    (specifically when middle finger is extended and others folded)
        app_result = AppLaunchResult(enabled=False)
        if (
            not window_result.five_finger_active
            and not lock_result.pointing
            and brightness_result.state in (
                GestureState.IDLE,
                GestureState.PINCH_RELEASED,
            )
            and not brightness_result.pinch_active
        ):
            app_result = self.app_launcher.update(hand, now)

        # Determine active gesture name for UI
        active = self._classify_active_gesture(
            brightness_result, window_result, app_result, lock_result, hand,
        )

        return GestureManagerResult(
            brightness=brightness_result,
            window_switch=window_result,
            app_launch=app_result,
            lock=lock_result,
            finger_states=finger_states,
            paused=False,
            active_gesture=active,
        )

    @staticmethod
    def _classify_active_gesture(
        brightness: GestureResult,
        window: WindowSwitchResult,
        app: AppLaunchResult,
        lock: LockGestureResult,
        hand: HandData,
    ) -> str:
        if not hand.detected:
            return "No Hand"

        if window.triggered:
            return f"Window Switch ({window.trigger_type})"
        if app.triggered:
            return "YouTube Launch"
        if lock.triggered:
            return "Screen Lock"

        if window.five_finger_active:
            pct = int(window.gather_progress * 100)
            return f"5 Fingers ({pct}%)"

        if brightness.state is GestureState.CONTROLLING:
            return "Brightness Control"
        if brightness.state is GestureState.NO_MOVEMENT:
            return "Brightness Hold"
        if brightness.state is GestureState.PINCH_DETECTED:
            return "Pinch Detected"

        if window.swiping:
            return "Swiping..."
        if app.gesture_active:
            progress = int(app.confirmation_progress * 100)
            return f"YouTube ({progress}%)"
        if lock.gesture_active:
            pct = int(lock.progress * 100)
            return f"Lock 🤟 ({pct}%)"

        return "Idle"
