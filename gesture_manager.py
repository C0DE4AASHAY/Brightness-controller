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
from screenshot_gesture import ScreenshotDetector, ScreenshotResult
from window_mover import FistWindowController, WindowMoveResult
from window_switcher import WindowSwitchDetector, WindowSwitchResult

log = logging.getLogger(__name__)


@dataclass
class GestureManagerResult:
    """Combined result from all gesture detectors."""

    # Brightness (unchanged from original)
    brightness: GestureResult = field(default_factory=GestureResult)

    # Window switching
    window_switch: WindowSwitchResult = field(default_factory=WindowSwitchResult)

    # Windowed mode & fist tracking movement
    window_move: WindowMoveResult = field(default_factory=WindowMoveResult)

    # Double fist close/open -> screenshot
    screenshot: ScreenshotResult = field(default_factory=ScreenshotResult)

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
            or self.window_move.windowed_triggered
            or self.screenshot.triggered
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
        self.window_mover = FistWindowController(config)
        self.screenshot_detector = ScreenshotDetector(config)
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
        self.window_mover.reset()
        self.screenshot_detector.reset()
        self.app_launcher.reset()

    def update(
        self,
        hand: HandData,
        dt: float,
        now: float,
        frame_size: Optional[tuple[int, int]] = None,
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

        # 2. Brightness gesture
        brightness_result = self.brightness_controller.update(hand, dt, now)

        # 3. Closed Fist: Windowed mode + real-time window movement.
        #    Do not interrupt an active brightness drag unless fist already owns tracking.
        suppress_fist = (
            not self.window_mover.active
            and brightness_result.state in (
                GestureState.CONTROLLING,
                GestureState.NO_MOVEMENT,
            )
        )
        window_move_result = self.window_mover.update(
            hand,
            dt,
            now,
            suppressed=suppress_fist,
            frame_size=frame_size,
        )

        # Suppress brightness when closed fist is detected/active so closing the
        # hand cannot trigger an unwanted pinch or brightness snap.
        if window_move_result.active or window_move_result.fist_detected:
            brightness_result.brightness_delta = 0.0
            brightness_result.brightness_set = None
            self.brightness_controller.reset(hard=True)

        # 4. Window switching: runs on Index-Only horizontal swipe (or pinch swipe)
        suppress_switch = (
            window_move_result.active or window_move_result.fist_detected
        )
        window_result = self.window_switcher.update(
            hand,
            pinch_active=brightness_result.pinch_active,
            now=now,
            suppressed=suppress_switch,
        )

        # Suppress brightness modifications & spread-snap during index-only window switching.
        if window_result.index_only_active:
            brightness_result.brightness_delta = 0.0
            brightness_result.brightness_set = None
            self.brightness_controller.reset(hard=False)

        # 5. Lock gesture: Thumb + Index + Pinky extended, Middle + Ring folded (🤟)
        #    Suppressed during fist, window switch, or pinch.
        is_lock_pose = (
            finger_states is not None
            and finger_states.thumb
            and finger_states.index
            and finger_states.pinky
            and not finger_states.middle
            and not finger_states.ring
        )
        suppress_lock = (
            window_move_result.active
            or window_move_result.fist_detected
            or window_result.index_only_active
            or brightness_result.pinch_active
            or (hand.detected and not is_lock_pose)
        )
        lock_result = self.lock_detector.update(
            hand, now, suppressed=suppress_lock
        )
        if lock_result.gesture_active:
            brightness_result.brightness_set = None

        # 6. App launcher: runs when no other gesture is active
        #    (specifically when middle finger is extended and others folded)
        app_result = AppLaunchResult(enabled=False)
        if (
            not window_move_result.active
            and not window_move_result.fist_detected
            and not window_result.index_only_active
            and not lock_result.gesture_active
            and brightness_result.state in (
                GestureState.IDLE,
                GestureState.PINCH_RELEASED,
            )
            and not brightness_result.pinch_active
        ):
            app_result = self.app_launcher.update(hand, now)
        if app_result.gesture_active:
            brightness_result.brightness_set = None

        # 7. Double close/open fist -> Screenshot to Desktop.
        #    Suppress if actively dragging brightness, locking, launching, or switching.
        #    Also reset if the user actually dragged a window with the fist.
        suppress_screenshot = (
            brightness_result.state in (GestureState.CONTROLLING, GestureState.NO_MOVEMENT)
            or window_result.index_only_active
            or lock_result.gesture_active
            or app_result.gesture_active
        )
        moved_window = (
            abs(window_move_result.delta_px[0]) > 15
            or abs(window_move_result.delta_px[1]) > 15
        )
        screenshot_result = self.screenshot_detector.update(
            hand,
            now,
            suppressed=suppress_screenshot,
            window_moved=moved_window,
        )
        if screenshot_result.sequence_active or screenshot_result.triggered:
            # Protect spread-snap to 100% brightness while opening palm for screenshot.
            brightness_result.brightness_set = None

        # Determine active gesture name for UI
        active = self._classify_active_gesture(
            brightness_result, window_result, window_move_result,
            screenshot_result, app_result, lock_result, hand,
        )

        return GestureManagerResult(
            brightness=brightness_result,
            window_switch=window_result,
            window_move=window_move_result,
            screenshot=screenshot_result,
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
        window_move: WindowMoveResult,
        screenshot: ScreenshotResult,
        app: AppLaunchResult,
        lock: LockGestureResult,
        hand: HandData,
    ) -> str:
        if not hand.detected:
            return "No Hand"

        if screenshot.triggered:
            return "Screenshot Saved!"
        if window.triggered:
            return f"Window Switch ({window.trigger_type})"
        if window_move.windowed_triggered:
            return "Windowed Mode"
        if app.triggered:
            return "YouTube Launch"
        if lock.triggered:
            return "Screen Lock"

        if window_move.active:
            return "Move Window (Fist)"
        if screenshot.cycles_completed == 1:
            return "Screenshot (1/2)"
        if window_move.fist_detected:
            pct = int(window_move.confirm_progress * 100)
            return f"Fist ({pct}%)"

        if brightness.state is GestureState.CONTROLLING:
            return "Brightness Control"
        if brightness.state is GestureState.NO_MOVEMENT:
            return "Brightness Hold"
        if brightness.state is GestureState.PINCH_DETECTED:
            return "Pinch Detected"

        if window.index_only_active:
            if window.swiping:
                return f"Index Swipe ({int(window.progress * 100)}%)"
            return "Index Point"
        if window.swiping:
            return "Swiping..."
        if app.gesture_active:
            progress = int(app.confirmation_progress * 100)
            return f"YouTube ({progress}%)"
        if lock.gesture_active:
            pct = int(lock.progress * 100)
            return f"Lock 🤟 ({pct}%)"

        return "Idle"
