"""
Gesture recognition state machine.

This module decides *whether* brightness should change and *by how much*.
It never touches the display itself -- it emits requests, and
brightness_controller.py carries them out.

State machine
-------------
    IDLE ──pinch──▶ PINCH_DETECTED ──held long enough──▶ CONTROLLING
                          │                                │    ▲
                     released                       stopped│    │moved
                          │                                ▼    │
                          ▼                            NO_MOVEMENT
                        IDLE  ◀──brief flash── PINCH_RELEASED ◀──┘

Brightness only changes in CONTROLLING. Every other state, including
NO_MOVEMENT, emits a delta of exactly zero.

The four things that keep it stable
-----------------------------------
1. Hysteresis on the pinch:  starts below PINCH_START_THRESHOLD, ends only
   above the larger PINCH_RELEASE_THRESHOLD. Noise cannot flip it.
2. Hysteresis on movement:   must exceed MOVEMENT_DEADZONE to begin, and drop
   below deadzone * MOVEMENT_STOP_RATIO to stop.
3. A dwell time on the pinch (PINCH_HOLD_TIME) so a brushed fingertip does
   nothing, and the motion used to *form* the pinch is discarded.
4. Everything measured in hand-lengths, not pixels, so camera distance and
   hand size drop out of the maths.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from config import Config
from filters import ExponentialSmoother
from hand_tracker import HandData

log = logging.getLogger(__name__)

# How long the PINCH_RELEASED state stays visible before dropping to IDLE.
# Purely cosmetic feedback; no brightness changes happen in this state.
RELEASED_FLASH_TIME = 0.25

# Any apparent velocity above this (hand-lengths/sec) is a tracking glitch,
# not a human arm. Clamped rather than trusted.
MAX_TRACKED_VELOCITY = 20.0


class GestureState(Enum):
    IDLE = "IDLE"
    PINCH_DETECTED = "PINCH_DETECTED"
    CONTROLLING = "CONTROLLING"
    NO_MOVEMENT = "NO_MOVEMENT"
    PINCH_RELEASED = "PINCH_RELEASED"

    @property
    def label(self) -> str:
        """Short human-facing name for the UI."""
        return {
            GestureState.IDLE: "Idle",
            GestureState.PINCH_DETECTED: "Pinch",
            GestureState.CONTROLLING: "Controlling",
            GestureState.NO_MOVEMENT: "Holding",
            GestureState.PINCH_RELEASED: "Released",
        }[self]


@dataclass
class GestureResult:
    """Everything the UI, the logger and the brightness layer need."""

    state: GestureState = GestureState.IDLE
    hand_detected: bool = False

    normalized_distance: float = 0.0
    pinch_active: bool = False
    hold_progress: float = 0.0     # 0..1 progress through PINCH_HOLD_TIME
    spread_progress: float = 0.0   # 0..1 progress through SPREAD_HOLD_TIME

    velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64))
    signed_velocity: float = 0.0   # along the control axis, sign = brighter+
    speed: float = 0.0             # abs(signed_velocity)
    direction: int = 0             # -1 dimmer, 0 stable, +1 brighter
    moving: bool = False

    brightness_delta: float = 0.0            # percent to add this frame
    brightness_set: Optional[float] = None   # absolute request (spread gesture)

    depth_guard_active: bool = False
    scale_rate: float = 0.0        # relative hand-size change per second
    hand_scale: float = 0.0

    @property
    def direction_label(self) -> str:
        if self.direction > 0:
            return "UP"
        if self.direction < 0:
            return "DOWN"
        return "STABLE"


class GestureController:
    """Frame-by-frame gesture interpreter. One instance per session."""

    def __init__(self, config: Config):
        self.config = config

        self._state = GestureState.IDLE
        self._pinch_active = False
        self._pinch_since: Optional[float] = None
        self._released_at: Optional[float] = None

        self._spread_since: Optional[float] = None
        self._spread_latched = False

        self._prev_midpoint: Optional[np.ndarray] = None
        self._prev_scale: Optional[float] = None
        self._velocity_smoother = ExponentialSmoother(
            config.velocity_smoothing_tau)

        self._hand_last_seen: Optional[float] = None
        self._motion_reset_this_frame = False

    # -- public API ---------------------------------------------------------
    @property
    def state(self) -> GestureState:
        return self._state

    def reset(self, hard: bool = True) -> None:
        """
        Drop all motion history.

        `hard=True` also returns to IDLE and disarms the pinch, which is what
        happens when the hand is gone for good.
        """
        self._reset_motion()
        if hard:
            self._state = GestureState.IDLE
            self._pinch_active = False
            self._pinch_since = None
            self._released_at = None
            self._spread_since = None
            # NOTE: _spread_latched is deliberately preserved. Clearing it here
            # would let the spread gesture re-fire the moment the hand
            # reappears still spread, snapping brightness again unasked.

    def update(self, hand: HandData, dt: float, now: float) -> GestureResult:
        """
        Advance the state machine by one frame.

        `dt` must already be clamped to a sane range by the caller.
        """
        self._motion_reset_this_frame = False

        if not hand.detected:
            return self._handle_hand_lost(now)

        self._hand_last_seen = now

        velocity = self._measure_velocity(hand, dt)
        scale_rate = self._measure_scale_rate(hand, dt)
        depth_guard = (
            self.config.depth_guard_enabled
            and scale_rate > self.config.depth_guard_threshold
        )

        signed_velocity = self._project_velocity(velocity)
        speed = abs(signed_velocity)

        distance = hand.normalized_distance
        self._update_pinch_latch(distance)
        self._advance_state(now, speed)

        brightness_set = self._check_spread_gesture(distance, now)
        brightness_delta = self._compute_delta(
            signed_velocity, speed, dt, depth_guard)

        return GestureResult(
            state=self._state,
            hand_detected=True,
            normalized_distance=distance,
            pinch_active=self._pinch_active,
            hold_progress=self._hold_progress(now),
            spread_progress=self._spread_progress(now),
            velocity=velocity,
            signed_velocity=signed_velocity,
            speed=speed,
            direction=self._direction(brightness_delta),
            moving=self._state is GestureState.CONTROLLING and speed
            > self.config.movement_deadzone,
            brightness_delta=brightness_delta,
            brightness_set=brightness_set,
            depth_guard_active=depth_guard,
            scale_rate=scale_rate,
            hand_scale=hand.hand_scale,
        )
    # -- hand loss ----------------------------------------------------------
    def _handle_hand_lost(self, now: float) -> GestureResult:
        """
        No hand this frame.

        Brightness modification stops on this very frame -- the returned delta
        is zero and no velocity is carried over. If the hand stays missing for
        longer than HAND_LOST_GRACE we also wipe the gesture state back to
        IDLE. The grace window exists only so that a single dropped detection
        frame does not force you to re-form the pinch.
        """
        self._reset_motion()

        expired = (
            self._hand_last_seen is None
            or (now - self._hand_last_seen) > self.config.hand_lost_grace
        )
        if expired:
            if self._state is not GestureState.IDLE:
                log.debug("Hand lost past grace period; resetting to IDLE")
            self.reset(hard=True)

        return GestureResult(
            state=self._state,
            hand_detected=False,
            pinch_active=self._pinch_active and not expired,
        )

    # -- measurement --------------------------------------------------------
    def _measure_velocity(self, hand: HandData, dt: float) -> np.ndarray:
        """
        Velocity of the pinch midpoint in HAND-LENGTHS PER SECOND.

        Dividing the pixel displacement by the hand's own size is what makes
        the gesture behave identically at 30 cm and 80 cm from the camera, and
        for a child's hand or an adult's.
        """
        midpoint = hand.midpoint

        if self._prev_midpoint is None or dt <= 0.0 or hand.hand_scale <= 0.0:
            # First frame after a reset: no baseline, so no velocity. This is
            # what stops a phantom spike when tracking resumes.
            self._prev_midpoint = midpoint.copy()
            self._velocity_smoother.reset()
            return np.zeros(2, dtype=np.float64)

        raw = (midpoint - self._prev_midpoint) / hand.hand_scale / dt
        self._prev_midpoint = midpoint.copy()

        magnitude = float(np.linalg.norm(raw))
        if magnitude > MAX_TRACKED_VELOCITY:
            raw = raw * (MAX_TRACKED_VELOCITY / magnitude)

        smoothed = self._velocity_smoother.update(raw, dt)
        return np.asarray(smoothed, dtype=np.float64).copy()

    def _measure_scale_rate(self, hand: HandData, dt: float) -> float:
        """Relative rate of change of apparent hand size, per second."""
        scale = hand.hand_scale
        if self._prev_scale is None or dt <= 0.0 or self._prev_scale <= 0.0:
            self._prev_scale = scale
            return 0.0
        rate = abs(scale - self._prev_scale) / (self._prev_scale * dt)
        self._prev_scale = scale
        return float(rate)

    def _project_velocity(self, velocity: np.ndarray) -> float:
        """
        Collapse 2D velocity onto the control axis, signed so that positive
        always means "brighter".

        Image y grows downward, so moving the hand up is negative dy -- hence
        the sign flip on the y axis.
        """
        if self.config.control_axis == "y":
            signed = -float(velocity[1])
        else:
            signed = float(velocity[0])
        if self.config.invert_direction:
            signed = -signed
        return signed

    # -- pinch latch --------------------------------------------------------
    def _update_pinch_latch(self, distance: float) -> None:
        """Two-threshold latch. This is the fix for pinch flicker."""
        if self._pinch_active:
            if distance > self.config.pinch_release_threshold:
                self._pinch_active = False
        else:
            if distance < self.config.pinch_start_threshold:
                self._pinch_active = True

    # -- state machine ------------------------------------------------------
    def _advance_state(self, now: float, speed: float) -> None:
        cfg = self.config
        state = self._state

        if state is GestureState.IDLE:
            if self._pinch_active:
                self._state = GestureState.PINCH_DETECTED
                self._pinch_since = now
                # Discard whatever motion happened while reaching for the
                # pinch; only movement after arming should count.
                self._reset_motion()

        elif state is GestureState.PINCH_DETECTED:
            if not self._pinch_active:
                self._state = GestureState.IDLE
                self._pinch_since = None
            elif self._pinch_since is not None and (
                now - self._pinch_since >= cfg.pinch_hold_time
            ):
                self._state = GestureState.CONTROLLING
                # Second reset: the dwell period may have drifted. Start the
                # control gesture from a clean zero velocity.
                self._reset_motion()

        elif state is GestureState.CONTROLLING:
            if not self._pinch_active:
                self._enter_released(now)
            elif speed < cfg.movement_deadzone * cfg.movement_stop_ratio:
                self._state = GestureState.NO_MOVEMENT

        elif state is GestureState.NO_MOVEMENT:
            if not self._pinch_active:
                self._enter_released(now)
            elif speed > cfg.movement_deadzone:
                self._state = GestureState.CONTROLLING

        elif state is GestureState.PINCH_RELEASED:
            if self._pinch_active:
                self._state = GestureState.PINCH_DETECTED
                self._pinch_since = now
                self._reset_motion()
            elif self._released_at is None or (
                now - self._released_at >= RELEASED_FLASH_TIME
            ):
                self._state = GestureState.IDLE
                self._released_at = None

    def _enter_released(self, now: float) -> None:
        self._state = GestureState.PINCH_RELEASED
        self._released_at = now
        self._pinch_since = None
        self._reset_motion()

    # -- gestures -----------------------------------------------------------
    def _check_spread_gesture(
        self, distance: float, now: float
    ) -> Optional[float]:
        """
        Thumb and index at (near) maximum separation -> snap to a high level.

        Latched: fires exactly once per spread. The latch only re-arms after
        the fingers come back below SPREAD_RELEASE_THRESHOLD, so holding your
        hand open does not ratchet brightness upward frame after frame.
        """
        cfg = self.config
        if not cfg.enable_spread_gesture:
            return None

        if distance >= cfg.spread_start_threshold:
            if self._spread_since is None:
                self._spread_since = now
            if not self._spread_latched and (
                now - self._spread_since >= cfg.spread_hold_time
            ):
                self._spread_latched = True
                log.debug("Spread gesture fired -> %.0f%%", cfg.spread_brightness)
                return float(cfg.spread_brightness)
            return None

        self._spread_since = None
        if distance < cfg.spread_release_threshold:
            self._spread_latched = False
        return None

    def _compute_delta(
        self,
        signed_velocity: float,
        speed: float,
        dt: float,
        depth_guard: bool,
    ) -> float:
        """
        Brightness change for this frame, in percent.

        Returns exactly 0.0 unless we are in CONTROLLING *and* the hand is
        genuinely moving faster than the dead zone. There is no per-frame
        constant anywhere in here -- a stationary hand produces a zero-length
        displacement, which produces a zero delta.
        """
        cfg = self.config

        if self._state is not GestureState.CONTROLLING:
            return 0.0
        if self._motion_reset_this_frame:
            # Velocity baseline was just re-established; nothing trustworthy.
            return 0.0
        if depth_guard:
            return 0.0

        # Subtracting the dead zone (rather than just gating on it) keeps the
        # response continuous: there is no sudden step as you cross the
        # threshold, which is what causes hunting around a value.
        excess = speed - cfg.movement_deadzone
        if excess <= 0.0:
            return 0.0

        rate = min(excess * cfg.sensitivity, cfg.max_brightness_rate)
        return float(np.sign(signed_velocity) * rate * dt)

    # -- helpers ------------------------------------------------------------
    def _reset_motion(self) -> None:
        self._prev_midpoint = None
        self._prev_scale = None
        self._velocity_smoother.reset()
        self._motion_reset_this_frame = True

    def _hold_progress(self, now: float) -> float:
        if self._state is not GestureState.PINCH_DETECTED:
            return 0.0
        if self._pinch_since is None or self.config.pinch_hold_time <= 0:
            return 1.0
        return min(
            1.0, (now - self._pinch_since) / self.config.pinch_hold_time)

    def _spread_progress(self, now: float) -> float:
        if self._spread_since is None or self._spread_latched:
            return 0.0
        if self.config.spread_hold_time <= 0:
            return 1.0
        return min(
            1.0, (now - self._spread_since) / self.config.spread_hold_time)

    @staticmethod
    def _direction(delta: float) -> int:
        # Report the direction of the change actually applied, not merely the
        # direction of motion, so the UI never shows an arrow while the
        # brightness is standing still.
        if delta > 0:
            return 1
        if delta < 0:
            return -1
        return 0
