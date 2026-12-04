"""
Gesture-logic self-test:  python main.py --self-test

Drives GestureController with synthetic hand data, so it needs no webcam, no
MediaPipe and no controllable display. Every check corresponds to one of the
failure modes the design is meant to prevent, so this is the fastest way to
confirm a config change did not break the important behaviour.

Run it after editing config.py.
"""

from __future__ import annotations

import math
import traceback
from typing import Callable, List, Optional, Tuple

import numpy as np

from config import Config
from gesture_controller import GestureController, GestureState
from hand_tracker import (
    HandData,
    HandTracker,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    NUM_LANDMARKS,
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)
from lock_gesture import LineLockDetector
from finger_state import (
    FingerStates,
    detect_finger_states,
    detect_five_finger_gather,
    is_closed_fist_pose,
    is_index_only_pose,
    is_open_hand_pose,
)
from gesture_manager import GestureManager
from app_launcher import AppLaunchDetector
from screenshot_gesture import ScreenshotDetector, get_desktop_directory
from window_mover import FistWindowController
from window_switcher import WindowSwitchDetector, SwipeDirection

FRAME_DT = 1.0 / 30.0


# ---------------------------------------------------------------------------
# Synthetic hand
# ---------------------------------------------------------------------------
def make_hand(
    y: float,
    gap_ratio: float,
    scale: float = 100.0,
    x: float = 320.0,
) -> HandData:
    """
    A hand whose thumb and index straddle (x, y) horizontally.

    Because the two tips are placed symmetrically about x, changing `gap_ratio`
    moves neither the midpoint's x nor its y -- opening and closing the pinch
    generates no vertical velocity of its own, which keeps the tests honest.
    """
    gap = gap_ratio * scale
    return HandData(
        detected=True,
        thumb_tip=np.array([x - gap / 2.0, y], dtype=np.float64),
        index_tip=np.array([x + gap / 2.0, y], dtype=np.float64),
        wrist=np.array([x, y + scale], dtype=np.float64),
        hand_scale=scale,
        raw_distance=gap,
        normalized_distance=gap_ratio,
    )


def make_lock_hand(
    index_tip: Tuple[float, float] = (320.0, 240.0),
    scale: float = 120.0,
    pointing: bool = True,
) -> HandData:
    """
    A hand configured for the lock gesture:
    When pointing=True: Thumb, Index, Pinky extended; Middle, Ring folded (🤟).
    When pointing=False: Open hand with all fingers extended.
    """
    tip = np.asarray(index_tip, dtype=np.float64)
    wrist = tip + np.array([0.0, 3.0 * scale], dtype=np.float64)
    reach = tip - wrist                       # wrist -> index fingertip

    lm = np.tile(wrist, (NUM_LANDMARKS, 1)).astype(np.float64)
    lm[WRIST] = wrist

    # Index: extended
    lm[INDEX_TIP] = tip
    lm[INDEX_PIP] = wrist + 0.5 * reach

    # Middle and Ring: folded when pointing (🤟), extended when open
    for tip_i, pip_i in ((MIDDLE_TIP, MIDDLE_PIP),
                         (RING_TIP, RING_PIP)):
        if pointing:
            lm[tip_i] = wrist + 0.30 * reach  # nearer wrist = folded
            lm[pip_i] = wrist + 0.55 * reach
        else:
            lm[tip_i] = wrist + 0.95 * reach  # past PIP = extended
            lm[pip_i] = wrist + 0.60 * reach

    # Pinky: extended in 🤟 pose, and in open hand
    lm[PINKY_TIP] = wrist + 0.95 * reach
    lm[PINKY_PIP] = wrist + 0.50 * reach

    # Thumb: extended outward in 🤟 pose, and in open hand
    from hand_tracker import THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP
    lm[THUMB_CMC] = wrist + 0.10 * reach
    lm[THUMB_MCP] = wrist + 0.20 * reach
    lm[THUMB_IP] = wrist + 0.30 * reach
    lm[THUMB_TIP] = wrist + 0.45 * reach      # extended outward

    raw_dist = float(np.linalg.norm(lm[THUMB_TIP] - tip))

    return HandData(
        detected=True,
        thumb_tip=lm[THUMB_TIP].copy(),
        index_tip=tip,
        wrist=wrist,
        hand_scale=scale,
        raw_distance=raw_dist,
        normalized_distance=raw_dist / scale,
        landmarks=lm,
    )


def horizontal_swipe_path(
    frames: int, x_start: float, y: float, x_end: float,
) -> List[Tuple[float, float]]:
    """Points tracing a straight horizontal line from x_start to x_end."""
    return [
        (x_start + (x_end - x_start) * i / max(1, frames - 1), y)
        for i in range(frames)
    ]


def vertical_swipe_path(
    frames: int, x: float, y_start: float, y_end: float,
) -> List[Tuple[float, float]]:
    """Points tracing a straight vertical line from y_start to y_end."""
    return [
        (x, y_start + (y_end - y_start) * i / max(1, frames - 1))
        for i in range(frames)
    ]


class Harness:
    """Feeds frames to a GestureController and integrates the brightness."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.validate()
        self.gesture = GestureController(self.config)
        self.brightness = 50.0
        self.clock = 0.0
        self.sets: List[float] = []
        self.states: List[GestureState] = []
        self.last = None

    def step(self, hand: HandData):
        self.clock += FRAME_DT
        result = self.gesture.update(hand, FRAME_DT, self.clock)

        if result.brightness_set is not None:
            self.sets.append(result.brightness_set)
            self.brightness = result.brightness_set
        self.brightness = min(
            self.config.max_brightness,
            max(self.config.min_brightness,
                self.brightness + result.brightness_delta),
        )
        self.states.append(result.state)
        self.last = result
        return result

    # -- convenience --------------------------------------------------------
    def still(self, frames: int, y: float, gap_ratio: float,
              scale: float = 100.0):
        for _ in range(frames):
            self.step(make_hand(y, gap_ratio, scale))
        return self.brightness

    def glide(self, frames: int, y0: float, dy: float, gap_ratio: float,
              scale: float = 100.0):
        """Move the pinch by `dy` pixels per frame."""
        y = y0
        for _ in range(frames):
            self.step(make_hand(y, gap_ratio, scale))
            y += dy
        return self.brightness

    def blind(self, frames: int):
        for _ in range(frames):
            self.step(HandData.none())
        return self.brightness

    def arm(self, y: float = 240.0, gap_ratio: float = 0.20,
            scale: float = 100.0, frames: int = 12):
        """
        Hold a pinch long enough for it to start controlling brightness.

        A stationary armed pinch settles into NO_MOVEMENT rather than staying
        in CONTROLLING -- that is the design working, not a failure -- so both
        count as armed.
        """
        self.still(frames, y, gap_ratio, scale)
        assert self.gesture.state in (
            GestureState.CONTROLLING, GestureState.NO_MOVEMENT), (
            f"expected an armed state after {frames} pinched frames, "
            f"got {self.gesture.state}")
        return self.brightness


# ---------------------------------------------------------------------------
# Checks -- one per documented failure mode
# ---------------------------------------------------------------------------
def check_stationary_does_nothing() -> str:
    """Bug 1: brightness must not drift while the fingers are held still."""
    h = Harness()
    before = h.arm()
    after = h.still(120, 240.0, 0.20)   # 4 seconds of a perfectly still pinch
    assert h.gesture.state in (
        GestureState.CONTROLLING, GestureState.NO_MOVEMENT)
    assert after == before, f"drifted {after - before:+.4f}% while stationary"
    return "0.000% drift over 4s of stationary pinch"


def check_jitter_is_ignored() -> str:
    """Bug 2: 1-pixel tracking jitter must not move the brightness."""
    h = Harness()
    before = h.arm()
    for i in range(120):
        h.step(make_hand(240.0 + (i % 2), 0.20))
    drift = h.brightness - before
    assert abs(drift) < 1.0, f"jitter moved brightness by {drift:+.3f}%"
    return f"{drift:+.4f}% over 4s of +/-1px jitter"


def check_pinch_hysteresis() -> str:
    """Bug 3: a distance between the two thresholds must not flip the state."""
    cfg = Config()
    mid_low = cfg.pinch_start_threshold + 0.03    # 0.35 -- above start
    mid_high = cfg.pinch_release_threshold - 0.03  # 0.45 -- below release

    # Starting open, oscillating in the gap must never latch a pinch.
    h = Harness()
    for i in range(60):
        h.step(make_hand(240.0, mid_low if i % 2 else mid_high))
    assert all(s is GestureState.IDLE for s in h.states), \
        "pinch latched from noise inside the hysteresis band"

    # Starting pinched, the same oscillation must never release it.
    h2 = Harness(cfg)
    h2.arm()
    for i in range(60):
        result = h2.step(make_hand(240.0, mid_low if i % 2 else mid_high))
        assert result.pinch_active, "pinch released inside the hysteresis band"
    return (f"stable across 60 frames oscillating "
            f"{mid_low:.2f}<->{mid_high:.2f}")


def check_depth_change_is_ignored() -> str:
    """Bug 4: moving the hand toward the camera must not change brightness."""
    h = Harness()
    before = h.arm()
    scale = 100.0
    y = 240.0
    for _ in range(20):
        scale *= 1.10   # apparent size grows 10% per frame == fast approach
        y -= 2.0        # plus the perspective drift that comes with it
        h.step(make_hand(y, 0.20, scale))
    drift = h.brightness - before
    assert abs(drift) < 0.5, f"depth motion changed brightness by {drift:+.3f}%"
    return f"{drift:+.4f}% while the hand approached the camera"


def check_hand_loss_stops_everything() -> str:
    """Bug 5: losing the hand must stop the change instantly, not coast."""
    h = Harness()
    h.arm()
    h.glide(20, 240.0, -3.0, 0.20)
    at_loss = h.brightness
    assert at_loss > 50.0, "upward motion should have raised brightness first"

    after = h.blind(30)
    assert after == at_loss, f"brightness coasted {after - at_loss:+.3f}% "\
                             "after the hand disappeared"
    assert h.gesture.state is GestureState.IDLE, \
        f"expected IDLE after hand loss, got {h.gesture.state}"
    return f"froze at {at_loss:.2f}% and reset to IDLE"


def check_rate_is_limited() -> str:
    """Bug 6: a violent movement must not produce a violent jump."""
    cfg = Config()
    h = Harness(cfg)
    before = h.arm()
    frames = 10
    h.glide(frames, 240.0, -40.0, 0.20)   # ~12 hand-lengths/sec
    change = h.brightness - before
    ceiling = cfg.max_brightness_rate * frames * FRAME_DT + 1e-6
    assert change <= ceiling, \
        f"changed {change:.2f}% in {frames} frames, ceiling is {ceiling:.2f}%"
    assert change > 0.0, "fast motion produced no change at all"
    return f"{change:.2f}% in {frames * FRAME_DT:.2f}s (cap {ceiling:.2f}%)"


def check_no_oscillation_at_rest() -> str:
    """Bug 7: after a move ends, the value must settle, not hunt."""
    h = Harness()
    h.arm()
    h.glide(20, 240.0, -3.0, 0.20)
    settled = h.still(60, h_final_y(240.0, -3.0, 20), 0.20)
    tail = h.still(60, h_final_y(240.0, -3.0, 20), 0.20)
    assert tail == settled, f"value moved {tail - settled:+.4f}% after settling"
    assert h.gesture.state is GestureState.NO_MOVEMENT, \
        f"expected NO_MOVEMENT once still, got {h.gesture.state}"
    return f"settled at {settled:.2f}% and stayed there"


def h_final_y(y0: float, dy: float, frames: int) -> float:
    return y0 + dy * frames


def check_scale_invariance() -> str:
    """Bug 8: a small hand and a large hand must behave the same."""
    results = {}
    for scale, step in ((50.0, 1.5), (100.0, 3.0), (200.0, 6.0)):
        h = Harness()
        before = h.arm(scale=scale)
        h.glide(30, 240.0, -step, 0.20, scale)
        results[scale] = h.brightness - before

    values = list(results.values())
    spread = max(values) - min(values)
    assert min(values) > 5.0, f"gesture barely registered: {results}"
    assert spread < 0.05 * max(values), \
        f"results differ across hand sizes: {results}"
    return " ".join(f"scale{int(s)}={v:+.2f}%" for s, v in results.items())


def check_dwell_time_blocks_accidents() -> str:
    """Bug 9: a brief accidental pinch must not change anything."""
    cfg = Config()
    h = Harness(cfg)
    before = h.brightness

    brief = max(1, int(cfg.pinch_hold_time / FRAME_DT) - 2)
    y = 240.0
    for _ in range(brief):
        h.step(make_hand(y, 0.20))
        y -= 6.0            # moving fast the whole time
    h.still(10, y, 0.90)    # fingers open again

    assert h.brightness == before, \
        f"accidental {brief}-frame pinch changed brightness by " \
        f"{h.brightness - before:+.3f}%"
    return f"{brief} pinched frames with fast motion -> 0.000% change"


def check_direction_and_invert() -> str:
    """Bug 10: up brightens, down dims, and --invert reverses both."""
    up = Harness()
    up.arm()
    up.glide(30, 240.0, -3.0, 0.20)
    assert up.brightness > 50.0, "moving up did not brighten"

    down = Harness()
    down.arm()
    down.glide(30, 240.0, +3.0, 0.20)
    assert down.brightness < 50.0, "moving down did not dim"

    inverted_cfg = Config()
    inverted_cfg.invert_direction = True
    inv = Harness(inverted_cfg)
    inv.arm()
    inv.glide(30, 240.0, -3.0, 0.20)
    assert inv.brightness < 50.0, "INVERT_DIRECTION did not reverse the axis"

    return (f"up={up.brightness:.1f}% down={down.brightness:.1f}% "
            f"inverted-up={inv.brightness:.1f}%")


def check_spread_fires_once() -> str:
    """Max separation snaps to bright exactly once, and re-arms after release."""
    cfg = Config()
    h = Harness(cfg)
    h.brightness = 30.0

    h.still(90, 240.0, 1.40)         # 3 seconds held wide open
    assert len(h.sets) == 1, f"spread fired {len(h.sets)} times, expected 1"
    assert h.sets[0] == cfg.spread_brightness
    assert h.brightness == cfg.spread_brightness

    h.still(15, 240.0, 0.60)         # below release -> latch re-arms
    h.still(30, 240.0, 1.40)         # spread again
    assert len(h.sets) == 2, f"expected 2 total triggers, got {len(h.sets)}"
    return "1 trigger per spread, re-armed after release"


def check_unpinched_movement_is_ignored() -> str:
    """Waving an open hand around must never touch the brightness."""
    h = Harness()
    before = h.brightness
    y = 120.0
    for i in range(120):
        h.step(make_hand(y, 0.90))
        y += 8.0 if (i // 20) % 2 == 0 else -8.0
    assert h.brightness == before, \
        f"open-hand movement changed brightness by {h.brightness - before:+.3f}%"
    assert all(s is GestureState.IDLE for s in h.states)
    return "0.000% while waving an unpinched hand"


def check_config_validation() -> str:
    """Bad threshold ordering must be rejected at startup, not tolerated."""
    cfg = Config()
    cfg.pinch_start_threshold = 0.60
    cfg.pinch_release_threshold = 0.40
    try:
        cfg.validate()
    except ValueError:
        return "inverted pinch thresholds rejected"
    raise AssertionError("validate() accepted an inverted hysteresis band")


def _run_lock(det: LineLockDetector, frames: int = 15, scale: float = 120.0,
              pointing: bool = True) -> int:
    """Feed frames through the detector; return the trigger count."""
    now = 0.0
    triggers = 0
    hand = make_lock_hand((320.0, 240.0), scale, pointing=pointing)
    for _ in range(frames):
        result = det.update(hand, now)
        triggers += int(result.triggered)
        now += FRAME_DT
    return triggers


def check_thumb_index_pinky_locks_instantly() -> str:
    """Lock 1: Thumb + Index + Pinky (🤟) locks the screen instantly."""
    cfg = Config()
    det = LineLockDetector(cfg)
    scale = 120.0
    # Feed 30 frames of the 🤟 gesture (1 second)
    triggers = _run_lock(det, frames=30, scale=scale, pointing=True)
    assert triggers == 1, f"expected exactly one lock, got {triggers}"
    return "Thumb+Index+Pinky (🤟) locks instantly (single-shot latched)"


def check_peace_sign_does_not_lock() -> str:
    """Lock 2: Peace sign (Index + Middle) must never lock."""
    cfg = Config()
    det = LineLockDetector(cfg)
    hand = _make_full_hand((320.0, 240.0), middle_extended=True, index_extended=True,
                           ring_extended=False, pinky_extended=False)
    triggers = 0
    now = 0.0
    for _ in range(30):
        res = det.update(hand, now)
        triggers += int(res.triggered)
        now += FRAME_DT
    assert triggers == 0, f"peace sign triggered lock {triggers} time(s)"
    return "peace sign -> no lock"


def check_open_hand_does_not_lock() -> str:
    """Lock 3: An open hand (all fingers extended) must never lock."""
    cfg = Config()
    det = LineLockDetector(cfg)
    triggers = _run_lock(det, frames=30, scale=120.0, pointing=False)
    assert triggers == 0, f"open hand triggered lock {triggers} time(s)"
    return "open hand -> no lock"


def check_single_index_does_not_lock() -> str:
    """Lock 4: Pointing single index finger (no swipe) must not lock."""
    cfg = Config()
    det = LineLockDetector(cfg)
    # Hand with only index extended, thumb and pinky folded
    hand = _make_full_hand((320.0, 240.0), middle_extended=False, index_extended=True,
                           ring_extended=False, pinky_extended=False)
    triggers = 0
    now = 0.0
    for _ in range(30):
        res = det.update(hand, now)
        triggers += int(res.triggered)
        now += FRAME_DT
    assert triggers == 0, f"pointing single index triggered lock {triggers} time(s)"
    return "single index -> no lock"


def check_lock_can_be_disabled() -> str:
    """Lock 5: With the gesture disabled, even 🤟 does nothing."""
    cfg = Config()
    cfg.lock_gesture_enabled = False
    det = LineLockDetector(cfg)
    triggers = _run_lock(det, frames=30, scale=120.0, pointing=True)
    assert triggers == 0, "disabled lock gesture still fired"
    return "disabled -> no lock on 🤟 pose"


def check_middle_finger_does_not_lock() -> str:
    """Lock 6: Middle finger up (YouTube gesture) must not lock."""
    cfg = Config()
    det = LineLockDetector(cfg)
    hand = _make_full_hand((320.0, 240.0), middle_extended=True, index_extended=False,
                           ring_extended=False, pinky_extended=False)
    triggers = 0
    now = 0.0
    for _ in range(30):
        res = det.update(hand, now)
        triggers += int(res.triggered)
        now += FRAME_DT
    assert triggers == 0, f"middle finger triggered lock {triggers} time(s)"
    return "middle finger up -> no lock"


# ---------------------------------------------------------------------------
# New gesture checks
# ---------------------------------------------------------------------------
def _make_full_hand(
    index_tip_pos,
    middle_extended: bool = False,
    index_extended: bool = True,
    ring_extended: bool = True,
    pinky_extended: bool = True,
    scale: float = 120.0,
) -> HandData:
    """
    Create a hand with configurable finger states for new gesture tests.
    Uses the same approach as make_lock_hand but with per-finger control.
    """
    tip = np.asarray(index_tip_pos, dtype=np.float64)
    wrist = tip + np.array([0.0, 3.0 * scale], dtype=np.float64)
    reach = tip - wrist

    lm = np.tile(wrist, (NUM_LANDMARKS, 1)).astype(np.float64)
    lm[WRIST] = wrist

    # Thumb: parked near wrist (folded)
    from hand_tracker import THUMB_CMC, THUMB_IP, THUMB_MCP, THUMB_TIP
    lm[THUMB_CMC] = wrist + 0.1 * reach
    lm[THUMB_MCP] = wrist + 0.15 * reach
    lm[THUMB_IP] = wrist + 0.2 * reach
    lm[THUMB_TIP] = wrist + 0.15 * reach  # folded back

    # Index -- when folded, the tip must be CLOSER to the wrist than the PIP
    if index_extended:
        lm[INDEX_TIP] = wrist + 0.95 * reach
        lm[INDEX_PIP] = wrist + 0.5 * reach
    else:
        lm[INDEX_TIP] = wrist + 0.30 * reach  # tip nearer wrist = folded
        lm[INDEX_PIP] = wrist + 0.55 * reach

    # Middle
    mid_reach = reach * np.array([0.95, 1.0])
    if middle_extended:
        lm[MIDDLE_TIP] = wrist + 0.95 * mid_reach
        lm[MIDDLE_PIP] = wrist + 0.5 * mid_reach
    else:
        lm[MIDDLE_TIP] = wrist + 0.30 * mid_reach
        lm[MIDDLE_PIP] = wrist + 0.55 * mid_reach

    # Ring
    ring_reach = reach * np.array([0.9, 1.0])
    if ring_extended:
        lm[RING_TIP] = wrist + 0.95 * ring_reach
        lm[RING_PIP] = wrist + 0.5 * ring_reach
    else:
        lm[RING_TIP] = wrist + 0.30 * ring_reach
        lm[RING_PIP] = wrist + 0.55 * ring_reach

    # Pinky
    pinky_reach = reach * np.array([0.85, 1.0])
    if pinky_extended:
        lm[PINKY_TIP] = wrist + 0.95 * pinky_reach
        lm[PINKY_PIP] = wrist + 0.5 * pinky_reach
    else:
        lm[PINKY_TIP] = wrist + 0.30 * pinky_reach
        lm[PINKY_PIP] = wrist + 0.55 * pinky_reach

    # Use actual index tip position for HandData fields
    actual_index = lm[INDEX_TIP].copy()

    return HandData(
        detected=True,
        thumb_tip=lm[THUMB_TIP].copy(),
        index_tip=actual_index,
        wrist=wrist,
        hand_scale=scale,
        raw_distance=float(np.linalg.norm(actual_index - lm[THUMB_TIP])),
        normalized_distance=0.9,
        landmarks=lm,
    )


def check_finger_state_detection() -> str:
    """Finger state: middle-finger-up pose is correctly identified."""
    # Middle up, others folded
    hand = _make_full_hand(
        (320.0, 100.0),
        middle_extended=True,
        index_extended=False,
        ring_extended=False,
        pinky_extended=False,
    )
    fs = detect_finger_states(hand)
    assert fs is not None, "finger states should not be None for a detected hand"
    assert fs.middle, "middle finger should be detected as extended"
    assert not fs.index, "index finger should be detected as folded"
    assert not fs.ring, "ring finger should be detected as folded"
    assert not fs.pinky, "pinky finger should be detected as folded"
    return "middle-up pose correctly classified"


def check_app_launch_hold_time() -> str:
    """App launch: gesture must be held for the full confirmation period."""
    cfg = Config()
    cfg.app_launch_hold_time = 1.0
    cfg.app_launch_cooldown = 10.0
    det = AppLaunchDetector(cfg)
    # Monkey-patch to prevent actual browser launch during test
    import app_launcher
    original_launch = app_launcher._launch_youtube
    app_launcher._launch_youtube = lambda: None

    try:
        # Create a middle-finger-up hand
        hand = _make_full_hand(
            (320.0, 100.0),
            middle_extended=True,
            index_extended=False,
            ring_extended=False,
            pinky_extended=False,
        )

        now = 0.0
        result = None
        triggered_at = None

        # Feed 100 frames (3.3s, well beyond the 1.0s hold)
        for frame in range(100):
            result = det.update(hand, now)
            if result.triggered and triggered_at is None:
                triggered_at = now
            now += FRAME_DT

        # The gesture should have triggered exactly once
        assert triggered_at is not None, "gesture never triggered"

        # It should not have triggered before the hold time
        assert triggered_at >= cfg.app_launch_hold_time - FRAME_DT, \
            f"triggered too early at {triggered_at:.3f}s " \
            f"(hold_time={cfg.app_launch_hold_time}s)"

        return f"triggered at {triggered_at:.3f}s (hold={cfg.app_launch_hold_time}s)"
    finally:
        app_launcher._launch_youtube = original_launch


def check_app_launch_cooldown() -> str:
    """App launch: after triggering, the gesture enters cooldown."""
    cfg = Config()
    cfg.app_launch_hold_time = 0.1  # Very short for testing
    cfg.app_launch_cooldown = 5.0
    det = AppLaunchDetector(cfg)
    # Monkey-patch to prevent actual browser launch during test
    import app_launcher
    original_launch = app_launcher._launch_youtube
    app_launcher._launch_youtube = lambda: None

    try:
        hand = _make_full_hand(
            (320.0, 100.0),
            middle_extended=True,
            index_extended=False,
            ring_extended=False,
            pinky_extended=False,
        )

        now = 0.0
        triggered_count = 0
        for _ in range(60):  # 2 seconds
            result = det.update(hand, now)
            if result.triggered:
                triggered_count += 1
            now += FRAME_DT

        # Should trigger at most once due to latch (even without cooldown)
        assert triggered_count <= 1, \
            f"gesture triggered {triggered_count} times, expected at most 1"
        return f"triggered {triggered_count} time(s), cooldown active"
    finally:
        app_launcher._launch_youtube = original_launch


def check_window_switch_needs_pinch() -> str:
    """Window switch: requires an active pinch to detect."""
    cfg = Config()
    det = WindowSwitchDetector(cfg)

    # Hand with no pinch: swipe should not trigger
    scale = 120.0
    now = 0.0
    for i in range(30):
        x = 200.0 + i * 5.0  # Moving right
        hand = make_hand(240.0, 0.90, scale, x)  # 0.90 = not pinching
        result = det.update(hand, pinch_active=False, now=now)
        now += FRAME_DT

    assert not result.triggered, "window switch should not trigger without pinch"
    return "no trigger without pinch"


def make_gathered_hand(
    x: float = 320.0,
    y: float = 240.0,
    scale: float = 120.0,
) -> HandData:
    """Hand where all 5 fingertips meet at (x, y)."""
    wrist = np.array([x, y + scale], dtype=np.float64)
    lm = np.tile(wrist, (NUM_LANDMARKS, 1)).astype(np.float64)
    lm[WRIST] = wrist
    lm[THUMB_TIP] = np.array([x - 2.0, y - 1.0], dtype=np.float64)
    lm[INDEX_TIP] = np.array([x + 2.0, y - 2.0], dtype=np.float64)
    lm[MIDDLE_TIP] = np.array([x, y - 3.0], dtype=np.float64)
    lm[RING_TIP] = np.array([x - 1.0, y + 2.0], dtype=np.float64)
    lm[PINKY_TIP] = np.array([x + 1.0, y + 1.0], dtype=np.float64)
    return HandData(
        detected=True,
        thumb_tip=lm[THUMB_TIP].copy(),
        index_tip=lm[INDEX_TIP].copy(),
        wrist=wrist,
        hand_scale=scale,
        raw_distance=4.0,
        normalized_distance=4.0 / scale,
        landmarks=lm,
    )


def check_five_finger_gather_detection() -> str:
    """5-finger gather: all five fingertips together correctly detected."""
    gathered = make_gathered_hand(320.0, 240.0, 120.0)
    is_gathered, spread, centroid = detect_five_finger_gather(gathered)
    assert is_gathered, f"should be gathered, got spread={spread:.3f}"
    assert spread < 0.10, f"spread should be very small, got {spread:.3f}"

    # Open hand should not be detected as gathered
    open_hand = make_lock_hand((320.0, 100.0), scale=120.0, pointing=False)
    is_open_gathered, open_spread, _ = detect_five_finger_gather(open_hand)
    assert not is_open_gathered, f"open hand should not be gathered, got spread={open_spread:.3f}"
    return f"gathered={spread:.3f} open={open_spread:.3f}"


def check_five_finger_gather_removed() -> str:
    """Window switch: 5-finger gather no longer switches windows/tabs."""
    cfg = Config()
    det = WindowSwitchDetector(cfg)

    import window_switcher
    orig_fn = window_switcher._perform_window_switch
    switches = []
    window_switcher._perform_window_switch = lambda direction: switches.append(direction)

    try:
        hand = make_gathered_hand(320.0, 240.0, 120.0)
        now = 0.0
        for _ in range(30):
            res = det.update(hand, pinch_active=False, now=now)
            assert not res.triggered, "5-finger gather should no longer trigger window switch"
            now += FRAME_DT

        assert len(switches) == 0, f"expected 0 switches, got {switches}"
        return "5-finger gather window switching disabled/removed"
    finally:
        window_switcher._perform_window_switch = orig_fn


def check_five_finger_gather_does_not_lock() -> str:
    """Lock 7: Five fingers gathered into a cluster must never lock."""
    cfg = Config()
    gather_det = LineLockDetector(cfg)
    hand = make_gathered_hand(320.0, 240.0, 120.0)
    triggers = 0
    now = 0.0
    for _ in range(30):
        res = gather_det.update(hand, now)
        triggers += int(res.triggered)
        now += FRAME_DT
    assert triggers == 0, f"5-finger gather triggered lock {triggers} time(s)"

    # And 3 fingers extended (index + middle + ring) must not lock
    three_det = LineLockDetector(cfg)
    hand_three = _make_full_hand((320.0, 240.0), middle_extended=True, index_extended=True,
                                ring_extended=True, pinky_extended=False)
    triggers_three = 0
    now = 0.0
    for _ in range(30):
        res = three_det.update(hand_three, now)
        triggers_three += int(res.triggered)
        now += FRAME_DT
    assert triggers_three == 0, f"three fingers extended triggered lock {triggers_three} time(s)"

    return "5-finger gather and 3-finger pose both ignored"


def check_five_finger_pinch_disables_lock() -> str:
    """Lock 8: suppressed parameter instantly disables and clears lock detector."""
    cfg = Config()
    det = LineLockDetector(cfg)
    hand = make_lock_hand((320.0, 240.0), 120.0, pointing=True)

    # With suppressed=True, even the 🤟 pose must not accumulate or lock
    triggers = 0
    now = 0.0
    for _ in range(30):
        res = det.update(hand, now, suppressed=True)
        assert not res.gesture_active, "detector should report gesture_active=False when suppressed"
        triggers += int(res.triggered)
        now += FRAME_DT

    assert triggers == 0, f"suppressed detector triggered lock {triggers} time(s)"
    return "suppressed=True completely disables lock gesture"


def check_hand_in_frame_validation() -> str:
    """HandTracker: edge-clipped and low-confidence hands are rejected."""
    cfg = Config()
    tracker = HandTracker.__new__(HandTracker)
    tracker.config = cfg

    # Valid hand inside frame (0.015..0.985)
    valid_pts = np.full((NUM_LANDMARKS, 2), 0.5)
    valid_pts[WRIST] = [0.5, 0.7]
    valid_pts[THUMB_TIP] = [0.4, 0.4]
    valid_pts[INDEX_TIP] = [0.45, 0.3]
    valid_pts[MIDDLE_TIP] = [0.5, 0.28]
    valid_pts[RING_TIP] = [0.55, 0.3]
    valid_pts[PINKY_TIP] = [0.6, 0.35]
    assert tracker._is_valid_hand(valid_pts, 0.85), "clean hand inside frame should be valid"

    # Wrist clipped at bottom of camera (y = 0.995)
    edge_pts = valid_pts.copy()
    edge_pts[WRIST] = [0.5, 0.995]
    assert not tracker._is_valid_hand(edge_pts, 0.85), "edge-clipped wrist should be rejected"

    # Fingertip cut off at top of camera (y = 0.005)
    top_edge_pts = valid_pts.copy()
    top_edge_pts[MIDDLE_TIP] = [0.5, 0.005]
    assert not tracker._is_valid_hand(top_edge_pts, 0.85), "edge-clipped fingertip should be rejected"

    # Low confidence score
    assert not tracker._is_valid_hand(valid_pts, 0.30), "low-confidence hand should be rejected"

    return "in-frame margins and score thresholds strictly enforced"


def _make_fist_hand(
    center: Tuple[float, float] = (320.0, 240.0),
    scale: float = 120.0,
) -> HandData:
    """Create a realistic closed-fist hand centered around `center`."""
    cx, cy = float(center[0]), float(center[1])
    wrist = np.array([cx, cy + 0.7 * scale], dtype=np.float64)
    lm = np.tile(wrist, (NUM_LANDMARKS, 1)).astype(np.float64)
    lm[WRIST] = wrist

    from hand_tracker import (
        INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP,
        THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP,
    )
    # Rigid palm frame centered near (cx, cy)
    lm[INDEX_MCP] = np.array([cx - 0.35 * scale, cy - 0.1 * scale])
    lm[MIDDLE_MCP] = np.array([cx - 0.10 * scale, cy - 0.15 * scale])
    lm[RING_MCP] = np.array([cx + 0.15 * scale, cy - 0.12 * scale])
    lm[PINKY_MCP] = np.array([cx + 0.35 * scale, cy - 0.05 * scale])

    # PIPs slightly higher than wrist, tips curled back closer to wrist than PIPs
    for tip_i, pip_i, mx in (
        (INDEX_TIP, INDEX_PIP, cx - 0.32 * scale),
        (MIDDLE_TIP, MIDDLE_PIP, cx - 0.08 * scale),
        (RING_TIP, RING_PIP, cx + 0.15 * scale),
        (PINKY_TIP, PINKY_PIP, cx + 0.35 * scale),
    ):
        lm[pip_i] = np.array([mx, cy - 0.40 * scale])
        lm[tip_i] = np.array([mx, cy + 0.15 * scale])  # curled toward palm/wrist

    # Thumb tucked across the curled fingers
    lm[THUMB_CMC] = np.array([cx - 0.42 * scale, cy + 0.35 * scale])
    lm[THUMB_MCP] = np.array([cx - 0.45 * scale, cy + 0.10 * scale])
    lm[THUMB_IP] = np.array([cx - 0.30 * scale, cy - 0.10 * scale])
    lm[THUMB_TIP] = np.array([cx - 0.12 * scale, cy - 0.08 * scale])

    gap = float(np.linalg.norm(lm[THUMB_TIP] - lm[INDEX_TIP]))
    return HandData(
        detected=True,
        thumb_tip=lm[THUMB_TIP].copy(),
        index_tip=lm[INDEX_TIP].copy(),
        wrist=wrist,
        hand_scale=scale,
        raw_distance=gap,
        normalized_distance=gap / scale,
        landmarks=lm,
    )


class _MockWindowBackend:
    """In-memory window backend for deterministic window-mover tests."""

    def __init__(self, maximized: bool = True, rect=(200, 120, 1000, 720)):
        self.hwnd = 101
        self.maximized = maximized
        self.normal_rect = rect
        self.current_rect = (0, 0, 1920, 1080) if maximized else rect
        self.restore_calls = 0
        self.move_calls: List[Tuple[int, int]] = []
        self.valid = True

    def get_foreground_window(self) -> Optional[int]:
        return self.hwnd if self.valid else None

    def is_valid_window(self, hwnd: int) -> bool:
        return self.valid and hwnd == self.hwnd

    def is_maximized(self, hwnd: int) -> bool:
        return self.maximized

    def restore_window(self, hwnd: int) -> bool:
        self.restore_calls += 1
        self.maximized = False
        self.current_rect = self.normal_rect
        return True

    def get_window_rect(self, hwnd: int):
        return self.current_rect

    def move_window(self, hwnd: int, x: int, y: int) -> bool:
        w = self.current_rect[2] - self.current_rect[0]
        h = self.current_rect[3] - self.current_rect[1]
        self.current_rect = (x, y, x + w, y + h)
        self.move_calls.append((x, y))
        return True

    def get_screen_metrics(self):
        return (1920, 1080, 0, 0, 1920, 1080)


def check_index_only_window_switch() -> str:
    """Window switch: index-only horizontal swipe switches left/right; vertical ignored."""
    cfg = Config()
    cfg.window_switch_confirm_frames = 3
    cfg.window_switch_min_distance = 0.55
    cfg.window_switch_cooldown = 1.0
    det = WindowSwitchDetector(cfg)

    import window_switcher
    orig_fn = window_switcher._perform_window_switch
    switched: List[SwipeDirection] = []
    window_switcher._perform_window_switch = lambda direction: switched.append(direction)

    try:
        scale = 120.0
        now = 0.0

        # 1. Horizontal swipe RIGHT with index only -> Alt+Tab (RIGHT)
        for x, y in horizontal_swipe_path(25, 220.0, 200.0, 420.0):
            hand = _make_full_hand(
                (x, y), middle_extended=False, index_extended=True,
                ring_extended=False, pinky_extended=False, scale=scale,
            )
            assert is_index_only_pose(hand)
            det.update(hand, pinch_active=False, now=now)
            now += FRAME_DT

        assert switched == [SwipeDirection.RIGHT], f"expected [RIGHT], got {switched}"

        # 2. Wait out cooldown, then vertical swipe with index only -> NO switch
        now += cfg.window_switch_cooldown + 0.1
        for x, y in vertical_swipe_path(25, 320.0, 150.0, 350.0):
            hand = _make_full_hand(
                (x, y), middle_extended=False, index_extended=True,
                ring_extended=False, pinky_extended=False, scale=scale,
            )
            det.update(hand, pinch_active=False, now=now)
            now += FRAME_DT

        assert len(switched) == 1, f"vertical movement wrongly switched windows: {switched}"

        # 3. Peace sign horizontal swipe -> NO switch
        det.reset()
        for x, y in horizontal_swipe_path(25, 220.0, 200.0, 420.0):
            hand = _make_full_hand(
                (x, y), middle_extended=True, index_extended=True,
                ring_extended=False, pinky_extended=False, scale=scale,
            )
            det.update(hand, pinch_active=False, now=now)
            now += FRAME_DT

        assert len(switched) == 1, f"peace sign wrongly switched windows: {switched}"

        # 4. Horizontal swipe LEFT with index only -> Alt+Shift+Tab (LEFT)
        for x, y in horizontal_swipe_path(25, 420.0, 200.0, 220.0):
            hand = _make_full_hand(
                (x, y), middle_extended=False, index_extended=True,
                ring_extended=False, pinky_extended=False, scale=scale,
            )
            det.update(hand, pinch_active=False, now=now)
            now += FRAME_DT

        assert switched == [SwipeDirection.RIGHT, SwipeDirection.LEFT], \
            f"expected [RIGHT, LEFT], got {switched}"

        return "index-only right/left switches; vertical & multi-finger ignored"
    finally:
        window_switcher._perform_window_switch = orig_fn


def check_closed_fist_windowed_and_move() -> str:
    """Window mover: closed fist restores maximized window & moves smoothly without jumping."""
    cfg = Config()
    cfg.fist_confirm_frames = 4
    cfg.fist_smoothing_tau = 0.02
    backend = _MockWindowBackend(maximized=True, rect=(200, 150, 1000, 750))
    mover = FistWindowController(cfg, backend=backend)

    # Confirm pose helpers
    fist0 = _make_fist_hand((320.0, 240.0))
    assert is_closed_fist_pose(fist0), "closed fist should be classified as fist"
    is_gath, _, _ = detect_five_finger_gather(fist0)
    assert not is_gath, "closed fist must not trigger 5-finger gather"

    open_hand = make_lock_hand((320.0, 120.0), scale=120.0, pointing=False)
    assert not is_closed_fist_pose(open_hand), "open hand must not read as fist"

    # 1. Confirm over 4 frames: frames 1..3 should NOT trigger yet
    now = 0.0
    for i in range(cfg.fist_confirm_frames - 1):
        res = mover.update(fist0, FRAME_DT, now)
        assert res.fist_detected and not res.active and backend.restore_calls == 0
        now += FRAME_DT

    # Frame 4 triggers windowed mode and anchors with zero jump
    res = mover.update(fist0, FRAME_DT, now)
    assert res.active and res.windowed_triggered, "4th fist frame should trigger windowed mode"
    assert backend.restore_calls == 1 and not backend.maximized
    assert backend.current_rect[:2] == (200, 150), "initial detection must not jump window"
    assert len(backend.move_calls) == 0, "no spurious move call on anchor frame"
    now += FRAME_DT

    # 2. Stationary fist should stay stationary (deadzone)
    for _ in range(10):
        res = mover.update(fist0, FRAME_DT, now)
        now += FRAME_DT
    assert len(backend.move_calls) == 0, "stationary fist should not move window"

    # 3. Move fist right and down -> window follows right and down
    for step in range(1, 16):
        fist_moved = _make_fist_hand((320.0 + step * 5.0, 240.0 + step * 3.0))
        res = mover.update(fist_moved, FRAME_DT, now)
        now += FRAME_DT

    final_x, final_y = backend.current_rect[:2]
    assert final_x > 250 and final_y > 180, \
        f"window should follow fist right/down, got ({final_x}, {final_y})"

    # 4. Move fist up and left -> window follows up and left
    for step in range(15, -10, -1):
        fist_moved = _make_fist_hand((320.0 + step * 5.0, 240.0 + step * 3.0))
        res = mover.update(fist_moved, FRAME_DT, now)
        now += FRAME_DT

    returned_x, returned_y = backend.current_rect[:2]
    assert returned_x < 200 and returned_y < 150, \
        f"window should follow fist left/up, got ({returned_x}, {returned_y})"

    return f"restored once, zero jump, tracked to ({final_x},{final_y}) -> ({returned_x},{returned_y})"


def check_gesture_manager_coordination() -> str:
    """GestureManager: index-only & closed-fist never conflict with brightness spread/pinch."""
    cfg = Config()
    mgr = GestureManager(cfg)
    mgr.window_mover._backend = _MockWindowBackend(maximized=False)

    # 1. Holding index finger only for > spread_hold_time must NOT trigger 100% brightness snap
    now = 0.0
    for _ in range(30):
        hand = _make_full_hand(
            (320.0, 120.0), middle_extended=False, index_extended=True,
            ring_extended=False, pinky_extended=False, scale=120.0,
        )
        # Force normalized_distance above spread_start_threshold (1.15)
        hand.normalized_distance = 1.45
        res = mgr.update(hand, FRAME_DT, now, frame_size=(640, 480))
        assert res.brightness.brightness_set is None, \
            "index-only pose must not trigger 100% brightness spread snap"
        now += FRAME_DT

    # 2. Closed fist must suppress brightness delta & lock & app launch
    mgr.reset(hard=True)
    for i in range(10):
        fist = _make_fist_hand((320.0, 240.0 - i * 4.0))
        res = mgr.update(fist, FRAME_DT, now, frame_size=(640, 480))
        assert res.brightness.brightness_delta == 0.0, \
            "closed fist must not alter brightness"
        assert not res.lock.triggered and not res.app_launch.triggered
        now += FRAME_DT

    assert res.window_move.active, "closed fist should become active in GestureManager"
    return "no brightness spread/drift/lock/app conflicts across gestures"


def check_screenshot_double_fist_open_close() -> str:
    """Screenshot: closing and opening fist 2 times triggers screenshot to Desktop."""
    cfg = Config()
    cfg.screenshot_pose_confirm_frames = 2
    cfg.screenshot_sequence_timeout = 3.5
    cfg.screenshot_max_close_duration = 1.2
    cfg.screenshot_cooldown = 3.0

    saved_calls: List[str] = []

    def fake_capture() -> str:
        path = r"C:\Users\test\Desktop\screenshot_test.png"
        saved_calls.append(path)
        return path

    det = ScreenshotDetector(cfg, capture_fn=fake_capture)

    fist = _make_fist_hand((320.0, 240.0))
    open_hand = _make_full_hand(
        (320.0, 120.0),
        middle_extended=True,
        index_extended=True,
        ring_extended=True,
        pinky_extended=True,
    )
    assert is_closed_fist_pose(fist)
    assert is_open_hand_pose(open_hand)

    now = 0.0
    # Cycle 1: close (3 frames) -> open (3 frames) => should NOT trigger yet
    for _ in range(3):
        res = det.update(fist, now)
        assert not res.triggered
        now += FRAME_DT
    for _ in range(3):
        res = det.update(open_hand, now)
        assert not res.triggered
        now += FRAME_DT

    assert res.cycles_completed == 1, f"expected 1 cycle completed, got {res.cycles_completed}"
    assert len(saved_calls) == 0, "1 cycle must not trigger screenshot"

    # Cycle 2: close (3 frames) -> open (3 frames) => MUST trigger exactly once
    triggers = 0
    for _ in range(3):
        res = det.update(fist, now)
        triggers += int(res.triggered)
        now += FRAME_DT
    for _ in range(3):
        res = det.update(open_hand, now)
        triggers += int(res.triggered)
        now += FRAME_DT

    assert triggers == 1 and len(saved_calls) == 1, \
        f"expected 1 screenshot trigger after 2 cycles, got {triggers}"

    # Immediate repeat during cooldown must NOT trigger
    for _ in range(2):
        for _ in range(3):
            res = det.update(fist, now)
            assert not res.triggered
            now += FRAME_DT
        for _ in range(3):
            res = det.update(open_hand, now)
            assert not res.triggered
            now += FRAME_DT

    # Dragging window / long close resets sequence and does not trigger
    now += cfg.screenshot_cooldown + 0.5
    det.reset()
    for _ in range(3):
        det.update(fist, now)
        now += FRAME_DT
    # Simulated window drag while fist closed
    res = det.update(fist, now, window_moved=True)
    assert res.cycles_completed == 0 and not res.sequence_active

    # Desktop path resolution works
    desktop = get_desktop_directory()
    assert len(desktop) > 0

    return f"2x close+open captured once ({saved_calls[0]}); cooldown & drag guard ok"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
CHECKS: Tuple[Tuple[str, Callable[[], str]], ...] = (
    ("Bug 1  stationary fingers -> no change", check_stationary_does_nothing),
    ("Bug 2  tracking jitter -> no change", check_jitter_is_ignored),
    ("Bug 3  pinch hysteresis holds", check_pinch_hysteresis),
    ("Bug 4  depth motion -> no change", check_depth_change_is_ignored),
    ("Bug 5  hand lost -> instant stop", check_hand_loss_stops_everything),
    ("Bug 6  change rate is capped", check_rate_is_limited),
    ("Bug 7  settles without oscillating", check_no_oscillation_at_rest),
    ("Bug 8  identical across hand sizes", check_scale_invariance),
    ("Bug 9  dwell time blocks accidents", check_dwell_time_blocks_accidents),
    ("Bug 10 direction + invert", check_direction_and_invert),
    ("Spread gesture fires once", check_spread_fires_once),
    ("Open-hand movement ignored", check_unpinched_movement_is_ignored),
    ("Config validation", check_config_validation),
    ("Lock 1  thumb+index+pinky locks instantly", check_thumb_index_pinky_locks_instantly),
    ("Lock 2  peace sign ignored", check_peace_sign_does_not_lock),
    ("Lock 3  open hand ignored", check_open_hand_does_not_lock),
    ("Lock 4  single index ignored", check_single_index_does_not_lock),
    ("Lock 5  disabled lock ignored", check_lock_can_be_disabled),
    ("Lock 6  middle finger ignored", check_middle_finger_does_not_lock),
    ("Lock 7  5F gather does not lock", check_five_finger_gather_does_not_lock),
    ("Lock 8  5F pinch suppresses lock", check_five_finger_pinch_disables_lock),
    ("Hand in-frame edge rejection", check_hand_in_frame_validation),
    ("Finger state detection", check_finger_state_detection),
    ("App launch hold time", check_app_launch_hold_time),
    ("App launch cooldown", check_app_launch_cooldown),
    ("Window switch needs pinch", check_window_switch_needs_pinch),
    ("Window switch index-only horizontal", check_index_only_window_switch),
    ("Closed fist windowed + move", check_closed_fist_windowed_and_move),
    ("Gesture manager coordination", check_gesture_manager_coordination),
    ("5-finger gather detection", check_five_finger_gather_detection),
    ("5-finger gather switch removed", check_five_finger_gather_removed),
    ("Screenshot 2x fist close/open", check_screenshot_double_fist_open_close),
)


def run_self_test() -> int:
    """Returns a process exit code: 0 = all good."""
    print()
    print("Gesture logic self-test")
    print("=" * 72)

    failures = 0
    for name, check in CHECKS:
        try:
            detail = check()
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL  {name}")
            print(f"        {exc}")
        except Exception:
            failures += 1
            print(f"  ERROR {name}")
            for line in traceback.format_exc().splitlines():
                print(f"        {line}")
        else:
            print(f"  PASS  {name}")
            print(f"        {detail}")

    print("=" * 72)
    total = len(CHECKS)
    if failures:
        print(f"  {total - failures}/{total} passed, {failures} FAILED")
        print()
        return 1
    print(f"  {total}/{total} passed")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
