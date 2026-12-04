"""
Central configuration for the Finger-Gesture Brightness Controller.

============================================================================
                        >>> TUNE THESE VALUES <<<
Everything you are likely to want to change lives in this top block.
Run the app with --debug to see live values for the quantities below, then
adjust these constants until the gesture feels right for your hand/camera.
============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, fields

# ---------------------------------------------------------------------------
# CAMERA
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = default webcam. Try 1, 2, ... for others.
CAMERA_WIDTH = 640          # Capture width.  640x480 is the sweet spot.
CAMERA_HEIGHT = 480         # Capture height.
CAMERA_FPS = 30             # Requested capture FPS (driver may ignore it).
MIRROR_VIEW = True          # Flip horizontally so the preview acts like a mirror.

# Frames are downscaled to this width *only* for the neural network.
# The preview still uses the full capture resolution. Lower = faster.
PROCESS_WIDTH = 480

# ---------------------------------------------------------------------------
# HAND TRACKING (MediaPipe)
# ---------------------------------------------------------------------------
DETECTION_CONFIDENCE = 0.6  # Confidence needed to first find a hand.
TRACKING_CONFIDENCE = 0.5   # Confidence needed to keep tracking it.
MODEL_COMPLEXITY = 0        # 0 = fast (recommended), 1 = more accurate/slower.
                            # Legacy MediaPipe (0.10.x) only -- the Tasks API
                            # has no equivalent knob.
MAX_NUM_HANDS = 1           # Tracking one hand is faster and avoids ambiguity.

# Which MediaPipe API to use:
#   "auto"   -- legacy if this MediaPipe has it, else tasks. Recommended.
#   "tasks"  -- mp.tasks.vision.HandLandmarker. The only option on MediaPipe
#               1.0+, and needs a ~7.5 MB model file (downloaded once).
#   "legacy" -- mp.solutions.hands. MediaPipe 0.10.x only; model is bundled in
#               the wheel, so it needs no download and works offline.
TRACKER_API = "auto"

# Path to the .task model for the Tasks API. None = use (and if necessary
# download to) models/hand_landmarker.task next to this file.
MODEL_PATH = None
AUTO_DOWNLOAD_MODEL = True  # Fetch the model on first run if it is missing.

# ---------------------------------------------------------------------------
# NOISE FILTERING  (One Euro Filter -- see filters.py)
# ---------------------------------------------------------------------------
FILTER_TYPE = "oneeuro"     # "oneeuro" | "ema" | "none"

# One Euro: lower min-cutoff = smoother but laggier when still.
#           higher beta      = less lag when moving fast.
ONE_EURO_MIN_CUTOFF = 1.4
ONE_EURO_BETA = 0.02
ONE_EURO_D_CUTOFF = 1.0

# Plain EMA smoothing factor, used when FILTER_TYPE == "ema".
# 0 = frozen, 1 = no smoothing at all.
SMOOTHING_FACTOR = 0.5

# Time constants (seconds) for the dt-aware exponential smoothers.
# Larger = smoother + more latency.
DISTANCE_SMOOTHING_TAU = 0.05   # Smoothing on the normalized pinch distance.
VELOCITY_SMOOTHING_TAU = 0.08   # Smoothing on the pinch-motion velocity.
SCALE_SMOOTHING_TAU = 0.25      # Smoothing on the hand-size reference length.

# ---------------------------------------------------------------------------
# PINCH DETECTION  (all distances are NORMALIZED by hand size -- unitless)
# ---------------------------------------------------------------------------
# normalized_distance = |thumb_tip - index_tip| / hand_reference_length
# Touching fingers land near ~0.20; a full spread lands near ~1.30.
# Hysteresis: START must be LESS than RELEASE, otherwise the state flickers.
PINCH_START_THRESHOLD = 0.32    # Below this -> pinch begins.
PINCH_RELEASE_THRESHOLD = 0.48  # Above this -> pinch ends.

# The pinch must be held this long before it starts controlling brightness.
# This is what stops an accidental brush of the fingers from doing anything.
PINCH_HOLD_TIME = 0.15          # seconds

# ---------------------------------------------------------------------------
# "MAXIMUM SPREAD" GESTURE  -> snap brightness to a high level, ONCE.
# ---------------------------------------------------------------------------
ENABLE_SPREAD_GESTURE = True
SPREAD_START_THRESHOLD = 1.15   # Above this (held) -> trigger the snap.
SPREAD_RELEASE_THRESHOLD = 0.95 # Must drop below this to re-arm the trigger.
SPREAD_HOLD_TIME = 0.25         # seconds the spread must be held.
SPREAD_BRIGHTNESS = 100         # Brightness to snap to.

# ---------------------------------------------------------------------------
# "THUMB + INDEX + PINKY (🤟) TO LOCK" GESTURE -> lock workstation (Win+L)
# ---------------------------------------------------------------------------
# Extend thumb, index, and pinky (with middle and ring folded) to lock the
# workstation instantly. Replaces the old finger swipe.
LOCK_GESTURE_ENABLED = True      # Toggle at runtime with 'l', or --no-lock-gesture.
LOCK_HOLD_TIME = 0.05            # Seconds the pose must be held to lock (0.05s = instant ~2 frames).
LOCK_COOLDOWN = 3.0              # Seconds the gesture is ignored after it fires.

# Backward compatibility aliases
LOCK_REQUIRE_POINTING = True
LOCK_LINE_MIN_LENGTH = 0.65
LOCK_LINE_MAX_VERTICAL_RATIO = 0.45
LOCK_LINE_WINDOW = 1.0
LOCK_LINE_COOLDOWN = LOCK_COOLDOWN

# ---------------------------------------------------------------------------
# MOVEMENT -> BRIGHTNESS
# ---------------------------------------------------------------------------
CONTROL_AXIS = "y"          # "y" = move up/down, "x" = move left/right.
INVERT_DIRECTION = False    # Flip if the direction feels backwards.

# Velocity is measured in HAND-LENGTHS PER SECOND, so it does not change when
# you move closer to or further from the camera.
#
# Anything slower than the dead zone is treated as "not moving" -> no change.
MOVEMENT_DEADZONE = 0.35    # hand-lengths/sec. Raise if brightness drifts.
# Hysteresis on the moving/stationary decision, as a fraction of the dead zone.
MOVEMENT_STOP_RATIO = 0.6   # Stops being "moving" below deadzone * this.

# Brightness-percent change per (hand-length/sec) of motion, per second.
SENSITIVITY = 55.0          # Raise = faster response to the same movement.

# Hard cap on how fast the *target* can move. Prevents violent jumps.
MAX_BRIGHTNESS_RATE = 90.0  # percent per second

# --- Depth guard ------------------------------------------------------------
# Moving your hand toward or away from the camera makes the pinch point drift
# across the image even though your fingers never moved. Normalizing by hand
# size removes most of that; this guard removes the rest by ignoring motion
# during frames where the hand's apparent SIZE is changing quickly (which is
# what pure depth motion looks like).
DEPTH_GUARD_ENABLED = True
DEPTH_GUARD_THRESHOLD = 1.0  # relative hand-size change per second.
                             # Raise toward 5.0 to effectively disable.

# ---------------------------------------------------------------------------
# BRIGHTNESS OUTPUT
# ---------------------------------------------------------------------------
MIN_BRIGHTNESS = 10         # Never go darker than this.
MAX_BRIGHTNESS = 100        # Never go brighter than this.

# The applied value chases the target; this caps the applied ramp speed.
BRIGHTNESS_SMOOTHING_TAU = 0.10   # seconds; larger = softer ramp.
MAX_APPLIED_RATE = 120.0          # percent per second on the applied value.

# Hardware write throttling. DDC/CI (external monitors) is SLOW, so we
# coalesce writes on a background thread and rate-limit them here.
BRIGHTNESS_MIN_STEP = 1.0         # Skip writes smaller than this (percent).
BRIGHTNESS_WRITE_INTERVAL = 0.06  # Minimum seconds between hardware writes.
BRIGHTNESS_FAILURE_LIMIT = 5      # Disable a display after N consecutive fails.

# ---------------------------------------------------------------------------
# SAFETY
# ---------------------------------------------------------------------------
# If the hand vanishes, brightness changes stop IMMEDIATELY. This grace period
# only decides how long we wait before also wiping the gesture state, so a
# single dropped frame does not force you to re-pinch.
HAND_LOST_GRACE = 0.20      # seconds

# dt is clamped to this range so a stalled frame cannot produce a huge jump.
MIN_DELTA_TIME = 1.0 / 240.0
MAX_DELTA_TIME = 0.20

# ---------------------------------------------------------------------------
# WINDOW SWITCHING (Index-only horizontal swipe / pinch swipe)
# ---------------------------------------------------------------------------
WINDOW_SWITCH_ENABLED = True
WINDOW_SWITCH_CONFIRM_FRAMES = 3     # Consecutive index-only frames before swipe tracking starts.
WINDOW_SWITCH_MIN_DISTANCE = 0.55    # hand-lengths of horizontal travel to trigger.
WINDOW_SWITCH_MAX_VERTICAL_RATIO = 0.40  # max |vertical| / horizontal for straightness.
WINDOW_SWITCH_SWIPE_WINDOW = 0.75    # seconds: path samples older than this are pruned.
WINDOW_SWITCH_COOLDOWN = 1.2         # seconds between successive switches.

# ---------------------------------------------------------------------------
# WINDOWED MODE & FIST TRACKING (Closed fist -> un-maximize + drag window)
# ---------------------------------------------------------------------------
WINDOW_MOVE_ENABLED = True
FIST_CONFIRM_FRAMES = 7              # Consecutive closed-fist frames (~0.23s) to confirm.
FIST_LOST_GRACE = 0.15               # Seconds of tracking flicker tolerance while moving window.
FIST_MOVE_SENSITIVITY = 1.6          # Screen-widths moved per full camera-width fist travel.
FIST_SMOOTHING_TAU = 0.05            # Seconds: exponential smoothing time constant on window pos.
FIST_MOVE_DEADZONE_PX = 2.0          # Minimum pixel movement before issuing SetWindowPos.
FIST_MAX_STEP_PX = 160.0             # Max per-frame window move step (prevents landmark jumps).

# ---------------------------------------------------------------------------
# SCREENSHOT (Close and open fist 2 times -> save screenshot to Desktop)
# ---------------------------------------------------------------------------
SCREENSHOT_ENABLED = True
SCREENSHOT_POSE_CONFIRM_FRAMES = 2   # Consecutive frames to confirm closed/open transition.
SCREENSHOT_SEQUENCE_TIMEOUT = 3.5    # Seconds allowed to complete 2 close+open cycles.
SCREENSHOT_MAX_CLOSE_DURATION = 1.2  # Max hold time of one close before treating as drag, not pump.
SCREENSHOT_COOLDOWN = 3.0            # Seconds after capture before another screenshot can fire.

# ---------------------------------------------------------------------------
# APP LAUNCH (middle finger gesture → Chrome + YouTube)
# ---------------------------------------------------------------------------
APP_LAUNCH_ENABLED = True
APP_LAUNCH_HOLD_TIME = 1.0           # seconds the gesture must be held to confirm.
APP_LAUNCH_COOLDOWN = 5.0            # seconds before the gesture can fire again.

# ---------------------------------------------------------------------------
# EMERGENCY STOP
# ---------------------------------------------------------------------------
EMERGENCY_STOP_KEY = "p"             # key to toggle pause (in preview window).

# ---------------------------------------------------------------------------
# UI / DEBUG
# ---------------------------------------------------------------------------
SHOW_UI = True              # Toggle at runtime with 'u'.
DEBUG_MODE = False          # Toggle at runtime with 'd'.
DRAW_SKELETON = True        # Draw the full 21-point hand skeleton.
WINDOW_NAME = "Finger Brightness Controller"
FPS_AVERAGE_WINDOW = 30     # Frames used for the FPS readout.


# ===========================================================================
#  Config object -- defaults mirror the constants above. Command-line flags
#  in main.py override fields on an instance of this.
# ===========================================================================
@dataclass
class Config:
    # Camera
    camera_index: int = CAMERA_INDEX
    camera_width: int = CAMERA_WIDTH
    camera_height: int = CAMERA_HEIGHT
    camera_fps: int = CAMERA_FPS
    mirror_view: bool = MIRROR_VIEW
    process_width: int = PROCESS_WIDTH

    # Tracking
    detection_confidence: float = DETECTION_CONFIDENCE
    tracking_confidence: float = TRACKING_CONFIDENCE
    model_complexity: int = MODEL_COMPLEXITY
    max_num_hands: int = MAX_NUM_HANDS
    tracker_api: str = TRACKER_API
    model_path: "str | None" = MODEL_PATH
    auto_download_model: bool = AUTO_DOWNLOAD_MODEL

    # Filtering
    filter_type: str = FILTER_TYPE
    one_euro_min_cutoff: float = ONE_EURO_MIN_CUTOFF
    one_euro_beta: float = ONE_EURO_BETA
    one_euro_d_cutoff: float = ONE_EURO_D_CUTOFF
    smoothing_factor: float = SMOOTHING_FACTOR
    distance_smoothing_tau: float = DISTANCE_SMOOTHING_TAU
    velocity_smoothing_tau: float = VELOCITY_SMOOTHING_TAU
    scale_smoothing_tau: float = SCALE_SMOOTHING_TAU

    # Pinch
    pinch_start_threshold: float = PINCH_START_THRESHOLD
    pinch_release_threshold: float = PINCH_RELEASE_THRESHOLD
    pinch_hold_time: float = PINCH_HOLD_TIME

    # Spread gesture
    enable_spread_gesture: bool = ENABLE_SPREAD_GESTURE
    spread_start_threshold: float = SPREAD_START_THRESHOLD
    spread_release_threshold: float = SPREAD_RELEASE_THRESHOLD
    spread_hold_time: float = SPREAD_HOLD_TIME
    spread_brightness: float = SPREAD_BRIGHTNESS

    # Lock gesture (thumb + index + pinky up -> lock the screen)
    lock_gesture_enabled: bool = LOCK_GESTURE_ENABLED
    lock_hold_time: float = LOCK_HOLD_TIME
    lock_cooldown: float = LOCK_COOLDOWN
    # Backward compatibility aliases
    lock_require_pointing: bool = LOCK_REQUIRE_POINTING
    lock_line_min_length: float = LOCK_LINE_MIN_LENGTH
    lock_line_max_vertical_ratio: float = LOCK_LINE_MAX_VERTICAL_RATIO
    lock_line_window: float = LOCK_LINE_WINDOW
    lock_line_cooldown: float = LOCK_LINE_COOLDOWN

    # Window switching
    window_switch_enabled: bool = WINDOW_SWITCH_ENABLED
    window_switch_confirm_frames: int = WINDOW_SWITCH_CONFIRM_FRAMES
    window_switch_min_distance: float = WINDOW_SWITCH_MIN_DISTANCE
    window_switch_max_vertical_ratio: float = WINDOW_SWITCH_MAX_VERTICAL_RATIO
    window_switch_swipe_window: float = WINDOW_SWITCH_SWIPE_WINDOW
    window_switch_cooldown: float = WINDOW_SWITCH_COOLDOWN

    # Windowed mode & fist movement
    window_move_enabled: bool = WINDOW_MOVE_ENABLED
    fist_confirm_frames: int = FIST_CONFIRM_FRAMES
    fist_lost_grace: float = FIST_LOST_GRACE
    fist_move_sensitivity: float = FIST_MOVE_SENSITIVITY
    fist_smoothing_tau: float = FIST_SMOOTHING_TAU
    fist_move_deadzone_px: float = FIST_MOVE_DEADZONE_PX
    fist_max_step_px: float = FIST_MAX_STEP_PX

    # Screenshot gesture
    screenshot_enabled: bool = SCREENSHOT_ENABLED
    screenshot_pose_confirm_frames: int = SCREENSHOT_POSE_CONFIRM_FRAMES
    screenshot_sequence_timeout: float = SCREENSHOT_SEQUENCE_TIMEOUT
    screenshot_max_close_duration: float = SCREENSHOT_MAX_CLOSE_DURATION
    screenshot_cooldown: float = SCREENSHOT_COOLDOWN

    # App launch
    app_launch_enabled: bool = APP_LAUNCH_ENABLED
    app_launch_hold_time: float = APP_LAUNCH_HOLD_TIME
    app_launch_cooldown: float = APP_LAUNCH_COOLDOWN

    # Emergency stop
    emergency_stop_key: str = EMERGENCY_STOP_KEY

    # Movement mapping
    control_axis: str = CONTROL_AXIS
    invert_direction: bool = INVERT_DIRECTION
    movement_deadzone: float = MOVEMENT_DEADZONE
    movement_stop_ratio: float = MOVEMENT_STOP_RATIO
    sensitivity: float = SENSITIVITY
    max_brightness_rate: float = MAX_BRIGHTNESS_RATE
    depth_guard_enabled: bool = DEPTH_GUARD_ENABLED
    depth_guard_threshold: float = DEPTH_GUARD_THRESHOLD

    # Brightness output
    min_brightness: float = MIN_BRIGHTNESS
    max_brightness: float = MAX_BRIGHTNESS
    brightness_smoothing_tau: float = BRIGHTNESS_SMOOTHING_TAU
    max_applied_rate: float = MAX_APPLIED_RATE
    brightness_min_step: float = BRIGHTNESS_MIN_STEP
    brightness_write_interval: float = BRIGHTNESS_WRITE_INTERVAL
    brightness_failure_limit: int = BRIGHTNESS_FAILURE_LIMIT

    # Safety
    hand_lost_grace: float = HAND_LOST_GRACE
    min_delta_time: float = MIN_DELTA_TIME
    max_delta_time: float = MAX_DELTA_TIME

    # UI
    show_ui: bool = SHOW_UI
    debug_mode: bool = DEBUG_MODE
    draw_skeleton: bool = DRAW_SKELETON
    window_name: str = WINDOW_NAME
    fps_average_window: int = FPS_AVERAGE_WINDOW

    # Runtime-only options (set from the command line)
    display: "int | str | None" = None   # Which monitor to control.
    dry_run: bool = False                # Simulate; never touch the hardware.
    background: bool = False             # Headless always-on mode (the .exe).

    # -- validation ---------------------------------------------------------
    def validate(self) -> None:
        """Fail loudly at startup rather than behaving strangely later."""
        errors = []

        if self.pinch_start_threshold >= self.pinch_release_threshold:
            errors.append(
                "PINCH_START_THRESHOLD must be < PINCH_RELEASE_THRESHOLD "
                f"(got {self.pinch_start_threshold} and "
                f"{self.pinch_release_threshold}). Without this gap the pinch "
                "state will flicker on tracking noise."
            )
        if self.spread_release_threshold >= self.spread_start_threshold:
            errors.append(
                "SPREAD_RELEASE_THRESHOLD must be < SPREAD_START_THRESHOLD."
            )
        if self.pinch_release_threshold >= self.spread_release_threshold:
            errors.append(
                "PINCH_RELEASE_THRESHOLD must be < SPREAD_RELEASE_THRESHOLD, "
                "otherwise the pinch and spread gestures overlap."
            )
        if not 0 <= self.min_brightness < self.max_brightness <= 100:
            errors.append(
                "Require 0 <= MIN_BRIGHTNESS < MAX_BRIGHTNESS <= 100."
            )
        if self.control_axis not in ("x", "y"):
            errors.append("CONTROL_AXIS must be 'x' or 'y'.")
        if self.filter_type not in ("oneeuro", "ema", "none"):
            errors.append("FILTER_TYPE must be 'oneeuro', 'ema' or 'none'.")
        if not 0.0 < self.smoothing_factor <= 1.0:
            errors.append("SMOOTHING_FACTOR must be in (0, 1].")
        if self.movement_deadzone < 0:
            errors.append("MOVEMENT_DEADZONE must be >= 0.")
        if not 0.0 <= self.movement_stop_ratio <= 1.0:
            errors.append("MOVEMENT_STOP_RATIO must be in [0, 1].")
        if self.sensitivity <= 0:
            errors.append("SENSITIVITY must be > 0.")
        if self.model_complexity not in (0, 1):
            errors.append("MODEL_COMPLEXITY must be 0 or 1.")
        if self.tracker_api not in ("auto", "tasks", "legacy"):
            errors.append("TRACKER_API must be 'auto', 'tasks' or 'legacy'.")
        if self.max_num_hands < 1:
            errors.append("MAX_NUM_HANDS must be >= 1.")
        if not 0.0 < self.detection_confidence <= 1.0:
            errors.append("DETECTION_CONFIDENCE must be in (0, 1].")
        if not 0.0 < self.tracking_confidence <= 1.0:
            errors.append("TRACKING_CONFIDENCE must be in (0, 1].")
        if self.process_width < 160:
            errors.append("PROCESS_WIDTH below 160 breaks hand detection.")
        if self.min_delta_time <= 0 or self.max_delta_time <= self.min_delta_time:
            errors.append("Require 0 < MIN_DELTA_TIME < MAX_DELTA_TIME.")
        if self.lock_hold_time < 0:
            errors.append("LOCK_HOLD_TIME must be >= 0.")
        if self.lock_cooldown < 0:
            errors.append("LOCK_COOLDOWN must be >= 0.")
        if self.window_switch_confirm_frames < 1:
            errors.append("WINDOW_SWITCH_CONFIRM_FRAMES must be >= 1.")
        if self.window_switch_min_distance <= 0:
            errors.append("WINDOW_SWITCH_MIN_DISTANCE must be > 0.")
        if self.window_switch_cooldown < 0:
            errors.append("WINDOW_SWITCH_COOLDOWN must be >= 0.")
        if self.fist_confirm_frames < 1:
            errors.append("FIST_CONFIRM_FRAMES must be >= 1.")
        if self.fist_lost_grace < 0:
            errors.append("FIST_LOST_GRACE must be >= 0.")
        if self.fist_move_sensitivity <= 0:
            errors.append("FIST_MOVE_SENSITIVITY must be > 0.")
        if self.fist_smoothing_tau < 0:
            errors.append("FIST_SMOOTHING_TAU must be >= 0.")
        if self.fist_move_deadzone_px < 0:
            errors.append("FIST_MOVE_DEADZONE_PX must be >= 0.")
        if self.fist_max_step_px <= 0:
            errors.append("FIST_MAX_STEP_PX must be > 0.")
        if self.screenshot_pose_confirm_frames < 1:
            errors.append("SCREENSHOT_POSE_CONFIRM_FRAMES must be >= 1.")
        if self.screenshot_sequence_timeout <= 0:
            errors.append("SCREENSHOT_SEQUENCE_TIMEOUT must be > 0.")
        if self.screenshot_max_close_duration <= 0:
            errors.append("SCREENSHOT_MAX_CLOSE_DURATION must be > 0.")
        if self.screenshot_cooldown < 0:
            errors.append("SCREENSHOT_COOLDOWN must be >= 0.")
        if self.app_launch_hold_time <= 0:
            errors.append("APP_LAUNCH_HOLD_TIME must be > 0.")
        if self.app_launch_cooldown < 0:
            errors.append("APP_LAUNCH_COOLDOWN must be >= 0.")

        if errors:
            raise ValueError(
                "Invalid configuration:\n  - " + "\n  - ".join(errors)
            )

    def describe(self) -> str:
        """Readable dump of every field, used by --debug at startup."""
        lines = []
        for f in fields(self):
            lines.append(f"  {f.name:28s} = {getattr(self, f.name)!r}")
        return "\n".join(lines)
