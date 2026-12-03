"""
OpenCV overlay rendering.

Pure presentation: this module reads state and draws it. It holds no gesture
logic, so disabling the UI entirely (--no-ui / the 'u' key) changes nothing
about how the controller behaves -- it only stops the drawing work.
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import cv2
import numpy as np

from brightness_controller import BrightnessController
from config import Config
from gesture_controller import GestureResult, GestureState
from hand_tracker import HAND_CONNECTIONS, HandData
from lock_gesture import LockGestureResult

if TYPE_CHECKING:
    from gesture_manager import GestureManagerResult

# -- palette (BGR) ----------------------------------------------------------
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
DARK = (40, 40, 40)
GREEN = (120, 220, 120)
AMBER = (60, 190, 250)
RED = (80, 80, 240)
BLUE = (230, 180, 90)
CYAN = (220, 220, 120)
MAGENTA = (200, 120, 220)

FONT = cv2.FONT_HERSHEY_SIMPLEX

STATE_COLORS = {
    GestureState.IDLE: GREY,
    GestureState.PINCH_DETECTED: AMBER,
    GestureState.CONTROLLING: GREEN,
    GestureState.NO_MOVEMENT: BLUE,
    GestureState.PINCH_RELEASED: MAGENTA,
}

HELP_LINES = (
    "q / ESC  quit",
    "u        toggle UI",
    "d        toggle debug",
    "s        toggle skeleton",
    "i        invert direction",
    "l        toggle lock gesture",
    "r        reset gesture",
    "p        pause/resume all",
    "h        toggle this panel",
)


def _pt(value) -> tuple:
    """
    A numpy point as a tuple of plain Python ints.

    Recent OpenCV builds reject numpy integer scalars in point arguments
    ("Can't parse 'pt'"), so every coordinate handed to cv2 goes through here.
    """
    x, y = np.asarray(value, dtype=np.float64).ravel()[:2]
    return (int(x), int(y))


class UIRenderer:
    """Draws the overlay onto a copy-free BGR frame."""

    def __init__(self, config: Config):
        self.config = config
        self._show_help = False

    def toggle_help(self) -> None:
        self._show_help = not self._show_help

    # -- main entry point ---------------------------------------------------
    def render(
        self,
        frame: np.ndarray,
        hand: HandData,
        gesture: GestureResult,
        brightness: BrightnessController,
        fps: float,
        camera_connected: bool = True,
        lock: Optional[LockGestureResult] = None,
        mgr_result: Optional["GestureManagerResult"] = None,
    ) -> np.ndarray:
        if self.config.draw_skeleton and hand.detected:
            self._draw_skeleton(frame, hand)
        if hand.detected:
            self._draw_pinch(frame, hand, gesture)
            self._draw_lock(frame, hand, lock)
            if mgr_result:
                self._draw_app_launch_progress(frame, hand, mgr_result)
                self._draw_five_finger_progress(frame, hand, mgr_result)
                self._draw_index_switch_progress(frame, hand, mgr_result)
                self._draw_fist_move_progress(frame, mgr_result)

        self._draw_status_panel(frame, hand, gesture, brightness, fps,
                                mgr_result=mgr_result)
        self._draw_brightness_bar(frame, brightness)

        if mgr_result and mgr_result.paused:
            self._draw_banner(frame, "PAUSED - press P to resume", AMBER)
        elif not camera_connected:
            self._draw_banner(frame, "CAMERA DISCONNECTED - reconnecting...", RED)
        elif not brightness.available:
            self._draw_banner(
                frame, "SIMULATION MODE - no display is being changed", AMBER)

        # Trigger notification banners
        if mgr_result:
            if mgr_result.window_switch.triggered:
                desc = mgr_result.window_switch.trigger_type or mgr_result.window_switch.direction.value
                self._draw_notification(frame, f"Window Switch: {desc}", GREEN)
            elif mgr_result.window_move.windowed_triggered:
                self._draw_notification(frame, "Windowed Mode (Fist)", CYAN)
            elif mgr_result.app_launch.triggered:
                self._draw_notification(frame, "Launching YouTube...", GREEN)
            elif mgr_result.lock.triggered:
                self._draw_notification(frame, "Workstation Locked!", RED)

        if self.config.debug_mode:
            self._draw_debug(frame, hand, gesture, brightness, lock, mgr_result)
        if self._show_help:
            self._draw_help(frame)

        return frame

    # -- hand drawing -------------------------------------------------------
    @staticmethod
    def _draw_skeleton(frame: np.ndarray, hand: HandData) -> None:
        if hand.landmarks is None:
            return
        points = [_pt(p) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], DARK, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 3, GREY, -1, cv2.LINE_AA)

    def _draw_pinch(
        self, frame: np.ndarray, hand: HandData, gesture: GestureResult
    ) -> None:
        thumb = _pt(hand.thumb_tip)
        index = _pt(hand.index_tip)
        mid = _pt(hand.midpoint)
        color = STATE_COLORS.get(gesture.state, GREY)

        # Connecting line: solid once the pinch has latched.
        thickness = 3 if gesture.pinch_active else 1
        cv2.line(frame, thumb, index, color, thickness, cv2.LINE_AA)

        cv2.circle(frame, thumb, 11, color, -1, cv2.LINE_AA)
        cv2.circle(frame, thumb, 11, WHITE, 1, cv2.LINE_AA)
        cv2.circle(frame, index, 11, color, -1, cv2.LINE_AA)
        cv2.circle(frame, index, 11, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, "T", (thumb[0] - 4, thumb[1] + 4), FONT, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, "I", (index[0] - 3, index[1] + 4), FONT, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)

        # Normalized separation, printed next to the pinch itself.
        cv2.putText(frame, f"{gesture.normalized_distance:.2f}",
                    (mid[0] + 14, mid[1] - 8), FONT, 0.5, color, 1, cv2.LINE_AA)

        # Dwell-time rings: fill as the gesture arms.
        if gesture.hold_progress > 0:
            self._draw_arc(frame, mid, 22, gesture.hold_progress, AMBER)
        if gesture.spread_progress > 0:
            self._draw_arc(frame, mid, 26, gesture.spread_progress, CYAN)

        # Motion arrow while brightness is genuinely changing.
        if gesture.direction != 0:
            self._draw_arrow(frame, mid, gesture.direction, color)

    @staticmethod
    def _draw_arc(frame, center, radius, progress, color) -> None:
        cv2.ellipse(frame, center, (radius, radius), -90, 0,
                    int(360 * max(0.0, min(1.0, progress))), color, 3,
                    cv2.LINE_AA)

    def _draw_arrow(self, frame, mid, direction: int, color) -> None:
        if self.config.control_axis == "y":
            start = (mid[0], mid[1] + 34 * direction)
            end = (mid[0], mid[1] - 34 * direction)
        else:
            start = (mid[0] - 34 * direction, mid[1])
            end = (mid[0] + 34 * direction, mid[1])
        cv2.arrowedLine(frame, start, end, color, 3, cv2.LINE_AA,
                        tipLength=0.35)

    def _draw_lock(
        self, frame: np.ndarray, hand: HandData, lock: Optional[LockGestureResult]
    ) -> None:
        """
        Feedback for the Thumb + Index + Pinky (🤟) screen lock gesture.
        """
        if lock is None or not lock.gesture_active:
            return

        tip = _pt(hand.index_tip)
        color = RED if lock.progress >= 1.0 else AMBER

        # Draw lock indicator near the extended fingertip
        cv2.putText(frame, "LOCK 🤟", (tip[0] + 16, tip[1] - 10), FONT, 0.55, color, 2, cv2.LINE_AA)

        # Small confirmation arc around index fingertip
        if lock.progress > 0.0:
            self._draw_arc(frame, tip, 18, lock.progress, color)

    # -- panels -------------------------------------------------------------
    def _draw_status_panel(
        self,
        frame: np.ndarray,
        hand: HandData,
        gesture: GestureResult,
        brightness: BrightnessController,
        fps: float,
        mgr_result: Optional["GestureManagerResult"] = None,
    ) -> None:
        active_gesture = "Idle"
        status = "Running"
        if mgr_result:
            active_gesture = mgr_result.active_gesture
            if mgr_result.paused:
                status = "Paused"

        rows = [
            ("Hand",
             "Detected" if hand.detected else "Not Detected",
             GREEN if hand.detected else RED),
            ("Gesture", active_gesture,
             self._gesture_name_color(active_gesture)),
            ("Brightness", f"{brightness.percent}%", WHITE),
            ("Movement", self._movement_text(gesture),
             self._movement_color(gesture)),
            ("Status", status, GREEN if status == "Running" else AMBER),
            ("FPS", f"{fps:.0f}", self._fps_color(fps)),
        ]

        width, height = 260, 24 * len(rows) + 16
        self._panel(frame, 10, 10, width, height)

        y = 32
        for label, value, color in rows:
            cv2.putText(frame, f"{label}:", (20, y), FONT, 0.5, GREY, 1,
                        cv2.LINE_AA)
            cv2.putText(frame, value, (128, y), FONT, 0.5, color, 1,
                        cv2.LINE_AA)
            y += 24

        cv2.putText(frame, "h = help", (20, y - 2), FONT, 0.38, DARK, 1,
                    cv2.LINE_AA)

    @staticmethod
    def _movement_text(gesture: GestureResult) -> str:
        if gesture.depth_guard_active:
            return "Depth (ignored)"
        if gesture.direction > 0:
            return "UP - brighter"
        if gesture.direction < 0:
            return "DOWN - dimmer"
        return "Stable"

    @staticmethod
    def _movement_color(gesture: GestureResult):
        if gesture.depth_guard_active:
            return AMBER
        return GREEN if gesture.direction else GREY

    @staticmethod
    def _gesture_name_color(name: str):
        if name in ("PAUSED", "No Hand"):
            return RED
        if "Brightness" in name:
            return GREEN
        if "Window" in name or "Swip" in name or "Index" in name:
            return CYAN
        if "Move Window" in name or "Fist" in name:
            return BLUE
        if "YouTube" in name:
            return MAGENTA
        if "Pinch" in name or "Hold" in name:
            return AMBER
        if name == "Pointing":
            return BLUE
        return GREY

    @staticmethod
    def _fps_color(fps: float):
        if fps >= 24:
            return GREEN
        return AMBER if fps >= 15 else RED

    def _draw_brightness_bar(
        self, frame: np.ndarray, brightness: BrightnessController
    ) -> None:
        height, width = frame.shape[:2]
        x, y = width - 54, 30
        bar_h = min(240, height - 90)

        cv2.rectangle(frame, (x - 2, y - 2), (x + 26, y + bar_h + 2), DARK, -1)

        # Faint ticks at the configured min/max so the usable range is visible.
        for value in (self.config.min_brightness, self.config.max_brightness):
            ty = y + int(bar_h * (1.0 - value / 100.0))
            cv2.line(frame, (x - 2, ty), (x + 26, ty), (70, 70, 70), 1)

        # Filled portion = the value actually applied.
        applied = max(0.0, min(100.0, brightness.applied))
        fill = int(bar_h * applied / 100.0)
        if fill > 0:
            cv2.rectangle(frame, (x, y + bar_h - fill), (x + 24, y + bar_h),
                          self._bar_color(applied), -1)

        # Hollow marker = where the gesture is asking it to go.
        target_y = y + int(bar_h * (1.0 - max(0.0, min(100.0, brightness.target))
                                    / 100.0))
        cv2.line(frame, (x - 4, target_y), (x + 28, target_y), WHITE, 1,
                 cv2.LINE_AA)

        cv2.rectangle(frame, (x, y), (x + 24, y + bar_h), GREY, 1)
        cv2.putText(frame, f"{brightness.percent}%", (x - 6, y + bar_h + 20),
                    FONT, 0.45, WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def _bar_color(value: float):
        # Dim -> blue, bright -> warm. Purely decorative.
        t = value / 100.0
        return (int(220 - 120 * t), int(160 + 60 * t), int(90 + 140 * t))

    # -- overlays -----------------------------------------------------------
    def _draw_app_launch_progress(
        self,
        frame: np.ndarray,
        hand: HandData,
        mgr_result: "GestureManagerResult",
    ) -> None:
        """Draw a confirmation ring for the middle-finger gesture."""
        app = mgr_result.app_launch
        if not app.gesture_active or app.confirmation_progress <= 0.0:
            return

        # Draw near the middle fingertip if landmarks are available
        if hand.landmarks is not None:
            from hand_tracker import MIDDLE_TIP
            center = _pt(hand.landmarks[MIDDLE_TIP])
        else:
            center = _pt(hand.midpoint)

        color = GREEN if app.confirmation_progress >= 1.0 else MAGENTA
        self._draw_arc(frame, center, 30, app.confirmation_progress, color)
        pct = int(app.confirmation_progress * 100)
        cv2.putText(frame, f"YT {pct}%",
                    (center[0] + 20, center[1] - 15), FONT, 0.5,
                    color, 1, cv2.LINE_AA)

    def _draw_five_finger_progress(
        self,
        frame: np.ndarray,
        hand: HandData,
        mgr_result: "GestureManagerResult",
    ) -> None:
        """Draw visual feedback when five fingers come together."""
        ws = mgr_result.window_switch
        if not ws.five_finger_active or ws.gather_centroid is None:
            return

        center = _pt(ws.gather_centroid)
        color = GREEN if ws.gather_progress >= 1.0 else CYAN

        # Draw lines from all 5 fingertips to centroid to show cluster convergence
        if hand.landmarks is not None:
            from hand_tracker import (
                INDEX_TIP,
                MIDDLE_TIP,
                PINKY_TIP,
                RING_TIP,
                THUMB_TIP,
            )
            for tip_idx in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP):
                tip_pt = _pt(hand.landmarks[tip_idx])
                cv2.line(frame, tip_pt, center, CYAN, 1, cv2.LINE_AA)
                cv2.circle(frame, tip_pt, 4, CYAN, -1, cv2.LINE_AA)

        # Dwell progress arc around centroid
        self._draw_arc(frame, center, 24, ws.gather_progress, color)
        pct = int(ws.gather_progress * 100)
        cv2.putText(
            frame,
            f"5F {pct}%",
            (center[0] + 16, center[1] - 10),
            FONT,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    def _draw_index_switch_progress(
        self,
        frame: np.ndarray,
        hand: HandData,
        mgr_result: "GestureManagerResult",
    ) -> None:
        """Draw visual feedback near the index tip during index-only window switching."""
        ws = mgr_result.window_switch
        if not ws.index_only_active:
            return

        tip = _pt(hand.index_tip)
        color = GREEN if ws.progress >= 1.0 else CYAN
        self._draw_arc(frame, tip, 18, ws.progress, color)
        if ws.progress > 0.05:
            cv2.putText(
                frame,
                f"SWITCH {int(ws.progress * 100)}%",
                (tip[0] + 16, tip[1] - 10),
                FONT,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_fist_move_progress(
        self,
        frame: np.ndarray,
        mgr_result: "GestureManagerResult",
    ) -> None:
        """Draw visual feedback when a closed fist is detected / moving a window."""
        wm = mgr_result.window_move
        if not (wm.fist_detected or wm.active) or wm.fist_center is None:
            return

        center = _pt(wm.fist_center)
        if wm.active:
            cv2.circle(frame, center, 22, BLUE, 2, cv2.LINE_AA)
            dx, dy = wm.delta_px
            cv2.putText(
                frame,
                f"MOVE ({dx:+d}, {dy:+d})",
                (center[0] + 24, center[1] - 8),
                FONT,
                0.45,
                BLUE,
                1,
                cv2.LINE_AA,
            )
        else:
            self._draw_arc(frame, center, 22, wm.confirm_progress, AMBER)
            cv2.putText(
                frame,
                f"FIST {int(wm.confirm_progress * 100)}%",
                (center[0] + 24, center[1] - 8),
                FONT,
                0.45,
                AMBER,
                1,
                cv2.LINE_AA,
            )

    @staticmethod
    def _draw_notification(frame: np.ndarray, text: str, color) -> None:
        """Brief notification banner at the top-center of the frame."""
        height, width = frame.shape[:2]
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.65, 2)
        x = max(10, (width - tw) // 2)
        y = 50
        cv2.rectangle(frame, (x - 12, y - th - 10), (x + tw + 12, y + 10),
                      (25, 25, 25), -1)
        cv2.rectangle(frame, (x - 12, y - th - 10), (x + tw + 12, y + 10),
                      color, 2)
        cv2.putText(frame, text, (x, y), FONT, 0.65, color, 2, cv2.LINE_AA)

    # -- overlays -----------------------------------------------------------
    def _draw_debug(
        self,
        frame: np.ndarray,
        hand: HandData,
        gesture: GestureResult,
        brightness: BrightnessController,
        lock: Optional[LockGestureResult] = None,
        mgr_result: Optional["GestureManagerResult"] = None,
    ) -> None:
        lines = [
            f"thumb        {self._point(hand.thumb_tip, hand.detected)}",
            f"index        {self._point(hand.index_tip, hand.detected)}",
            f"wrist        {self._point(hand.wrist, hand.detected)}",
            f"hand scale   {hand.hand_scale:7.1f} px",
            f"dist raw     {hand.raw_distance:7.1f} px",
            f"dist norm    {gesture.normalized_distance:7.3f}"
            f"  (start<{self.config.pinch_start_threshold:.2f}"
            f" rel>{self.config.pinch_release_threshold:.2f})",
            f"pinch        {'YES' if gesture.pinch_active else 'no'}",
            f"state        {gesture.state.value}",
            f"vel x        {gesture.velocity[0]:+7.3f} hand/s",
            f"vel y        {gesture.velocity[1]:+7.3f} hand/s",
            f"vel signed   {gesture.signed_velocity:+7.3f}"
            f"  (deadzone {self.config.movement_deadzone:.2f})",
            f"speed        {gesture.speed:7.3f}",
            f"scale rate   {gesture.scale_rate:7.3f}"
            f"{'  GUARD' if gesture.depth_guard_active else ''}",
            f"delta        {gesture.brightness_delta:+7.3f} %",
            f"target       {brightness.target:7.2f} %",
            f"applied      {brightness.applied:7.2f} %",
            f"hw writes    {brightness.write_count:7d}",
            f"axis/invert  {self.config.control_axis} / "
            f"{self.config.invert_direction}",
        ]
        if lock is not None:
            pose = "point" if lock.pointing else ("off" if not lock.enabled
                                                  else "-")
            lines.append(
                f"lock pose    {pose:>7}  swipe {lock.progress:4.2f}"
                f"  len {lock.normalized_length:4.2f}")

        if mgr_result is not None:
            ws = mgr_result.window_switch
            wm = mgr_result.window_move
            al = mgr_result.app_launch
            lines.append(f"active       {mgr_result.active_gesture}")
            lines.append(
                f"win switch   {'idx' if ws.index_only_active else ('swipe' if ws.swiping else '-'):>7}"
                f"  prog {ws.progress:4.2f}"
                f"  cd {ws.cooldown_remaining:3.1f}s")
            lines.append(
                f"fist move    {'ACTIVE' if wm.active else ('confirm' if wm.fist_detected else '-'):>7}"
                f"  conf {wm.confirm_progress:4.2f}"
                f"  d={wm.delta_px[0]:+d},{wm.delta_px[1]:+d}")
            lines.append(
                f"app launch   "
                f"{'YES' if al.gesture_active else '-':>7}"
                f"  conf {al.confirmation_progress:4.2f}"
                f"  cd {al.cooldown_remaining:3.1f}s")
            if mgr_result.finger_states:
                fs = mgr_result.finger_states
                fingers = "".join([
                    "T" if fs.thumb else ".",
                    "I" if fs.index else ".",
                    "M" if fs.middle else ".",
                    "R" if fs.ring else ".",
                    "P" if fs.pinky else ".",
                ])
                lines.append(f"fingers      {fingers}")

        height = 18 * len(lines) + 16
        top = frame.shape[0] - height - 10
        self._panel(frame, 10, top, 380, height)

        y = top + 20
        for line in lines:
            cv2.putText(frame, line, (18, y), cv2.FONT_HERSHEY_PLAIN, 0.95,
                        CYAN, 1, cv2.LINE_AA)
            y += 18

    @staticmethod
    def _point(value: np.ndarray, detected: bool) -> str:
        if not detected:
            return "      -,      -"
        return f"{value[0]:7.1f},{value[1]:7.1f}"

    def _draw_help(self, frame: np.ndarray) -> None:
        width, height = 210, 18 * len(HELP_LINES) + 22
        x = frame.shape[1] - width - 10
        top = frame.shape[0] - height - 10
        self._panel(frame, x, top, width, height)

        cv2.putText(frame, "KEYS", (x + 10, top + 18), FONT, 0.45, WHITE, 1,
                    cv2.LINE_AA)
        y = top + 38
        for line in HELP_LINES:
            cv2.putText(frame, line, (x + 10, y), cv2.FONT_HERSHEY_PLAIN, 0.95,
                        GREY, 1, cv2.LINE_AA)
            y += 18

    @staticmethod
    def _draw_banner(frame: np.ndarray, text: str, color) -> None:
        height, width = frame.shape[:2]
        y = height - 18
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.55, 1)
        x = max(10, (width - tw) // 2)
        cv2.rectangle(frame, (x - 10, y - th - 10), (x + tw + 10, y + 8),
                      (25, 25, 25), -1)
        cv2.putText(frame, text, (x, y), FONT, 0.55, color, 1, cv2.LINE_AA)

    @staticmethod
    def _panel(frame: np.ndarray, x: int, y: int, w: int, h: int) -> None:
        """Semi-transparent dark panel, clipped to the frame."""
        height, width = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + w), min(height, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        region = frame[y0:y1, x0:x1]
        overlay = np.full(region.shape, 18, dtype=np.uint8)
        cv2.addWeighted(overlay, 0.55, region, 0.45, 0, region)
        cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (60, 60, 60), 1)


class FPSCounter:
    """Rolling average frame rate."""

    def __init__(self, window: int = 30):
        self.window = max(1, window)
        self._times: list[float] = []
        self._fps = 0.0

    def update(self, dt: float) -> float:
        if dt > 0:
            self._times.append(dt)
            if len(self._times) > self.window:
                del self._times[0]
            total = sum(self._times)
            if total > 0:
                self._fps = len(self._times) / total
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps
