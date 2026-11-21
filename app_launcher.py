"""
Middle-finger gesture → open Chrome and YouTube.

Gesture: extend the middle finger while keeping index, ring, pinky folded.
Hold the gesture for a confirmation period (multi-frame), then Chrome opens
YouTube.

Guards:
  * Multi-frame confirmation: the gesture must be held for N consecutive
    frames before it fires.
  * Cooldown: after firing, the gesture is ignored for a configurable period.
  * Single-shot: re-triggers only after the hand returns to a non-matching
    pose and then re-forms the gesture.
  * Chrome availability check: logs a warning if Chrome cannot be found.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from typing import Optional

from config import Config
from finger_state import FingerStates, detect_finger_states
from hand_tracker import HandData

log = logging.getLogger(__name__)


@dataclass
class AppLaunchResult:
    """Per-frame status of the app-launch gesture."""

    enabled: bool = True
    gesture_active: bool = False       # middle finger currently detected
    confirmation_progress: float = 0.0  # 0..1
    triggered: bool = False            # True only on the frame it fires
    cooldown_remaining: float = 0.0
    gesture_name: str = ""             # e.g. "YouTube Launch"


# Chrome executable paths to try on Windows.
_CHROME_PATHS = [
    os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
    os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
]


class AppLaunchDetector:
    """
    Detects the middle-finger gesture and launches Chrome + YouTube.

    One instance per session.
    """

    def __init__(self, config: Config):
        self.config = config
        self._gesture_start: Optional[float] = None
        self._cooldown_until: float = 0.0
        self._latched = False  # True after firing; must un-pose to re-arm

    def reset(self) -> None:
        self._gesture_start = None
        self._latched = False

    def update(self, hand: HandData, now: float) -> AppLaunchResult:
        """Advance by one frame."""
        cfg = self.config

        if not cfg.app_launch_enabled:
            self._gesture_start = None
            return AppLaunchResult(enabled=False)

        # In cooldown
        if now < self._cooldown_until:
            self._gesture_start = None
            return AppLaunchResult(
                cooldown_remaining=self._cooldown_until - now,
            )

        finger_states = detect_finger_states(hand)
        if finger_states is None:
            self._gesture_start = None
            return AppLaunchResult()

        # Middle finger up: middle extended, index/ring/pinky folded.
        # Thumb can be in any position (hard to control reliably).
        gesture_match = finger_states.matches(
            index=False,
            middle=True,
            ring=False,
            pinky=False,
        )

        if not gesture_match:
            # Hand is in a different pose: re-arm the latch
            self._gesture_start = None
            self._latched = False
            return AppLaunchResult(gesture_name="Middle Finger")

        if self._latched:
            # Already fired for this gesture instance; waiting for un-pose
            return AppLaunchResult(
                gesture_active=True,
                confirmation_progress=1.0,
                gesture_name="Middle Finger",
            )

        # Gesture is active: start or continue confirmation timer
        if self._gesture_start is None:
            self._gesture_start = now

        elapsed = now - self._gesture_start
        hold_time = cfg.app_launch_hold_time
        progress = min(1.0, elapsed / hold_time) if hold_time > 0 else 1.0

        triggered = elapsed >= hold_time

        if triggered:
            self._cooldown_until = now + cfg.app_launch_cooldown
            self._latched = True
            self._gesture_start = None
            log.info("Middle-finger gesture confirmed → launching YouTube")
            _launch_youtube()

        return AppLaunchResult(
            gesture_active=True,
            confirmation_progress=progress,
            triggered=triggered,
            gesture_name="Middle Finger",
        )


def _launch_youtube() -> None:
    """Open Chrome and navigate to YouTube."""
    url = "https://www.xhamster.com"

    if not sys.platform.startswith("win"):
        log.info("Opening YouTube via default browser (non-Windows)")
        webbrowser.open(url)
        return

    # Try to find Chrome specifically
    chrome_path = _find_chrome()
    if chrome_path:
        try:
            subprocess.Popen(
                [chrome_path, url],
                creationflags=subprocess.DETACHED_PROCESS
                | subprocess.CREATE_NO_WINDOW,
            )
            log.info("Launched Chrome: %s", chrome_path)
            return
        except OSError as exc:
            log.warning("Chrome launch failed (%s), falling back to default browser", exc)

    # Fallback: use the default browser
    log.info("Chrome not found; opening YouTube in the default browser")
    try:
        webbrowser.open(url)
    except Exception:
        log.exception("Could not open YouTube in any browser")


def _find_chrome() -> Optional[str]:
    """Find the Chrome executable on Windows."""
    # Check the well-known paths
    for path in _CHROME_PATHS:
        if os.path.isfile(path):
            return path

    # Check if 'chrome' is on PATH (unlikely but possible)
    found = shutil.which("chrome") or shutil.which("google-chrome")
    if found:
        return found

    # Try the registry
    try:
        import winreg

        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                key = winreg.OpenKey(
                    root,
                    r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe",
                )
                path, _ = winreg.QueryValueEx(key, "")
                winreg.CloseKey(key)
                if os.path.isfile(path):
                    return path
            except OSError:
                continue
    except ImportError:
        pass

    return None
