"""
Finger-Gesture Brightness Controller -- entry point.

    python main.py                 # normal run, with the preview window
    python main.py --debug         # add the live tuning readout
    python main.py --no-ui         # headless performance mode
    python main.py --list-displays # what can this machine control?
    python main.py --self-test     # verify the gesture logic, no camera needed

Pipeline
--------
    Camera -> HandTracker -> GestureController -> BrightnessController
                                 |
                                 +-> UIRenderer (optional)

Each stage owns exactly one job, so the gesture logic can be exercised
without a camera or a controllable display (see --self-test).
"""

from __future__ import annotations

import os

# Must be set before MediaPipe (and therefore its bundled glog/absl) loads,
# otherwise the console fills with C++ INFO chatter on every run.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import logging
import signal
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

from brightness_controller import BrightnessController, list_displays
from camera import Camera, CameraError
from config import Config
from gesture_controller import GestureController, GestureResult
from gesture_manager import GestureManager, GestureManagerResult
from hand_tracker import HandData, HandTracker
from lock_gesture import LineLockDetector, LockGestureResult, lock_workstation
from ui import FPSCounter, UIRenderer

log = logging.getLogger("finger_brightness")

# Set by the SIGINT handler; polled by the main loop.
_stop_requested = False

# Headless mode prints a status line at most this often.
STATUS_INTERVAL = 0.5

# How long to idle between retries while the camera is unavailable.
NO_FRAME_SLEEP = 0.05

# True when running as a PyInstaller-built .exe rather than from source.
FROZEN = getattr(sys, "frozen", False)

# Used for the auto-start task name, the per-user data folder, and the log.
APP_ID = "FingerBrightness"


def app_data_dir() -> str:
    """Per-user folder for the log file and the stop signal (created lazily)."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or "."
    path = os.path.join(base, APP_ID)
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return "."
    return path


def stop_flag_path() -> str:
    """A file whose mere existence tells a background instance to shut down."""
    return os.path.join(app_data_dir(), "stop.flag")


def default_log_path() -> str:
    return os.path.join(app_data_dir(), "app.log")


# ===========================================================================
# Setup
# ===========================================================================
def _configure_logging(debug: bool, log_file: Optional[str]) -> None:
    level = logging.DEBUG if debug else logging.INFO
    handlers: list[logging.Handler] = []
    # A windowed PyInstaller build has no console: sys.stdout is None, and
    # attaching a StreamHandler to it would crash on the first log call.
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    if log_file:
        try:
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        except OSError:
            pass
    if not handlers:
        handlers.append(logging.NullHandler())

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)-22s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )

    # MediaPipe routes its Python-side warnings through absl.
    try:
        from absl import logging as absl_logging
        absl_logging.set_verbosity(absl_logging.ERROR)
    except Exception:
        pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finger-brightness",
        description="Control screen brightness with a thumb-index pinch "
                    "gesture tracked by your webcam.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    cam = parser.add_argument_group("camera")
    cam.add_argument("--camera", type=int, default=None, metavar="N",
                     help="camera index (0 is the default device)")
    cam.add_argument("--width", type=int, default=None,
                     help="capture width")
    cam.add_argument("--height", type=int, default=None,
                     help="capture height")
    cam.add_argument("--fps", type=int, default=None,
                     help="requested capture frame rate")
    cam.add_argument("--process-width", type=int, default=None,
                     help="width the frame is downscaled to for detection")
    cam.add_argument("--no-mirror", action="store_true",
                     help="do not flip the preview horizontally")

    track = parser.add_argument_group("tracking")
    track.add_argument("--detection-confidence", type=float, default=None)
    track.add_argument("--tracking-confidence", type=float, default=None)
    track.add_argument("--model-complexity", type=int, choices=(0, 1),
                       default=None,
                       help="0 = fast, 1 = accurate (legacy MediaPipe only)")
    track.add_argument("--tracker-api", choices=("auto", "tasks", "legacy"),
                       default=None,
                       help="MediaPipe API to use; 'legacy' needs "
                            "mediapipe<1.0")
    track.add_argument("--model-path", default=None, metavar="PATH",
                       help="hand_landmarker.task to use with the tasks API")
    track.add_argument("--no-download", action="store_true",
                       help="never fetch the model file over the network")
    track.add_argument("--filter", dest="filter_type",
                       choices=("oneeuro", "ema", "none"), default=None,
                       help="landmark noise filter")

    gest = parser.add_argument_group("gesture")
    gest.add_argument("--sensitivity", type=float, default=None,
                      help="brightness percent per hand-length of movement")
    gest.add_argument("--deadzone", type=float, default=None,
                      help="movement dead zone, hand-lengths per second")
    gest.add_argument("--pinch-start", type=float, default=None,
                      help="normalized distance below which a pinch begins")
    gest.add_argument("--pinch-release", type=float, default=None,
                      help="normalized distance above which a pinch ends")
    gest.add_argument("--hold-time", type=float, default=None,
                      help="seconds a pinch must be held before it controls")
    gest.add_argument("--axis", choices=("x", "y"), default=None,
                      help="movement axis that controls brightness")
    gest.add_argument("--invert", action="store_true",
                      help="reverse the movement direction")
    gest.add_argument("--no-spread-gesture", action="store_true",
                      help="disable the 'max spread jumps to bright' gesture")
    gest.add_argument("--no-lock-gesture", action="store_true",
                      help="disable the 'swipe to lock the screen' "
                           "gesture")
    gest.add_argument("--no-window-switch", action="store_true",
                      help="disable the window switching gesture")
    gest.add_argument("--no-window-move", action="store_true",
                      help="disable the closed-fist window movement gesture")
    gest.add_argument("--no-screenshot", action="store_true",
                      help="disable the double fist close/open screenshot gesture")
    gest.add_argument("--no-app-launch", action="store_true",
                      help="disable the middle-finger app launcher gesture")

    out = parser.add_argument_group("brightness")
    out.add_argument("--display", default=None, metavar="ID",
                     help="monitor index or name substring to control "
                          "(default: every controllable display)")
    out.add_argument("--min-brightness", type=float, default=None)
    out.add_argument("--max-brightness", type=float, default=None)
    out.add_argument("--dry-run", action="store_true",
                     help="simulate: never touch the actual display")

    misc = parser.add_argument_group("interface")
    misc.add_argument("--no-ui", action="store_true",
                      help="performance mode: no window, no drawing")
    misc.add_argument("--debug", action="store_true",
                      help="verbose logging plus the on-screen tuning panel")
    misc.add_argument("--no-skeleton", action="store_true",
                      help="draw only the thumb and index markers")
    misc.add_argument("--log-file", default=None, metavar="PATH")
    misc.add_argument("--background", action="store_true",
                      help="headless always-on mode: no window, no console "
                           "input, log to a file (used by the .exe autostart)")
    misc.add_argument("--check", action="store_true",
                      help="verify the model, camera-free, and exit "
                           "(post-install sanity check)")
    misc.add_argument("--stop", action="store_true",
                      help="signal a running background instance to quit, "
                           "then exit")
    misc.add_argument("--list-displays", action="store_true",
                      help="print controllable displays and exit")
    misc.add_argument("--self-test", action="store_true",
                      help="run the gesture logic checks and exit")

    return parser


def _apply_args(config: Config, args: argparse.Namespace) -> Config:
    """Copy any explicitly-provided flags over the config defaults."""
    simple = {
        "camera": "camera_index",
        "width": "camera_width",
        "height": "camera_height",
        "fps": "camera_fps",
        "process_width": "process_width",
        "detection_confidence": "detection_confidence",
        "tracking_confidence": "tracking_confidence",
        "model_complexity": "model_complexity",
        "tracker_api": "tracker_api",
        "model_path": "model_path",
        "filter_type": "filter_type",
        "sensitivity": "sensitivity",
        "deadzone": "movement_deadzone",
        "pinch_start": "pinch_start_threshold",
        "pinch_release": "pinch_release_threshold",
        "hold_time": "pinch_hold_time",
        "axis": "control_axis",
        "display": "display",
        "min_brightness": "min_brightness",
        "max_brightness": "max_brightness",
    }
    for arg_name, field_name in simple.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            setattr(config, field_name, value)

    if args.no_mirror:
        config.mirror_view = False
    if args.no_download:
        config.auto_download_model = False
    if args.invert:
        config.invert_direction = True
    if args.no_spread_gesture:
        config.enable_spread_gesture = False
    if args.no_lock_gesture:
        config.lock_gesture_enabled = False
    if getattr(args, "no_window_switch", False):
        config.window_switch_enabled = False
    if getattr(args, "no_window_move", False):
        config.window_move_enabled = False
    if getattr(args, "no_screenshot", False):
        config.screenshot_enabled = False
    if getattr(args, "no_app_launch", False):
        config.app_launch_enabled = False
    if args.dry_run:
        config.dry_run = True
    if args.no_ui:
        config.show_ui = False
    if args.debug:
        config.debug_mode = True
    if args.no_skeleton:
        config.draw_skeleton = False
    if getattr(args, "background", False):
        config.background = True
        config.show_ui = False

    return config


# ===========================================================================
# Main loop
# ===========================================================================
class Application:
    """Owns every component and the frame loop that drives them."""

    def __init__(self, config: Config):
        self.config = config
        self.camera = Camera(config)
        self.tracker: Optional[HandTracker] = None
        self.brightness: Optional[BrightnessController] = None
        self.gesture = GestureController(config)
        self.locker = LineLockDetector(config)
        self.gesture_mgr = GestureManager(config)
        self.ui = UIRenderer(config)
        self.fps = FPSCounter(config.fps_average_window)
        self._window_open = False
        self._window_seen_alive = False
        self._last_status = 0.0
        self._running = True

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        self.camera.open()
        self.tracker = HandTracker(self.config)
        self.brightness = BrightnessController(self.config)

        log.info("Brightness backend: %s", self.brightness.describe())
        if self.config.background:
            log.info(
                "Ready (background mode). Tracking continuously. To stop: run "
                "Stop.bat, or 'python main.py --stop', or delete %s.",
                stop_flag_path())
        else:
            log.info(
                "Ready. Pinch thumb+index, then move %s to change brightness. "
                "%s to quit.",
                "up/down" if self.config.control_axis == "y" else "left/right",
                "Press q" if self.config.show_ui else "Press q or Ctrl+C",
            )
        if self.config.lock_gesture_enabled:
            log.info("Lock gesture on: extend thumb, index, and pinky (🤟) "
                     "to lock the screen instantly.")
        if self.config.debug_mode:
            log.debug("Active configuration:\n%s", self.config.describe())

        self._start_stop_watcher()

    def _start_stop_watcher(self) -> None:
        """
        In background mode, watch for a stop-signal file and shut down cleanly
        when it appears. This gives a hidden, no-console instance a graceful
        exit (camera released, brightness thread joined) without a hard kill.
        """
        if not self.config.background:
            return
        path = stop_flag_path()
        # Clear a stale signal left by a previous run before we start watching.
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass

        def watch() -> None:
            global _stop_requested
            while self._running and not _stop_requested:
                if os.path.exists(path):
                    log.info("Stop signal received")
                    _stop_requested = True
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    return
                time.sleep(0.3)

        threading.Thread(target=watch, name="stop-watcher",
                         daemon=True).start()

    def stop(self) -> None:
        self._running = False

    def close(self) -> None:
        """Release everything. Safe to call more than once."""
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.camera.release()
        if self.brightness is not None:
            self.brightness.close()
            self.brightness = None
        self._destroy_window()
        log.info("Shut down cleanly")

    # -- the loop -----------------------------------------------------------
    def run(self) -> int:
        assert self.brightness is not None, "call start() first"
        cfg = self.config
        previous = time.perf_counter()

        while self._running and not _stop_requested:
            frame = self.camera.read()

            now = time.perf_counter()
            raw_dt = now - previous
            previous = now
            self.fps.update(raw_dt)
            # Clamping keeps a stalled frame from producing an enormous
            # velocity or an enormous brightness step.
            dt = min(max(raw_dt, cfg.min_delta_time), cfg.max_delta_time)

            if frame is None:
                self._handle_no_frame(dt)
                continue

            hand = self.tracker.process(frame, dt)

            # --- Unified gesture processing ---
            frame_h, frame_w = frame.shape[:2]
            mgr_result = self.gesture_mgr.update(
                hand, dt, now, frame_size=(frame_w, frame_h)
            )
            result = mgr_result.brightness

            if result.brightness_set is not None:
                self.brightness.set_target(result.brightness_set)
            self.brightness.add(result.brightness_delta)
            self.brightness.tick(dt)

            if mgr_result.lock.triggered:
                self._lock_screen()

            if cfg.debug_mode and result.brightness_delta:
                log.debug(
                    "state=%-15s dist=%.3f v=%+.3f delta=%+.3f -> %.1f%%",
                    result.state.value, result.normalized_distance,
                    result.signed_velocity, result.brightness_delta,
                    self.brightness.target)

            self._present(frame, hand, result, mgr_result=mgr_result)
            if not self._pump_keys():
                break

        return 0

    def _lock_screen(self) -> None:
        """
        Carry out the circle-to-lock gesture.

        Wipes the brightness gesture state first so nothing keeps changing
        across the lock, then issues the Win32 lock. The detector's own
        cooldown prevents an immediate re-lock when the user signs back in.
        """
        self.gesture_mgr.reset(hard=True)
        ok = lock_workstation()
        log.info("Thumb+Index+Pinky (🤟) gesture recognised -> workstation lock %s",
                 "issued" if ok else "unavailable")

    def _handle_no_frame(self, dt: float) -> None:
        """Camera gave us nothing: freeze the gesture, keep the app alive."""
        self.gesture_mgr.reset(hard=True)
        self.brightness.tick(dt)

        if self.config.show_ui:
            blank = np.zeros(
                (self.camera.height, self.camera.width, 3), dtype=np.uint8)
            self._present(blank, HandData.none(), GestureResult(),
                          camera_connected=False)
        else:
            self._print_status(HandData.none(), GestureResult(),
                               camera_connected=False)

        if not self._pump_keys():
            self._running = False
            return

        # Without this the loop would spin thousands of times a second while
        # the camera is missing, burning a core for nothing. Reconnection is
        # rate-limited inside Camera anyway.
        time.sleep(NO_FRAME_SLEEP)

    def _present(
        self,
        frame: np.ndarray,
        hand: HandData,
        result: GestureResult,
        camera_connected: bool = True,
        mgr_result: Optional[GestureManagerResult] = None,
    ) -> None:
        if not self.config.show_ui:
            self._destroy_window()
            self._print_status(hand, result, camera_connected)
            return

        lock = mgr_result.lock if mgr_result else None
        self.ui.render(frame, hand, result, self.brightness, self.fps.fps,
                       camera_connected=camera_connected, lock=lock,
                       mgr_result=mgr_result)
        cv2.imshow(self.config.window_name, frame)
        self._window_open = True

    # -- console status (headless mode) -------------------------------------
    def _print_status(
        self, hand: HandData, result: GestureResult, camera_connected: bool
    ) -> None:
        # Nothing to write to in background / windowed-exe mode.
        if self.config.background or sys.stdout is None:
            return
        now = time.monotonic()
        if now - self._last_status < STATUS_INTERVAL:
            return
        self._last_status = now

        if not camera_connected:
            state = "camera lost"
        elif not hand.detected:
            state = "no hand"
        else:
            state = result.state.label

        arrow = {1: "^", -1: "v", 0: "-"}[result.direction]
        sys.stdout.write(
            f"\r  {state:<12s} | bright {self.brightness.percent:3d}% "
            f"| dist {result.normalized_distance:4.2f} "
            f"| vel {result.signed_velocity:+5.2f} {arrow} "
            f"| {self.fps.fps:4.1f} fps   "
        )
        sys.stdout.flush()

    # -- input --------------------------------------------------------------
    def _pump_keys(self) -> bool:
        """Process input. Returns False when the user asked to quit."""
        key = self._read_key()
        if key is None:
            return True

        cfg = self.config
        if key in (ord("q"), ord("Q"), 27):  # 27 = ESC
            log.info("Quit requested")
            return False
        if key in (ord("u"), ord("U")):
            cfg.show_ui = not cfg.show_ui
            if not cfg.show_ui:
                self._destroy_window()
                if sys.stdout is not None:
                    print()  # start the console status line on a fresh row
            log.info("UI %s", "on" if cfg.show_ui else "off")
        elif key in (ord("d"), ord("D")):
            cfg.debug_mode = not cfg.debug_mode
            logging.getLogger().setLevel(
                logging.DEBUG if cfg.debug_mode else logging.INFO)
            log.info("Debug %s", "on" if cfg.debug_mode else "off")
        elif key in (ord("s"), ord("S")):
            cfg.draw_skeleton = not cfg.draw_skeleton
        elif key in (ord("i"), ord("I")):
            cfg.invert_direction = not cfg.invert_direction
            log.info("Direction inverted: %s", cfg.invert_direction)
        if key in (ord("l"), ord("L")):
            cfg.lock_gesture_enabled = not cfg.lock_gesture_enabled
            if not cfg.lock_gesture_enabled:
                self.gesture_mgr.lock_detector.reset()
            log.info("Lock gesture %s",
                     "on" if cfg.lock_gesture_enabled else "off")
        elif key in (ord("r"), ord("R")):
            self.gesture_mgr.reset(hard=True)
            log.info("Gesture state reset")
        elif key in (ord("h"), ord("H")):
            self.ui.toggle_help()
        elif key in (ord("p"), ord("P")):
            paused = self.gesture_mgr.toggle_pause()
            log.info("Gesture recognition %s",
                     "PAUSED" if paused else "RESUMED")
        return True

    def _read_key(self) -> Optional[int]:
        # Background mode has neither a window nor a console to read from.
        if self.config.background:
            return None
        if self.config.show_ui and self._window_open:
            # waitKey also drives the window's event loop, so it must be called
            # every frame while a window exists.
            key = cv2.waitKey(1) & 0xFF
            if self._window_alive():
                self._window_seen_alive = True
            elif self._window_seen_alive:
                # Only trust "not visible" once it has actually been visible:
                # the property can still read 0 on the frame that creates it,
                # which would otherwise quit the app instantly on startup.
                log.info("Preview window closed")
                self._running = False
            return key if key != 0xFF else None
        return _read_console_key()

    def _window_alive(self) -> bool:
        try:
            return cv2.getWindowProperty(
                self.config.window_name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def _destroy_window(self) -> None:
        if not self._window_open:
            return
        try:
            cv2.destroyWindow(self.config.window_name)
            cv2.waitKey(1)  # let the window manager actually process it
        except cv2.error:
            pass
        self._window_open = False
        self._window_seen_alive = False


def _read_console_key() -> Optional[int]:
    """Non-blocking single keypress from the console (headless mode)."""
    try:
        import msvcrt
    except ImportError:
        return None
    try:
        if not msvcrt.kbhit():
            return None
        char = msvcrt.getch()
    except OSError:
        # No console attached (e.g. a windowed build): nothing to read.
        return None
    if char in (b"\x00", b"\xe0"):  # function/arrow key: discard the second byte
        try:
            msvcrt.getch()
        except OSError:
            pass
        return None
    return char[0]


# ===========================================================================
# Entry point
# ===========================================================================
def _install_signal_handler() -> None:
    def handler(signum, frame):  # noqa: ARG001 - signature fixed by signal
        global _stop_requested
        if not _stop_requested:
            _stop_requested = True
            if sys.stdout is not None:
                print()
            log.info("Interrupt received; shutting down...")

    try:
        signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError):  # pragma: no cover - non-main thread
        pass


def _run_check(config: Config) -> int:
    """
    Camera-free sanity check: load MediaPipe + the model, run one blank-frame
    detection, and probe the brightness backend. This is what proves a
    freshly-built .exe actually works, since it exercises the whole tracker
    path without needing a webcam.
    """
    try:
        config.validate()
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    log.info("Running install self-check...")
    try:
        tracker = HandTracker(config)
    except RuntimeError as exc:
        log.error("Hand tracker failed to initialise: %s", exc)
        return 1
    try:
        blank = np.zeros(
            (config.camera_height, config.camera_width, 3), dtype=np.uint8)
        hand = tracker.process(blank, 1.0 / 30.0)
        log.info("Hand tracker OK via %s (blank frame detected=%s)",
                 tracker.describe(), hand.detected)
    except Exception:
        log.exception("Hand tracker raised while processing a frame")
        return 1
    finally:
        tracker.close()

    brightness = BrightnessController(config)
    log.info("Brightness backend: %s (available=%s)",
             brightness.describe(), brightness.available)
    brightness.close()

    log.info("Self-check passed.")
    if sys.stdout is not None:
        print("Self-check passed. Details in the log"
              + (f": {default_log_path()}" if config.background else "."))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    # A double-clicked or Task-Scheduler-launched .exe receives no arguments.
    # Treat that as "run hidden in the background".
    raw_args = sys.argv[1:] if argv is None else argv
    if FROZEN and not raw_args:
        args.background = True

    # Background mode has no console, so force headless and log to a file.
    if args.background:
        args.no_ui = True
        if not args.log_file:
            args.log_file = default_log_path()

    _configure_logging(args.debug, args.log_file)

    if args.stop:
        # Touch the stop-flag file; a running background instance polls for it.
        path = stop_flag_path()
        try:
            open(path, "w").close()
            log.info("Stop signal written to %s", path)
            if sys.stdout is not None:
                print(f"Stop signal sent ({path}).")
            return 0
        except OSError as exc:
            log.error("Could not write the stop signal: %s", exc)
            return 1

    if args.list_displays:
        print(list_displays())
        return 0

    if args.self_test:
        from selftest import run_self_test
        return run_self_test()

    if args.check:
        return _run_check(_apply_args(Config(), args))

    config = _apply_args(Config(), args)
    try:
        config.validate()
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    _install_signal_handler()

    app = Application(config)
    try:
        app.start()
    except CameraError as exc:
        log.error("%s", exc)
        app.close()
        return 1
    except RuntimeError as exc:
        # Raised by HandTracker when MediaPipe is missing or unusable.
        log.error("%s", exc)
        app.close()
        return 1

    try:
        return app.run()
    except KeyboardInterrupt:
        if sys.stdout is not None:
            print()
        log.info("Interrupted")
        return 0
    except Exception:
        log.exception("Unhandled error in the main loop")
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
