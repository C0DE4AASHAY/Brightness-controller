"""
Windows brightness control.

Method chosen: the `screen-brightness-control` package.
-----------------------------------------------------
It is the most reliable option available from Python on Windows because it
covers the two mechanisms real machines actually use, and picks per display:

  * WMI (`WmiMonitorBrightnessMethods`) -- built-in laptop/tablet panels.
    Fast, no admin rights, works on essentially every laptop that has a
    brightness slider in Windows Settings.

  * DDC/CI over the `dxva2` API -- external monitors on HDMI/DP/DVI.
    Talks to the monitor's own brightness control the way its OSD buttons do.

Known limitations (please read)
-------------------------------
  * DDC/CI must be supported *and enabled* by the monitor. Many cheap panels
    and most USB-C docks/KVMs/adapter chains silently break it.
  * DDC/CI writes are slow: 50-500 ms each. That is why every write happens on
    a background thread here, with only the newest value kept.
  * Desktops with a discrete GPU sometimes expose nothing controllable at all.
  * Brightness is integer percent, 0-100. Some monitors quantise further
    (steps of 5 or 10), so the value you read back may not match what you set.
  * External monitors that go to sleep will fail writes until they wake.

If nothing controllable is found the app does not crash -- it drops into
simulation mode, where the gesture pipeline and UI keep working and the
intended brightness is logged instead of applied.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from config import Config

log = logging.getLogger(__name__)

# If a value is within this many percent of the target, snap to it. Prevents
# the exponential ramp from creeping toward the target forever.
SNAP_EPSILON = 0.25

# When a change is too small to be worth a hardware write, wait this long for
# it to stop changing, then write it anyway so the final value is exact.
SETTLE_TIME = 0.30


# ===========================================================================
# Backends
# ===========================================================================
@dataclass
class DisplayTarget:
    """One controllable display."""

    index: int
    name: str
    method: str
    enabled: bool = True
    failures: int = 0

    def __str__(self) -> str:
        state = "" if self.enabled else " [disabled]"
        return f"[{self.index}] {self.name} via {self.method}{state}"


class BrightnessBackend:
    """Interface implemented by the real and the simulated backend."""

    name = "none"
    available = False

    def read(self) -> Optional[float]:
        raise NotImplementedError

    def write(self, value: int) -> bool:
        """Return True if at least one display accepted the value."""
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class SimulationBackend(BrightnessBackend):
    """
    Accepts everything, changes nothing.

    Used for --dry-run and as the graceful fallback when no display can be
    controlled. Keeps the whole application testable on any machine.
    """

    name = "simulation"
    available = True

    def __init__(self, reason: str = "dry run", initial: float = 50.0):
        self.reason = reason
        self._value = float(initial)

    def read(self) -> Optional[float]:
        return self._value

    def write(self, value: int) -> bool:
        self._value = float(value)
        log.debug("[simulation] brightness -> %d%%", value)
        return True

    def describe(self) -> str:
        return f"simulation ({self.reason})"


class SbcBackend(BrightnessBackend):
    """screen-brightness-control backed implementation."""

    name = "screen-brightness-control"

    def __init__(self, config: Config):
        self.config = config
        self.targets: List[DisplayTarget] = []
        self._sbc = None
        self.available = False
        self._warned_all_failed = False
        self._discover()

    # -- discovery ----------------------------------------------------------
    def _discover(self) -> None:
        try:
            import screen_brightness_control as sbc
        except ImportError:
            log.warning(
                "screen-brightness-control is not installed "
                "(pip install screen-brightness-control)")
            return
        self._sbc = sbc

        infos = []
        try:
            infos = sbc.list_monitors_info()
        except Exception:
            log.debug("list_monitors_info() failed", exc_info=True)
            try:
                infos = [
                    {"name": n, "index": i}
                    for i, n in enumerate(sbc.list_monitors())
                ]
            except Exception:
                log.warning("Could not enumerate displays", exc_info=True)
                return

        wanted = self.config.display
        for position, info in enumerate(infos):
            index = info.get("index", position)
            if index is None:
                index = position
            name = (
                info.get("name")
                or info.get("model")
                or f"display {index}"
            )
            method = self._method_name(info.get("method"))

            if wanted is not None and not self._matches(wanted, index, name):
                continue

            # Probe: a display that cannot be read almost certainly cannot be
            # written either, so filter it out now rather than failing later.
            if self._probe(index):
                self.targets.append(
                    DisplayTarget(index=int(index), name=str(name),
                                  method=method))
            else:
                log.info("Display [%s] %s is not controllable; skipping",
                         index, name)

        self.available = bool(self.targets)
        if self.available:
            log.info("Controllable displays: %s",
                     ", ".join(str(t) for t in self.targets))
        else:
            log.warning("No controllable displays found")

    @staticmethod
    def _method_name(method) -> str:
        if method is None:
            return "unknown"
        return getattr(method, "__name__", None) or str(method)

    @staticmethod
    def _matches(wanted, index, name) -> bool:
        text = str(wanted).strip().lower()
        if text == str(index).lower():
            return True
        return text in str(name).lower()

    def _probe(self, index) -> bool:
        try:
            value = _unwrap(self._sbc.get_brightness(display=index))
        except Exception:
            log.debug("Probe failed for display %s", index, exc_info=True)
            return False
        return value is not None

    # -- io -----------------------------------------------------------------
    def read(self) -> Optional[float]:
        for target in self.targets:
            if not target.enabled:
                continue
            try:
                value = _unwrap(self._sbc.get_brightness(display=target.index))
            except Exception:
                log.debug("Read failed for %s", target, exc_info=True)
                continue
            if value is not None:
                return float(value)
        return None

    def write(self, value: int) -> bool:
        """
        Push `value` to every enabled display.

        A display that fails repeatedly is disabled so a dead monitor cannot
        cost us hundreds of milliseconds on every single frame.
        """
        wrote_any = False
        limit = self.config.brightness_failure_limit

        for target in self.targets:
            if not target.enabled:
                continue
            try:
                self._sbc.set_brightness(int(value), display=target.index)
                target.failures = 0
                wrote_any = True
            except Exception as exc:
                target.failures += 1
                log.debug("Write failed for %s (%d/%d): %s",
                          target, target.failures, limit, exc)
                if target.failures >= limit:
                    target.enabled = False
                    log.warning(
                        "Disabling %s after %d consecutive failures. "
                        "Last error: %s", target, target.failures, exc)

        if not wrote_any and not self._warned_all_failed:
            if not any(t.enabled for t in self.targets):
                self._warned_all_failed = True
                log.error(
                    "All displays failed; brightness control is now inert. "
                    "Restart after checking your monitor's DDC/CI setting.")
        return wrote_any

    def describe(self) -> str:
        if not self.targets:
            return f"{self.name} (no displays)"
        return f"{self.name}: " + ", ".join(str(t) for t in self.targets)


def _unwrap(value):
    """sbc returns a list on modern versions and a bare int on older ones."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            if item is not None:
                return item
        return None
    return value


def list_displays() -> str:
    """Human-readable inventory, used by `--list-displays`."""
    try:
        import screen_brightness_control as sbc
    except ImportError:
        return ("screen-brightness-control is not installed.\n"
                "  pip install screen-brightness-control")

    try:
        infos = sbc.list_monitors_info()
    except Exception as exc:
        return f"Could not enumerate displays: {exc}"

    if not infos:
        return "No displays reported by screen-brightness-control."

    lines = ["Detected displays:"]
    for position, info in enumerate(infos):
        index = info.get("index", position)
        name = info.get("name") or info.get("model") or "unknown"
        method = SbcBackend._method_name(info.get("method"))
        try:
            current = _unwrap(sbc.get_brightness(display=index))
            status = f"{current}%" if current is not None else "unreadable"
        except Exception as exc:
            status = f"unreadable ({type(exc).__name__})"
        lines.append(
            f"  [{index}] {name}\n"
            f"        method     : {method}\n"
            f"        brightness : {status}\n"
            f"        model      : {info.get('model', '?')}\n"
            f"        serial     : {info.get('serial', '?')}"
        )
    lines.append("")
    lines.append("Use --display <index or name substring> to control just one.")
    return "\n".join(lines)


# ===========================================================================
# Controller
# ===========================================================================
class BrightnessController:
    """
    Owns the brightness value and gets it onto the hardware smoothly.

    Three separate stages, which is what keeps the motion smooth without
    making the video loop wait on the display:

      target   -- what the gesture asked for. Jumps freely.
      applied  -- chases `target`, rate-limited. This is the smooth value.
      hardware -- `applied` rounded to an integer, written on a worker thread
                  at most once every BRIGHTNESS_WRITE_INTERVAL seconds.
    """

    def __init__(self, config: Config):
        self.config = config
        self.backend: BrightnessBackend = self._build_backend(config)

        initial = self.backend.read()
        if initial is None:
            initial = 50.0
            log.warning(
                "Could not read current brightness; assuming %.0f%%", initial)
        else:
            log.info("Current brightness: %.0f%%", initial)

        self._target = float(initial)
        self._applied = float(initial)

        self._lock = threading.Lock()
        self._pending: Optional[float] = None
        self._pending_since: Optional[float] = None
        self._last_written: int = int(round(initial))
        self._stop = threading.Event()
        self._writes = 0

        self._thread = threading.Thread(
            target=self._worker, name="brightness-writer", daemon=True)
        self._thread.start()

    # -- construction -------------------------------------------------------
    @staticmethod
    def _build_backend(config: Config) -> BrightnessBackend:
        if config.dry_run:
            log.info("Dry run: brightness will be simulated, not applied")
            return SimulationBackend("--dry-run requested")

        backend = SbcBackend(config)
        if backend.available:
            return backend

        log.warning(
            "Falling back to simulation mode -- no display responded to "
            "brightness queries. The gesture system still works; nothing "
            "will actually change. Run with --list-displays for details.")
        return SimulationBackend("no controllable display found")

    # -- state --------------------------------------------------------------
    @property
    def target(self) -> float:
        return self._target

    @property
    def applied(self) -> float:
        return self._applied

    @property
    def percent(self) -> int:
        return int(round(self._applied))

    @property
    def available(self) -> bool:
        return not isinstance(self.backend, SimulationBackend)

    @property
    def write_count(self) -> int:
        return self._writes

    def describe(self) -> str:
        return self.backend.describe()

    # -- requests -----------------------------------------------------------
    def add(self, delta: float) -> None:
        """Nudge the target. A delta of 0.0 is a genuine no-op."""
        if delta == 0.0:
            return
        self.set_target(self._target + delta)

    def set_target(self, value: float) -> None:
        self._target = _clamp(
            float(value), self.config.min_brightness, self.config.max_brightness)

    def tick(self, dt: float) -> None:
        """
        Advance `applied` toward `target` and queue a hardware write.

        Must be called every frame, including frames with no hand, so an
        in-progress ramp finishes cleanly.
        """
        diff = self._target - self._applied

        if abs(diff) <= SNAP_EPSILON:
            self._applied = self._target
        else:
            tau = self.config.brightness_smoothing_tau
            alpha = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
            step = diff * alpha
            max_step = self.config.max_applied_rate * dt
            step = _clamp(step, -max_step, max_step)
            self._applied += step

        with self._lock:
            if self._pending is None or abs(self._pending - self._applied) > 1e-9:
                self._pending_since = time.monotonic()
            self._pending = self._applied

    # -- worker -------------------------------------------------------------
    def _worker(self) -> None:
        self._init_com()
        interval = max(0.01, self.config.brightness_write_interval)
        try:
            while not self._stop.is_set():
                # Sleeping first is what rate-limits the hardware; whatever
                # value arrives during the sleep is the one we write, so fast
                # gestures coalesce into a single write per interval.
                if self._stop.wait(interval):
                    break
                self._flush_once()
        except Exception:  # pragma: no cover - keep the thread from dying silently
            log.exception("Brightness writer thread crashed")
        finally:
            self._uninit_com()

    def _flush_once(self) -> None:
        with self._lock:
            value = self._pending
            since = self._pending_since

        if value is None:
            return

        wanted = int(round(_clamp(value, 0.0, 100.0)))
        if wanted == self._last_written:
            return

        gap = abs(value - self._last_written)
        settled = since is not None and (time.monotonic() - since) >= SETTLE_TIME

        # Skip writes too small to be worth the latency -- unless the value has
        # stopped moving, in which case write it so we land exactly on target.
        if gap < self.config.brightness_min_step and not settled:
            return

        if self.backend.write(wanted):
            self._last_written = wanted
            self._writes += 1

    @staticmethod
    def _init_com() -> None:
        """
        WMI needs COM initialised on the calling thread.

        Without this, every brightness write from this worker thread would
        fail on laptop panels with an obscure CoInitialize error.
        """
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            log.debug("pythoncom.CoInitialize unavailable", exc_info=True)

    @staticmethod
    def _uninit_com() -> None:
        try:
            import pythoncom
            pythoncom.CoUninitialize()
        except Exception:
            pass

    # -- teardown -----------------------------------------------------------
    def close(self) -> None:
        """Stop the worker and make one last synchronous write on the target."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

        final = int(round(_clamp(self._target, 0.0, 100.0)))
        if final != self._last_written:
            # The worker owns COM on its own thread; this call is from the main
            # thread, so initialise here too.
            self._init_com()
            try:
                if self.backend.write(final):
                    self._last_written = final
                    log.info("Final brightness set to %d%%", final)
            except Exception:
                log.debug("Final brightness write failed", exc_info=True)
            finally:
                self._uninit_com()

    def __enter__(self) -> "BrightnessController":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value
