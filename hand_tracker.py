"""
Hand landmark tracking, on either MediaPipe API.

Responsibilities of this module (and nothing else):

  * Run hand detection on a camera frame.
  * Convert MediaPipe's normalized landmarks into PIXEL coordinates.
  * Smooth the landmarks.
  * Derive the two scale-invariant quantities the gesture layer needs:
      - `hand_scale`          : a hand-size reference length, in pixels
      - `normalized_distance` : thumb-index gap divided by that reference

Two MediaPipe generations, one interface
----------------------------------------
MediaPipe 1.0 REMOVED the legacy `mp.solutions` API entirely -- only
`mp.tasks` survives -- while MediaPipe 0.10.x has `mp.solutions` and bundles
its model inside the wheel. Since both are in the wild and they need different
code, this module picks a backend at startup:

  * `_TasksBackend`  -- mp.tasks.vision.HandLandmarker. The current API.
    Needs an external `hand_landmarker.task` model file (~7.5 MB), which is
    downloaded once on first run and then cached in `models/`.
  * `_LegacyBackend` -- mp.solutions.hands. Model is bundled in the wheel, so
    nothing to download.

Legacy is preferred when available purely because it needs no download. Both
produce identical landmarks, so nothing downstream can tell which one ran.

Why pixel coordinates matter
----------------------------
MediaPipe returns x in [0, 1] relative to frame WIDTH and y in [0, 1]
relative to frame HEIGHT. On a 640x480 frame those two axes have different
scales, so computing sqrt(dx^2 + dy^2) directly on normalized values gives a
distance that is stretched vertically by 4/3. Multiplying back into pixels
first removes that distortion.

Why the distance is normalized
------------------------------
Raw pixel distance between thumb and index doubles when you halve your
distance to the camera. Dividing by a rigid hand-size reference (which scales
the same way) cancels that out, so the same physical pinch reads the same
value near or far from the lens, and for large or small hands.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

from config import Config
from filters import ScalarSmoother, create_landmark_filter

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MediaPipe hand landmark indices
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

NUM_LANDMARKS = 21

# Bones, used for drawing. Defined here rather than pulled from MediaPipe so
# the UI has no MediaPipe dependency.
HAND_CONNECTIONS = (
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP),
    (INDEX_DIP, INDEX_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    (MIDDLE_MCP, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP),
    (RING_DIP, RING_TIP),
    (RING_MCP, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (WRIST, PINKY_MCP),
)

# A hand smaller than this (in pixels) is almost certainly a false positive or
# so far away that the landmarks are meaningless. Raised to 25.0 px to eliminate
# tiny background noise / spurious detections during random movements.
MIN_USABLE_HAND_SCALE = 25.0

# Normalized frame margin: landmarks closer to the frame edge than this indicate
# a hand entering/exiting or cut off by the camera boundary.
FRAME_EDGE_MARGIN = 0.015

# Where the Tasks model is cached, and where to fetch it from.
def _bundle_base_dir() -> str:
    """
    Directory to resolve bundled resources against.

    A PyInstaller-built .exe unpacks its data to a temporary directory named
    in sys._MEIPASS, so the bundled model lives there rather than next to this
    source file. Off the frozen path, it is just this file's directory.
    """
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


DEFAULT_MODEL_DIR = os.path.join(_bundle_base_dir(), "models")
MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_MIN_BYTES = 1_000_000   # sanity check: a truncated download is not a model
DOWNLOAD_TIMEOUT = 60.0


@dataclass
class HandData:
    """
    One frame's worth of hand measurements.

    Constructible by hand, which is what makes the gesture state machine
    testable without a camera (see main.py --self-test).
    """

    detected: bool
    thumb_tip: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64))
    index_tip: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64))
    wrist: np.ndarray = field(
        default_factory=lambda: np.zeros(2, dtype=np.float64))
    hand_scale: float = 0.0           # reference length, pixels
    raw_distance: float = 0.0         # thumb-index gap, pixels
    normalized_distance: float = 0.0  # gap / hand_scale  (unitless)
    landmarks: Optional[np.ndarray] = None   # (21, 2) pixels, for drawing
    handedness: str = ""
    score: float = 0.0

    @property
    def midpoint(self) -> np.ndarray:
        """
        Midpoint of the thumb-index pair -- the point whose motion drives
        brightness. Using the midpoint rather than a single fingertip means a
        pinch that closes symmetrically produces no net movement.
        """
        return (self.thumb_tip + self.index_tip) * 0.5

    @staticmethod
    def none() -> "HandData":
        return HandData(detected=False)


# ===========================================================================
# Model file management (Tasks backend only)
# ===========================================================================
def resolve_model_path(config: Config) -> str:
    """
    Find the .task model, downloading it once if necessary.

    Raises RuntimeError with actionable advice if it cannot be obtained.
    """
    if config.model_path:
        path = os.path.abspath(os.path.expanduser(config.model_path))
        if not os.path.isfile(path):
            raise RuntimeError(
                f"Model file not found: {path}\n"
                "Fix the --model-path value, or drop the flag to use the "
                "auto-downloaded copy."
            )
        return path

    path = os.path.join(DEFAULT_MODEL_DIR, MODEL_FILENAME)
    if os.path.isfile(path) and os.path.getsize(path) >= MODEL_MIN_BYTES:
        return path

    if not config.auto_download_model:
        raise RuntimeError(
            f"Hand landmark model missing: {path}\n"
            "Automatic download is disabled (--no-download). Fetch it "
            f"manually from:\n  {MODEL_URL}\n"
            f"and save it to that path."
        )

    _download_model(path)
    return path


def _download_model(path: str) -> None:
    """Fetch the model to `path` via a temp file, so a failure leaves no stub."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)

    log.info("Downloading the hand landmark model (~7.5 MB, one time only)...")
    log.info("  from %s", MODEL_URL)
    log.info("  to   %s", path)

    handle = None
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=DOWNLOAD_TIMEOUT) as src:
            handle = tempfile.NamedTemporaryFile(
                dir=directory, suffix=".part", delete=False)
            with handle:
                shutil.copyfileobj(src, handle)
            temp_path = handle.name

        size = os.path.getsize(temp_path)
        if size < MODEL_MIN_BYTES:
            os.unlink(temp_path)
            raise RuntimeError(
                f"Downloaded model is only {size} bytes, which cannot be "
                "right. Check your connection or a proxy that may be "
                "returning an error page."
            )

        os.replace(temp_path, path)
        log.info("Model downloaded (%.1f MB)", size / 1e6)

    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
        if handle is not None and os.path.exists(handle.name):
            try:
                os.unlink(handle.name)
            except OSError:
                pass
        raise RuntimeError(
            f"Could not download the hand landmark model: {exc}\n"
            "Download it manually from:\n"
            f"  {MODEL_URL}\n"
            f"and save it as:\n  {path}\n"
            "Then run again (no network access is needed after that)."
        ) from exc


# ===========================================================================
# Detection backends
# ===========================================================================
# What a backend hands back: normalized (21, 2) landmarks, handedness label,
# and the classification score. None means "no usable hand this frame".
Detection = Optional[Tuple[np.ndarray, str, float]]


class _TasksBackend:
    """mp.tasks.vision.HandLandmarker -- the current MediaPipe API."""

    name = "mediapipe.tasks HandLandmarker"

    def __init__(self, config: Config, mp):
        self.config = config
        model_path = resolve_model_path(config)

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        vision = mp.tasks.vision
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.max_num_hands,
            min_hand_detection_confidence=config.detection_confidence,
            min_hand_presence_confidence=config.tracking_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp
        # detect_for_video demands strictly increasing timestamps, so we keep
        # our own monotonic clock rather than trusting wall time.
        self._timestamp_ms = 0

    def detect(self, rgb: np.ndarray, dt: float) -> Detection:
        self._timestamp_ms += max(1, int(round(dt * 1000.0)))

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)

        hands = getattr(result, "hand_landmarks", None)
        if not hands:
            return None

        handedness = getattr(result, "handedness", None) or []
        index = _most_confident(handedness, len(hands))

        points = np.array(
            [(lm.x, lm.y) for lm in hands[index]], dtype=np.float64)

        label, score = "", 0.0
        if index < len(handedness) and handedness[index]:
            category = handedness[index][0]
            label = str(getattr(category, "category_name", "") or "")
            score = float(getattr(category, "score", 0.0) or 0.0)
        return points, label, score

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover
            log.debug("Ignoring error while closing HandLandmarker",
                      exc_info=True)


class _LegacyBackend:
    """mp.solutions.hands -- MediaPipe 0.10.x. Model bundled, no download."""

    name = "mediapipe.solutions Hands"

    def __init__(self, config: Config, mp):
        self.config = config
        hands_module = mp.solutions.hands

        kwargs = dict(
            static_image_mode=False,
            max_num_hands=config.max_num_hands,
            min_detection_confidence=config.detection_confidence,
            min_tracking_confidence=config.tracking_confidence,
        )
        try:
            self._hands = hands_module.Hands(
                model_complexity=config.model_complexity, **kwargs)
        except TypeError:
            # Very old builds have no model_complexity parameter.
            log.warning(
                "MediaPipe build does not support model_complexity; "
                "falling back to its default model.")
            self._hands = hands_module.Hands(**kwargs)

    def detect(self, rgb: np.ndarray, dt: float) -> Detection:
        rgb.flags.writeable = False  # lets MediaPipe skip an internal copy
        result = self._hands.process(rgb)

        sets = getattr(result, "multi_hand_landmarks", None)
        if not sets:
            return None

        handedness = getattr(result, "multi_handedness", None) or []
        index = _most_confident(
            [h.classification for h in handedness], len(sets))

        points = np.array(
            [(lm.x, lm.y) for lm in sets[index].landmark], dtype=np.float64)

        label, score = "", 0.0
        if index < len(handedness):
            try:
                classification = handedness[index].classification[0]
                label = str(classification.label)
                score = float(classification.score)
            except (AttributeError, IndexError, ValueError):
                pass
        return points, label, score

    def close(self) -> None:
        try:
            self._hands.close()
        except Exception:  # pragma: no cover
            log.debug("Ignoring error while closing Hands", exc_info=True)


def _most_confident(categories, count: int) -> int:
    """With several hands in frame, take the most confident one."""
    if count <= 1 or not categories:
        return 0
    best_index, best_score = 0, -1.0
    for i in range(min(count, len(categories))):
        try:
            score = float(categories[i][0].score)
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
        if score > best_score:
            best_index, best_score = i, score
    return best_index


# ===========================================================================
# Tracker
# ===========================================================================
class HandTracker:
    """Stateful wrapper around whichever MediaPipe API is installed."""

    def __init__(self, config: Config):
        self.config = config
        self._backend = None
        self._landmark_filter = create_landmark_filter(config)
        self._scale_smoother = ScalarSmoother(config.scale_smoothing_tau)
        self._distance_smoother = ScalarSmoother(config.distance_smoothing_tau)
        self._init_backend()

    # -- setup --------------------------------------------------------------
    def _init_backend(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - environment issue
            raise RuntimeError(
                "MediaPipe is not installed.\n"
                "  pip install mediapipe"
            ) from exc

        version = getattr(mp, "__version__", "unknown")
        has_legacy = hasattr(mp, "solutions") and hasattr(
            getattr(mp, "solutions"), "hands")
        has_tasks = hasattr(mp, "tasks")

        wanted = self.config.tracker_api
        if wanted == "legacy" and not has_legacy:
            raise RuntimeError(
                f"--tracker-api legacy was requested, but MediaPipe {version} "
                "has no mp.solutions.hands (it was removed in MediaPipe 1.0).\n"
                "Use --tracker-api tasks, or install mediapipe<1.0 on "
                "Python 3.9-3.12."
            )
        if wanted == "tasks" and not has_tasks:
            raise RuntimeError(
                f"--tracker-api tasks was requested, but MediaPipe {version} "
                "has no mp.tasks. Upgrade MediaPipe."
            )

        # Legacy first when auto-selecting: its model ships in the wheel, so
        # there is nothing to download and it works offline out of the box.
        if wanted == "legacy" or (wanted == "auto" and has_legacy):
            self._backend = _LegacyBackend(self.config, mp)
        elif has_tasks:
            self._backend = _TasksBackend(self.config, mp)
        else:  # pragma: no cover - a MediaPipe with neither API
            raise RuntimeError(
                f"MediaPipe {version} exposes neither mp.solutions.hands nor "
                "mp.tasks, so it cannot be used.\n"
                "  pip install --upgrade mediapipe"
            )

        log.info(
            "Hand tracking via %s (mediapipe %s, max_hands=%d, "
            "detection=%.2f, tracking=%.2f)",
            self._backend.name, version, self.config.max_num_hands,
            self.config.detection_confidence, self.config.tracking_confidence,
        )

    # -- per-frame ----------------------------------------------------------
    def process(self, frame_bgr: np.ndarray, dt: float) -> HandData:
        """
        Detect and measure the hand in `frame_bgr`.

        Returns HandData.none() when there is no usable hand, and resets the
        smoothing filters so a re-acquired hand never blends with stale
        positions from before it disappeared.
        """
        if self._backend is None:
            return HandData.none()

        height, width = frame_bgr.shape[:2]

        # Downscale for inference only. Landmarks come back normalized, so we
        # can map them straight onto the full-resolution frame afterwards.
        small = self._downscale(frame_bgr)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        try:
            detection = self._backend.detect(rgb, dt)
        except Exception:  # pragma: no cover - MediaPipe internal failure
            log.exception("Hand detection failed on this frame")
            self._on_hand_lost()
            return HandData.none()

        if detection is None:
            self._on_hand_lost()
            return HandData.none()

        normalized_points, handedness, score = detection

        if normalized_points.shape[0] != NUM_LANDMARKS:
            log.debug("Unexpected landmark count %d",
                      normalized_points.shape[0])
            self._on_hand_lost()
            return HandData.none()

        if not self._is_valid_hand(normalized_points, score):
            self._on_hand_lost()
            return HandData.none()

        # -> pixel space, correcting for the frame's aspect ratio.
        points = normalized_points * np.array([width, height],
                                              dtype=np.float64)
        points = self._landmark_filter.update(points, dt)

        # Hand-size reference. max() of two rigid palm spans keeps the value
        # usable when the palm is foreshortened: if the palm faces sideways
        # the wrist-to-middle span survives, and if the hand points at the
        # camera the knuckle span survives.
        span_length = float(np.linalg.norm(points[MIDDLE_MCP] - points[WRIST]))
        span_width = float(np.linalg.norm(points[PINKY_MCP] - points[INDEX_MCP]))
        raw_scale = max(span_length, span_width)

        if raw_scale < MIN_USABLE_HAND_SCALE:
            # Too small/degenerate to normalize against; dividing by it would
            # produce wild numbers.
            self._on_hand_lost()
            return HandData.none()

        hand_scale = self._scale_smoother.update(raw_scale, dt)
        hand_scale = max(hand_scale, MIN_USABLE_HAND_SCALE)

        thumb_tip = points[THUMB_TIP]
        index_tip = points[INDEX_TIP]
        raw_distance = float(np.linalg.norm(thumb_tip - index_tip))
        normalized = self._distance_smoother.update(
            raw_distance / hand_scale, dt)

        # MediaPipe assumes a non-mirrored image. We feed it a mirrored frame
        # for a natural preview, so flip the label back to reality.
        if self.config.mirror_view:
            handedness = {"Left": "Right", "Right": "Left"}.get(
                handedness, handedness)

        return HandData(
            detected=True,
            thumb_tip=thumb_tip.copy(),
            index_tip=index_tip.copy(),
            wrist=points[WRIST].copy(),
            hand_scale=hand_scale,
            raw_distance=raw_distance,
            normalized_distance=float(normalized),
            landmarks=points.copy(),
            handedness=handedness,
            score=score,
        )

    # -- internals ----------------------------------------------------------
    def _is_valid_hand(self, normalized_points: np.ndarray, score: float) -> bool:
        """
        Validate that all five fingers / the hand are properly shown in camera:
          * MediaPipe confidence score must meet the configured detection threshold.
          * Wrist and all 5 fingertips (thumb, index, middle, ring, pinky) must
            be cleanly within the camera frame view (not clipped at borders).
            This eliminates buggy edge detections during random hand movements.
        """
        if score > 0.0 and score < self.config.detection_confidence:
            return False

        # Key landmarks that define complete hand presence in camera
        key_landmarks = (WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
        margin = FRAME_EDGE_MARGIN

        for idx in key_landmarks:
            x, y = normalized_points[idx]
            if x < margin or x > (1.0 - margin) or y < margin or y > (1.0 - margin):
                return False

        return True

    def _downscale(self, frame_bgr: np.ndarray) -> np.ndarray:
        width = frame_bgr.shape[1]
        target = self.config.process_width
        if target >= width:
            return frame_bgr
        scale = target / float(width)
        new_size = (target, max(1, int(round(frame_bgr.shape[0] * scale))))
        return cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_AREA)

    def _on_hand_lost(self) -> None:
        self._landmark_filter.reset()
        self._scale_smoother.reset()
        self._distance_smoother.reset()

    def describe(self) -> str:
        return self._backend.name if self._backend else "no backend"

    # -- teardown -----------------------------------------------------------
    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
