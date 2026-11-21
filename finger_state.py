"""
Finger state detection utilities.

Determines which fingers are extended or folded based on MediaPipe hand
landmarks.  Used by the gesture manager to classify hand poses (e.g.
middle-finger-up, peace sign, fist) without coupling pose logic into
the tracker itself.

All decisions are based on distance-from-wrist, which is orientation
independent: an extended finger's tip is farther from the wrist than its
PIP joint, while a curled finger's tip folds back and comes closer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from hand_tracker import (
    HandData,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)

# Margin: tip must be this factor farther from wrist than PIP to count as
# "extended".  A value of 1.0 would be exactly even; 1.05 adds a small
# buffer against noise.
_EXTEND_MARGIN = 1.05

# For the thumb, extension is measured differently: the thumb tip must be
# farther from the thumb CMC than the thumb IP joint.
_THUMB_EXTEND_MARGIN = 1.05


@dataclass
class FingerStates:
    """Boolean state of each finger: True = extended, False = folded."""

    thumb: bool = False
    index: bool = False
    middle: bool = False
    ring: bool = False
    pinky: bool = False

    @property
    def count_extended(self) -> int:
        return sum((self.thumb, self.index, self.middle, self.ring, self.pinky))

    @property
    def count_folded(self) -> int:
        return 5 - self.count_extended

    def matches(
        self,
        thumb: Optional[bool] = None,
        index: Optional[bool] = None,
        middle: Optional[bool] = None,
        ring: Optional[bool] = None,
        pinky: Optional[bool] = None,
    ) -> bool:
        """Check whether finger states match a pattern.  None = don't care."""
        if thumb is not None and self.thumb != thumb:
            return False
        if index is not None and self.index != index:
            return False
        if middle is not None and self.middle != middle:
            return False
        if ring is not None and self.ring != ring:
            return False
        if pinky is not None and self.pinky != pinky:
            return False
        return True


def detect_finger_states(hand: HandData) -> Optional[FingerStates]:
    """
    Classify each finger as extended or folded.

    Returns None if landmarks are unavailable (e.g. synthetic minimal hand
    data or no detection).
    """
    if not hand.detected or hand.landmarks is None:
        return None

    lm = hand.landmarks
    wrist = lm[WRIST]

    def _extended(tip_i: int, pip_i: int, margin: float = _EXTEND_MARGIN) -> bool:
        d_tip = float(np.linalg.norm(lm[tip_i] - wrist))
        d_pip = float(np.linalg.norm(lm[pip_i] - wrist))
        return d_tip > d_pip * margin

    # Thumb uses a different reference: distance from CMC rather than wrist,
    # because the thumb's range of motion is lateral, not radial from the wrist.
    def _thumb_extended() -> bool:
        cmc = lm[THUMB_CMC]
        d_tip = float(np.linalg.norm(lm[THUMB_TIP] - cmc))
        d_ip = float(np.linalg.norm(lm[THUMB_IP] - cmc))
        return d_tip > d_ip * _THUMB_EXTEND_MARGIN

    return FingerStates(
        thumb=_thumb_extended(),
        index=_extended(INDEX_TIP, INDEX_PIP),
        middle=_extended(MIDDLE_TIP, MIDDLE_PIP),
        ring=_extended(RING_TIP, RING_PIP),
        pinky=_extended(PINKY_TIP, PINKY_PIP),
    )


def detect_five_finger_gather(
    hand: HandData,
    start_threshold: float = 0.28,
    release_threshold: float = 0.38,
    currently_latched: bool = False,
) -> tuple[bool, float, Optional[np.ndarray]]:
    """
    Detect whether all five fingertips are clustered/pinched together.

    Calculates the spread of all 5 fingertips around their centroid,
    normalized by hand_scale.

    Returns:
      (is_gathered, normalized_spread, centroid)
    """
    if not hand.detected or hand.landmarks is None or hand.hand_scale <= 0.0:
        return False, 1.0, None

    lm = hand.landmarks
    tips = np.array(
        [
            lm[THUMB_TIP],
            lm[INDEX_TIP],
            lm[MIDDLE_TIP],
            lm[RING_TIP],
            lm[PINKY_TIP],
        ],
        dtype=np.float64,
    )

    centroid = np.mean(tips, axis=0)
    max_dist = float(np.max(np.linalg.norm(tips - centroid, axis=1)))
    normalized_spread = max_dist / hand.hand_scale

    # Two-threshold hysteresis
    threshold = release_threshold if currently_latched else start_threshold
    is_gathered = normalized_spread < threshold

    return is_gathered, normalized_spread, centroid

