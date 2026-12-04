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
        if d_tip <= d_ip * _THUMB_EXTEND_MARGIN:
            return False

        # On real MediaPipe hands (where MCP joints are distinct from wrist),
        # check whether the thumb tip is tucked across the palm/knuckles
        # (common in pointing and closed-fist poses even when IP isn't sharply bent).
        if hand.hand_scale > 0.0 and float(np.linalg.norm(lm[PINKY_MCP] - lm[INDEX_MCP])) > 1e-3:
            d_tip_pinky = float(np.linalg.norm(lm[THUMB_TIP] - lm[PINKY_MCP]))
            d_mcp_pinky = float(np.linalg.norm(lm[THUMB_MCP] - lm[PINKY_MCP]))
            if d_tip_pinky <= d_mcp_pinky * 1.05:
                return False
            d_tip_mid_mcp = float(np.linalg.norm(lm[THUMB_TIP] - lm[MIDDLE_MCP]))
            if d_tip_mid_mcp < 0.50 * hand.hand_scale:
                return False
            d_tip_idx_pip = float(np.linalg.norm(lm[THUMB_TIP] - lm[INDEX_PIP]))
            if d_tip_idx_pip < 0.45 * hand.hand_scale:
                return False

        return True

    return FingerStates(
        thumb=_thumb_extended(),
        index=_extended(INDEX_TIP, INDEX_PIP),
        middle=_extended(MIDDLE_TIP, MIDDLE_PIP),
        ring=_extended(RING_TIP, RING_PIP),
        pinky=_extended(PINKY_TIP, PINKY_PIP),
    )


def is_index_only_pose(hand: HandData) -> bool:
    """
    True when ONLY the index finger is extended (index UP; thumb, middle,
    ring, and pinky ALL folded/curled).
    """
    fs = detect_finger_states(hand)
    if fs is None:
        return False
    return bool(
        fs.index
        and not fs.thumb
        and not fs.middle
        and not fs.ring
        and not fs.pinky
    )


def is_closed_fist_pose(hand: HandData) -> bool:
    """
    True when all five fingers are closed, forming a fist.

    Rejects open hands, thumbs-up (thumb extended), and pointing poses.
    """
    fs = detect_finger_states(hand)
    if fs is None:
        return False
    if fs.thumb or fs.index or fs.middle or fs.ring or fs.pinky:
        return False

    lm = hand.landmarks
    if lm is None:
        return False

    # Confirm the four non-thumb fingertips are tucked at or below their PIPs
    wrist = lm[WRIST]
    for tip_i, pip_i in (
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ):
        d_tip = float(np.linalg.norm(lm[tip_i] - wrist))
        d_pip = float(np.linalg.norm(lm[pip_i] - wrist))
        if d_tip > d_pip * 1.02:
            return False

    return True


def is_open_hand_pose(hand: HandData) -> bool:
    """
    True when the hand is opened (index, middle, ring, and pinky extended).
    """
    fs = detect_finger_states(hand)
    if fs is None:
        return False
    return bool(fs.index and fs.middle and fs.ring and fs.pinky)


def get_fist_center(hand: HandData) -> Optional[np.ndarray]:
    """
    Return a rock-solid tracking point at the center of the palm/fist (pixels).

    Uses the rigid palm frame (wrist + four MCP knuckles) on real MediaPipe
    landmarks so finger micro-twitches do not introduce jitter. Falls back to
    wrist + PIPs for minimal synthetic hands.
    """
    if not hand.detected or hand.landmarks is None:
        return None
    lm = hand.landmarks
    if float(np.linalg.norm(lm[PINKY_MCP] - lm[INDEX_MCP])) > 1e-3:
        palm_pts = np.array(
            [
                lm[WRIST],
                lm[INDEX_MCP],
                lm[MIDDLE_MCP],
                lm[RING_MCP],
                lm[PINKY_MCP],
            ],
            dtype=np.float64,
        )
        return np.mean(palm_pts, axis=0)

    # Synthetic fallback: average wrist and PIP landmarks
    fallback_pts = np.array(
        [
            lm[WRIST],
            lm[INDEX_PIP],
            lm[MIDDLE_PIP],
            lm[RING_PIP],
            lm[PINKY_PIP],
        ],
        dtype=np.float64,
    )
    return np.mean(fallback_pts, axis=0)


def detect_five_finger_gather(
    hand: HandData,
    start_threshold: float = 0.28,
    release_threshold: float = 0.38,
    currently_latched: bool = False,
) -> tuple[bool, float, Optional[np.ndarray]]:
    """
    Detect whether all five fingertips are clustered/pinched together.

    Calculates the spread of all 5 fingertips around their centroid,
    normalized by hand_scale. Rejects a tight closed fist so curling into a
    fist does not trigger 5-finger gather.

    Returns:
      (is_gathered, normalized_spread, centroid)
    """
    if not hand.detected or hand.landmarks is None or hand.hand_scale <= 0.0:
        return False, 1.0, None

    # A closed fist curls all fingers into the palm; never confuse it with
    # a 5-finger pinch/gather.
    if is_closed_fist_pose(hand):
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

