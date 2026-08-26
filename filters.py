"""
Signal filtering utilities.

Webcam hand landmarks are noisy. Naive heavy smoothing kills responsiveness,
so the default here is a One Euro Filter: it smooths hard when the hand is
nearly still (where jitter is visible and latency is not) and backs off when
the hand moves fast (where latency is visible and jitter is not).

Reference: Casiez, Roussel & Vogel, "1e Filter: A Simple Speed-based Low-pass
Filter for Noisy Input in Interactive Systems", CHI 2012.

Everything here is dt-aware: the filters take the real elapsed time between
frames, so behaviour does not change when the frame rate does.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "ExponentialSmoother",
    "ScalarSmoother",
    "OneEuroFilter",
    "VectorOneEuroFilter",
    "LandmarkFilter",
    "create_landmark_filter",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _alpha_from_tau(dt: float, tau: float) -> float:
    """
    Smoothing coefficient for a first-order low-pass with time constant `tau`.

    Frame-rate independent: at dt == tau the filter has moved ~63% of the way
    to the new value, whatever the FPS happens to be.
    """
    if tau <= 0.0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _alpha_from_cutoff(dt: float, cutoff: float) -> float:
    """Smoothing coefficient for a low-pass with the given cutoff in Hz."""
    if cutoff <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


# ---------------------------------------------------------------------------
# Simple smoothers
# ---------------------------------------------------------------------------
class ExponentialSmoother:
    """Time-constant based exponential smoother for numpy arrays or scalars."""

    def __init__(self, tau: float):
        self.tau = float(tau)
        self._value = None

    def reset(self) -> None:
        self._value = None

    @property
    def value(self):
        return self._value

    @property
    def initialised(self) -> bool:
        return self._value is not None

    def update(self, sample, dt: float):
        sample = np.asarray(sample, dtype=np.float64)
        if self._value is None:
            # copy() so callers cannot mutate our internal state from outside.
            self._value = sample.copy()
            return self._value
        a = _alpha_from_tau(dt, self.tau)
        self._value = self._value + a * (sample - self._value)
        return self._value


class ScalarSmoother:
    """Same as ExponentialSmoother but for plain floats (no numpy overhead)."""

    def __init__(self, tau: float):
        self.tau = float(tau)
        self._value: float | None = None

    def reset(self) -> None:
        self._value = None

    @property
    def value(self) -> float | None:
        return self._value

    @property
    def initialised(self) -> bool:
        return self._value is not None

    def update(self, sample: float, dt: float) -> float:
        sample = float(sample)
        if self._value is None:
            self._value = sample
            return self._value
        a = _alpha_from_tau(dt, self.tau)
        self._value += a * (sample - self._value)
        return self._value


# ---------------------------------------------------------------------------
# One Euro Filter
# ---------------------------------------------------------------------------
class VectorOneEuroFilter:
    """
    One Euro Filter over an array of values, filtered element-wise.

    Used to filter all 21 hand landmarks (x, y) in a single vectorized pass,
    which is far cheaper than 42 individual scalar filters per frame.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def update(self, x, dt: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)

        # Shape change (e.g. a different landmark count) invalidates history.
        if self._x_prev is not None and self._x_prev.shape != x.shape:
            self.reset()

        if self._x_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return self._x_prev

        if dt <= 0.0:
            return self._x_prev

        # 1. Low-pass the derivative.
        dx = (x - self._x_prev) / dt
        a_d = _alpha_from_cutoff(dt, self.d_cutoff)
        dx_hat = self._dx_prev + a_d * (dx - self._dx_prev)

        # 2. Raise the cutoff in proportion to speed -> less lag when moving.
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        # Vectorized _alpha_from_cutoff; cutoff is strictly positive because
        # min_cutoff > 0 and beta * |dx| >= 0.
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
        a = 1.0 / (1.0 + tau / dt)

        x_hat = self._x_prev + a * (x - self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class OneEuroFilter(VectorOneEuroFilter):
    """Scalar convenience wrapper around VectorOneEuroFilter."""

    def update(self, x: float, dt: float) -> float:  # type: ignore[override]
        return float(super().update(np.array([float(x)]), dt)[0])


# ---------------------------------------------------------------------------
# Landmark filter facade
# ---------------------------------------------------------------------------
class LandmarkFilter:
    """
    Filters a full (N, 2) array of landmark coordinates.

    Wraps whichever backend the config selected so the rest of the program
    does not care which one is in use. `reset()` is called whenever the hand
    is lost, so a re-acquired hand never blends with stale positions.
    """

    def __init__(self, mode: str, **kwargs):
        self.mode = mode
        if mode == "oneeuro":
            self._impl = VectorOneEuroFilter(
                min_cutoff=kwargs.get("min_cutoff", 1.0),
                beta=kwargs.get("beta", 0.0),
                d_cutoff=kwargs.get("d_cutoff", 1.0),
            )
        elif mode == "ema":
            self._impl = _EmaArrayFilter(kwargs.get("alpha", 0.5))
        elif mode == "none":
            self._impl = None
        else:
            raise ValueError(f"Unknown filter type: {mode!r}")

    def reset(self) -> None:
        if self._impl is not None:
            self._impl.reset()

    def update(self, points, dt: float) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if self._impl is None:
            return points
        return self._impl.update(points, dt)


class _EmaArrayFilter:
    """Fixed-alpha EMA. Simple, but its behaviour varies with frame rate."""

    def __init__(self, alpha: float):
        self.alpha = float(np.clip(alpha, 1e-3, 1.0))
        self._value: np.ndarray | None = None

    def reset(self) -> None:
        self._value = None

    def update(self, x: np.ndarray, dt: float) -> np.ndarray:
        if self._value is not None and self._value.shape != x.shape:
            self.reset()
        if self._value is None:
            self._value = x.copy()
            return self._value
        self._value = self._value + self.alpha * (x - self._value)
        return self._value


def create_landmark_filter(config) -> LandmarkFilter:
    """Build the landmark filter described by a Config instance."""
    return LandmarkFilter(
        config.filter_type,
        min_cutoff=config.one_euro_min_cutoff,
        beta=config.one_euro_beta,
        d_cutoff=config.one_euro_d_cutoff,
        alpha=config.smoothing_factor,
    )
