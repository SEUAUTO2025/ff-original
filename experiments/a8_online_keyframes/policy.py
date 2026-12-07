"""Causal, budget-matched placement of persistent LingBot keyframes."""

import math


PREFIX = 8
# A ninth write is legal on arrival 36 (zero-based frame 35).
FIRST_WINDOW_START = 4 * (PREFIX + 1) - 1


class OnlineKeyframes:
    """Allocate one persistent write per completed window after initialization.

    Frames arrive in zero-based order. A content policy may spend the current
    window's write early; otherwise all policies write on its final frame.
    Stopping a video does not grant a final write. Each complete window therefore
    has the same write budget, while an interrupted window can differ by one.
    """

    def __init__(
        self,
        arm,
        *,
        cap=320,
        window=8,
        flow_alpha=0.1,
        flow_beta=0.15,
        outside_alpha=0.0,
        outside_beta=0.1,
        geometry_threshold=0.2,
        geometry_patience=2,
    ):
        if arm not in ("fixed", "flow", "geometry"):
            raise ValueError("arm must be fixed, flow, or geometry")
        if type(cap) is not int or cap < PREFIX:
            raise ValueError("cap must accommodate the eight initialization frames")
        if type(window) is not int or window < 4:
            raise ValueError("window must be an integer of at least four frames")
        if type(geometry_patience) is not int or geometry_patience < 1:
            raise ValueError("geometry_patience must be a positive integer")
        if not 0 <= geometry_threshold <= 1:
            raise ValueError("geometry_threshold must be in [0, 1]")
        thresholds = (flow_alpha, flow_beta, outside_alpha, outside_beta)
        if any(not math.isfinite(value) or value < 0 for value in thresholds):
            raise ValueError("flow thresholds must be finite and nonnegative")
        self.arm = arm
        self.cap = cap
        self.window = window
        self.flow_alpha = flow_alpha
        self.flow_beta = flow_beta
        self.outside_alpha = outside_alpha
        self.outside_beta = outside_beta
        self.geometry_threshold = geometry_threshold
        self.geometry_patience = geometry_patience
        self.writes = 0
        self.reason = None
        self._next_frame = 0
        self._last_write = -1
        self._last_window_written = -1
        self._flow_sum = 0.0
        self._outside_sum = 0.0
        self._unsupported_streak = 0

    def _record_write(self, frame_id, reason):
        self.reason = reason
        self.writes += 1
        self._last_write = frame_id
        self._flow_sum = 0.0
        self._outside_sum = 0.0
        self._unsupported_streak = 0
        return True

    def _content_trigger(self, frame_id, flow_p95, outside_fraction, unsupported_fraction):
        if self.arm == "flow":
            self._flow_sum = 0.5 * self._flow_sum + (flow_p95 or 0.0)
            self._outside_sum = 0.5 * self._outside_sum + (outside_fraction or 0.0)
            decay = 0.9 ** (frame_id - self._last_write - 1)
            return (
                flow_p95 is not None
                and self._flow_sum > self.flow_alpha + self.flow_beta * decay
            ) or (
                outside_fraction is not None
                and self._outside_sum > self.outside_alpha + self.outside_beta * decay
            )
        if self.arm == "geometry":
            if unsupported_fraction is not None and unsupported_fraction >= self.geometry_threshold:
                self._unsupported_streak += 1
            else:
                self._unsupported_streak = 0
            return self._unsupported_streak >= self.geometry_patience
        return False

    def needs_signal(self, frame_id):
        """Whether this arrival can supply evidence for a future or current write.

        Evidence can accrue between eligible frames. Final frames of unspent
        windows are unconditional writes and immediately reset the evidence.
        """
        if frame_id != self._next_frame:
            raise ValueError(f"expected frame {self._next_frame}, got {frame_id}")
        if self.arm == "fixed" or frame_id < PREFIX or self.writes >= self.cap:
            return False
        if frame_id < FIRST_WINDOW_START:
            return True
        index, offset = divmod(frame_id - FIRST_WINDOW_START, self.window)
        return index == self._last_window_written or offset != self.window - 1

    def step(self, frame_id, *, flow_p95=None, outside_fraction=None, unsupported_fraction=None):
        """Process one input and return whether to commit its original model state.

        flow_p95 is the 95th percentile of the norm of displacement normalized
        per image axis. outside_fraction measures backward warps outside the
        preceding image. unsupported_fraction measures currently unsupported
        area. Missing observations add no flow evidence and break the geometry
        streak. Set them to None if tracking cannot provide valid geometry.
        """
        if type(frame_id) is not int or frame_id != self._next_frame:
            raise ValueError(f"expected integer frame {self._next_frame}, got {frame_id}")
        for fraction in (outside_fraction, unsupported_fraction):
            if fraction is not None and not 0 <= fraction <= 1:
                raise ValueError("area fractions must be in [0, 1]")
        if flow_p95 is not None and (not math.isfinite(flow_p95) or flow_p95 < 0):
            raise ValueError("flow_p95 must be finite and nonnegative")

        self._next_frame += 1
        if frame_id < PREFIX:
            return self._record_write(frame_id, "initialization")
        if self.writes >= self.cap:
            self.reason = "cap_reached"
            return False

        trigger = self._content_trigger(frame_id, flow_p95, outside_fraction, unsupported_fraction)
        self.reason = "budget_wait"
        if frame_id < FIRST_WINDOW_START:
            return False
        index, offset = divmod(frame_id - FIRST_WINDOW_START, self.window)
        if index == self._last_window_written:
            return False
        at_window_end = offset == self.window - 1
        if not (trigger or at_window_end):
            self.reason = "waiting_for_signal"
            return False
        self._last_window_written = index
        return self._record_write(frame_id, "window_end" if at_window_end else self.arm)
