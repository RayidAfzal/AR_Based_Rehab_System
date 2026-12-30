"""
assist_planner.py - decides WHEN and WHICH channel to energise.

Inputs each frame: hand position, target position (both in the same isotropic
units, e.g. pixels / screen height, as the user sees the mirrored display) and
an `intent` flag.

Two modes (PlannerConfig.mode):

  "immediate"  (relay prototype, no EMG / no stimulator yet)
      Tracked hand and target, intent present, hand OUTSIDE the dead zone
      -> the channel for the dominant direction towards the target is wanted
      right now (no waiting for a stall). Inside the dead zone ("reached"),
      tracking lost, or no intent -> nothing wanted. Only ONE channel is ever
      wanted, so opposite directions can never be requested together.

  "stall"      (original "assist as needed" behaviour)
      As above, but additionally the hand must have STALLED (not closer by
      `progress_eps` over `stall_s`), pulses are `pulse_s` long with `rest_s`
      between, and at most `max_pulses_per_target` pulses per target.

In both modes StimController enforces the hard limits again.
Which physical channel moves the arm which way depends on pad placement; that is
the `channel_map` below and must be checked on the bench/with the physio.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

Point = Tuple[float, float]


@dataclass
class PlannerConfig:
    dead_zone: float = 0.06          # target counts as reached inside this distance
    stall_s: float = 1.0             # window used to judge "no progress"        (stall mode)
    progress_eps: float = 0.02       # distance that must be closed within stall_s (stall mode)
    pulse_s: float = 0.6             # how long one assist pulse lasts            (stall mode)
    rest_s: float = 1.0              # pause after a pulse before judging again   (stall mode)
    max_pulses_per_target: int = 4   #                                            (stall mode)
    target_jump: float = 0.08        # target moved more than this = new target
    axis_hysteresis: float = 1.25    # other axis must beat current one by this factor
    # direction -> channel name. "+x" = target is to the right of the hand on screen,
    # "+y" = target is below the hand. Leave a direction out if no channel does it
    # (a 2-channel setup normally maps only two entries).
    channel_map: Dict[str, str] = field(default_factory=lambda: {
        "+x": "right", "-x": "left", "+y": "down", "-y": "up"})
    mode: str = "stall"              # "stall" | "immediate" (last field: keeps positional args of v4 valid)


class AssistPlanner:
    def __init__(self, config: Optional[PlannerConfig] = None):
        self.cfg = config or PlannerConfig()
        if self.cfg.mode not in ("stall", "immediate"):
            raise ValueError(f"unknown planner mode '{self.cfg.mode}'")
        self.reset()

    def reset(self) -> None:
        self.target: Optional[Point] = None
        self.hist: Deque[Tuple[float, float]] = deque()   # (t, distance)
        self.pulses = 0
        self.current: Optional[str] = None
        self.pulse_until = 0.0
        self.rest_until = 0.0
        self.last_axis: Optional[str] = None
        self.last_reason = "idle"
        self.last_dist = 0.0

    # ---- helpers ------------------------------------------------------
    def _end_pulse(self, t: float) -> None:
        if self.current is not None:
            self.current = None
            self.rest_until = t + self.cfg.rest_s
        self.hist.clear()

    def _cancel(self) -> None:
        self.current = None
        self.hist.clear()

    def _choose_channel(self, dx: float, dy: float) -> Optional[str]:
        cm = self.cfg.channel_map
        x_ch = cm.get("+x" if dx > 0 else "-x")
        y_ch = cm.get("+y" if dy > 0 else "-y")
        # ignore a direction whose remaining distance is tiny
        floor = self.cfg.dead_zone / 2
        x_ok = x_ch is not None and abs(dx) >= floor
        y_ok = y_ch is not None and abs(dy) >= floor
        if not x_ok and not y_ok:
            return None
        if x_ok and not y_ok:
            axis = "x"
        elif y_ok and not x_ok:
            axis = "y"
        else:
            h = self.cfg.axis_hysteresis
            if self.last_axis == "x":
                axis = "y" if abs(dy) > abs(dx) * h else "x"
            elif self.last_axis == "y":
                axis = "x" if abs(dx) > abs(dy) * h else "y"
            else:
                axis = "x" if abs(dx) >= abs(dy) else "y"
        self.last_axis = axis
        return x_ch if axis == "x" else y_ch

    # ---- main entry ---------------------------------------------------
    def update(self, t: float, hand: Optional[Point], target: Optional[Point],
               intent: bool = True) -> Optional[str]:
        """Returns the channel that should be energised right now, or None."""
        cfg = self.cfg
        if hand is None or target is None:
            self._cancel()
            self.last_axis = None
            self.last_reason = "tracking_lost"
            return None

        if self.target is None or math.dist(target, self.target) > cfg.target_jump:
            self.target = target
            self.pulses = 0
            self.rest_until = 0.0
            self.last_axis = None
            self._cancel()
        else:
            self.target = target

        dx, dy = target[0] - hand[0], target[1] - hand[1]
        dist = math.hypot(dx, dy)
        self.last_dist = dist

        if dist <= cfg.dead_zone:
            self._cancel()
            self.last_axis = None
            self.last_reason = "reached"
            return None
        if not intent:
            self._cancel()
            self.last_reason = "no_intent"
            return None

        if cfg.mode == "immediate":
            ch = self._choose_channel(dx, dy)
            if ch is None:
                self.last_reason = "no_channel"
                return None
            self.current = ch
            self.last_reason = "direct"
            return ch

        if self.current is not None:                 # holding a pulse
            if t < self.pulse_until:
                self.last_reason = "pulsing"
                return self.current
            self._end_pulse(t)
        # progress window: keep one sample at/before (now - stall_s) as the reference.
        # Samples are collected during the rest period too, but only AFTER the pulse
        # ended (the history is cleared then), so the pulse's own movement never counts.
        self.hist.append((t, dist))
        while len(self.hist) >= 2 and t - self.hist[1][0] >= cfg.stall_s:
            self.hist.popleft()
        if t < self.rest_until:
            self.last_reason = "resting"
            return None
        if t - self.hist[0][0] < cfg.stall_s:
            self.last_reason = "watching"
            return None
        if self.hist[0][1] - dist >= cfg.progress_eps:
            self.last_reason = "progressing"
            return None
        if self.pulses >= cfg.max_pulses_per_target:
            self.last_reason = "pulse_cap"
            return None

        ch = self._choose_channel(dx, dy)
        if ch is None:
            self.last_reason = "no_channel"
            return None
        self.current = ch
        self.pulse_until = t + cfg.pulse_s
        self.pulses += 1
        self.last_reason = "assist"
        return ch


class AssistRunner:
    """Glue: planner -> controller. Call step() once per frame."""

    def __init__(self, planner: AssistPlanner, controller):
        self.planner = planner
        self.ctrl = controller

    def step(self, t: float, hand: Optional[Point], target: Optional[Point],
             intent: bool = True) -> dict:
        want = self.planner.update(t, hand, target, intent)
        # break before make: everything that is not wanted goes off first
        for ch in self.ctrl.on_channels():
            if ch != want:
                self.ctrl.request(ch, False, now=t)
        ok, why = (True, "none")
        if want is not None:
            ok, why = self.ctrl.request(want, True, now=t)
        mask = self.ctrl.tick(now=t)
        return {"want": want, "accepted": ok, "why": why, "mask": mask,
                "on": self.ctrl.on_channels(), "planner": self.planner.last_reason,
                "dist": self.planner.last_dist}
