"""
fes_output.py - safe output layer between the rehab software and the relay board.

The stimulator (a normal TENS/EMS unit) is left running at a fixed, hand-set
intensity. A relay in ONE pad lead per channel decides WHEN current reaches the
pad. This module is the only place that talks to the relays, and it enforces
hard limits no matter what the rest of the software asks for.

Nothing here sets stimulation intensity. Intensity, pad placement and the
maximum dial setting are set by hand by the physiotherapist/doctor.

Backends:
    SimBackend     - no hardware; emulates the device-side watchdog (use now)
    SerialBackend  - Arduino/ESP32 relay controller (see relay_controller.ino)
    GpioBackend    - Raspberry Pi GPIO driving a relay board directly

Usage:
    backend = SimBackend(n_channels=2)
    ctrl = StimController(backend, ["left", "right"])
    ctrl.arm()
    ctrl.request("right", True)     # -> (True, "ok") or (False, reason)
    ctrl.tick()                     # call every loop (~30-60 Hz)
    ctrl.estop()                    # latches everything off

v5 changes: `interlock_gap_s` (break-before-make between exclusive channels) and
repeated identical "blocked" events are logged once instead of every frame.
"""
from __future__ import annotations

import atexit
import csv
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple


# ----------------------------------------------------------------------
# Safety limits (conservative defaults - the physio/supervisor should review)
# ----------------------------------------------------------------------
@dataclass
class SafetyLimits:
    max_pulse_s: float = 1.5          # longest continuous "on" for one channel
    min_rest_s: float = 1.0           # minimum "off" before the same channel can fire again
    max_session_on_s: float = 120.0   # total energised time per session (all channels)
    window_s: float = 30.0            # sliding window for the duty-cycle limit
    max_duty_in_window: float = 0.40  # max fraction of window_s that stimulation may be on
    max_simultaneous: int = 1         # channels allowed on at once
    # channels that must never be on together (e.g. antagonist muscles)
    exclusive_groups: Tuple[Tuple[str, ...], ...] = ()
    # after one channel of an exclusive group switches off, its partners must wait this long
    interlock_gap_s: float = 0.15


# ----------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------
class Backend:
    """write(mask): bit i set = relay i closed = channel i energised."""

    def write(self, mask: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        try:
            self.write(0)
        except Exception:
            pass


class SimBackend(Backend):
    """Hardware-free backend. Emulates the device watchdog: if no write arrives
    for `watchdog_s`, the effective output is all-off (as the firmware does)."""

    def __init__(self, n_channels: int, watchdog_s: float = 0.3,
                 clock: Callable[[], float] = time.monotonic):
        self.n = n_channels
        self.watchdog_s = watchdog_s
        self.clock = clock
        self.mask = 0
        self.last_write = clock()
        self.history: List[Tuple[float, int]] = []   # (time, mask) on change

    def write(self, mask: int) -> None:
        now = self.clock()
        self.last_write = now
        if mask != self.mask:
            self.mask = mask
            self.history.append((now, mask))

    def effective_mask(self, now: Optional[float] = None) -> int:
        now = self.clock() if now is None else now
        return 0 if (now - self.last_write) > self.watchdog_s else self.mask


class SerialBackend(Backend):
    """Arduino/ESP32 relay controller. Protocol: 'M<hex mask>\\n', sent every
    tick as a heartbeat. The firmware turns everything off if the heartbeat stops."""

    def __init__(self, port: str, baud: int = 115200):
        import serial  # pip install pyserial
        self.ser = serial.Serial(port, baud, timeout=0.01)
        time.sleep(2.0)  # Arduino-style boards reset when the port opens
        atexit.register(self.close)

    def write(self, mask: int) -> None:
        self.ser.write(f"M{mask:X}\n".encode("ascii"))

    def close(self) -> None:
        try:
            self.ser.write(b"M0\n")
            self.ser.close()
        except Exception:
            pass


class GpioBackend(Backend):
    """Raspberry Pi GPIO -> relay board. Most cheap relay boards are active-LOW.
    NOTE: unlike the serial firmware there is no device-side watchdog here; use
    the normally-open contacts and the hardware kill switch (see notes)."""

    def __init__(self, pins: List[int], active_low: bool = True):
        from gpiozero import OutputDevice  # Raspberry Pi only
        self.devs = [OutputDevice(p, active_high=not active_low, initial_value=False)
                     for p in pins]
        atexit.register(self.close)

    def write(self, mask: int) -> None:
        for i, d in enumerate(self.devs):
            d.on() if (mask >> i) & 1 else d.off()

    def close(self) -> None:
        for d in self.devs:
            try:
                d.off()
                d.close()
            except Exception:
                pass


def make_backend(kind: str, n_channels: int, port: str = "", pins: Optional[List[int]] = None,
                 active_low: bool = True) -> Backend:
    kind = kind.lower()
    if kind == "sim":
        return SimBackend(n_channels)
    if kind == "serial":
        return SerialBackend(port)
    if kind == "gpio":
        return GpioBackend(pins or [], active_low=active_low)
    raise ValueError(f"unknown backend '{kind}' (sim | serial | gpio)")


# ----------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------
class StimController:
    DISARMED, ARMED, ESTOP = "DISARMED", "ARMED", "ESTOP"

    def __init__(self, backend: Backend, channels: List[str],
                 limits: Optional[SafetyLimits] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.backend = backend
        self.channels = list(channels)
        self.index = {c: i for i, c in enumerate(self.channels)}
        self.limits = limits or SafetyLimits()
        self.clock = clock
        self.state = self.DISARMED
        self.on_since: Dict[str, float] = {}
        self.last_off: Dict[str, float] = {}
        self.intervals: Deque[Tuple[float, float]] = deque()   # finished (start, end)
        self.session_on_s = 0.0
        self.events: List[dict] = []
        self._last_blocked: Optional[Tuple[str, str]] = None
        self.backend.write(0)

    # ---- state -------------------------------------------------------
    def arm(self) -> bool:
        """Explicit operator action. Refused while an e-stop is latched."""
        if self.state == self.ESTOP:
            return False
        self.state = self.ARMED
        self._log("-", "arm", "ok")
        return True

    def disarm(self) -> None:
        self._all_off("disarm")
        self.state = self.DISARMED
        self._log("-", "disarm", "ok")

    def estop(self, reason: str = "estop") -> None:
        self._all_off(reason)
        self.backend.write(0)
        self.state = self.ESTOP
        self._log("-", "estop", reason)

    def reset(self) -> None:
        """Clears a latched e-stop. Leaves the controller DISARMED."""
        if self.state == self.ESTOP:
            self.state = self.DISARMED
            self._log("-", "reset", "ok")

    def new_session(self) -> None:
        self._all_off("new_session")
        self.session_on_s = 0.0
        self.intervals.clear()
        self.last_off.clear()

    def close(self) -> None:
        self._all_off("close")
        self.backend.close()

    # ---- queries -----------------------------------------------------
    def on_channels(self) -> List[str]:
        return list(self.on_since)

    def mask(self) -> int:
        m = 0
        for c in self.on_since:
            m |= 1 << self.index[c]
        return m

    def _window_on_s(self, now: float) -> float:
        lo = now - self.limits.window_s
        while self.intervals and self.intervals[0][1] < lo:
            self.intervals.popleft()
        total = sum(min(e, now) - max(s, lo) for s, e in self.intervals)
        total += sum(now - max(s, lo) for s in self.on_since.values())
        return total

    # ---- commands ----------------------------------------------------
    def request(self, channel: str, on: bool = True,
                now: Optional[float] = None) -> Tuple[bool, str]:
        if channel not in self.index:
            raise ValueError(f"unknown channel '{channel}'")
        now = self.clock() if now is None else now

        if not on:                                   # turning OFF is always allowed
            if channel in self.on_since:
                self._off(channel, "released", now)
                self.backend.write(self.mask())
            return True, "ok"

        if self.state != self.ARMED:
            return self._blocked(channel, "estop" if self.state == self.ESTOP else "disarmed")
        if channel in self.on_since:
            return True, "already_on"
        if now - self.last_off.get(channel, -1e9) < self.limits.min_rest_s:
            return self._blocked(channel, "resting")
        for group in self.limits.exclusive_groups:
            if channel in group:
                for other in group:
                    if other != channel and other in self.on_since:
                        return self._blocked(channel, f"interlock:{other}")
        for group in self.limits.exclusive_groups:
            if channel in group:
                for other in group:
                    if other != channel and \
                            now - self.last_off.get(other, -1e9) < self.limits.interlock_gap_s:
                        return self._blocked(channel, f"interlock_gap:{other}")
        if len(self.on_since) >= self.limits.max_simultaneous:
            return self._blocked(channel, "max_simultaneous")
        if self.session_on_s >= self.limits.max_session_on_s:
            return self._blocked(channel, "session_budget")
        if self._window_on_s(now) >= self.limits.max_duty_in_window * self.limits.window_s:
            return self._blocked(channel, "duty_limit")

        self.on_since[channel] = now
        self._log(channel, "on", "ok", now)
        self.backend.write(self.mask())
        return True, "ok"

    def tick(self, now: Optional[float] = None) -> int:
        """Call every loop. Enforces the on-time limits and sends the heartbeat."""
        now = self.clock() if now is None else now
        for ch in list(self.on_since):
            held = now - self.on_since[ch]
            if held >= self.limits.max_pulse_s:
                self._off(ch, "max_pulse", now)
            elif self.session_on_s + held >= self.limits.max_session_on_s:
                self._off(ch, "session_budget", now)
        m = self.mask()
        self.backend.write(m)
        return m

    # ---- internals ---------------------------------------------------
    def _off(self, ch: str, reason: str, now: float) -> None:
        start = self.on_since.pop(ch)
        self.session_on_s += now - start
        self.intervals.append((start, now))
        self.last_off[ch] = now
        self._log(ch, "off", reason, now)

    def _all_off(self, reason: str) -> None:
        now = self.clock()
        for ch in list(self.on_since):
            self._off(ch, reason, now)
        self.backend.write(0)

    def _blocked(self, ch: str, reason: str) -> Tuple[bool, str]:
        # a request that is refused every frame is logged once until something else happens
        if self._last_blocked != (ch, reason):
            self._log(ch, "blocked", reason)
            self._last_blocked = (ch, reason)
        return False, reason

    def _log(self, ch: str, action: str, reason: str, now: Optional[float] = None) -> None:
        if action != "blocked":
            self._last_blocked = None
        self.events.append({"t": round(self.clock() if now is None else now, 4),
                            "channel": ch, "action": action, "reason": reason})

    def save_events(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["t", "channel", "action", "reason"])
            w.writeheader()
            w.writerows(self.events)
