"""
fes_game_hook.py - one object that plugs the relay assist into a game loop.

    fes = FesHook(WIDTH, HEIGHT)                  # once
    fes.handle_key(event.key)                     # for every KEYDOWN
    fes.step(hand_px, targets)                    # every frame; hand_px = (x, y) px or None
    fes.draw(win, hand_px)                        # every frame, after the game has drawn
    fes.close()                                   # at session end

Prototype behaviour (no EMG, no stimulator): intent is fixed True. When a target exists and the hand is
outside the dead zone, the relay for the direction towards the target is switched on immediately; it is
switched off when the hand reaches the target. Opposite directions are exclusive and StimController's
safety limits still apply (a long approach is therefore cut into pulses: on / "LIMIT" / rest / on ...).
Nothing moves physically; the relay LED/click (or a sim click) and the on-screen indicator show it.

Keys (operator):  A or F1 arm / disarm    E or F2 e-stop (latched)    F3 reset e-stop (stays DISARMED)
A and E match Finger Touch. Reset is F3 only, because R picks the red balloon in Balloon Rehab.

Settings (environment variables, so the game code does not change):
    FES_DIRS=2|4          2 = left/right only (default), 4 = left/right/up/down
    FES_BACKEND=sim|serial  default sim;  FES_PORT=COM5 for serial
    FES_DEADZONE_PX=55    "reached" radius in screen pixels
    FES_LOG_DIR=.         where fes_log_*.csv / fes_ctrl_*.csv are written

Nothing here arms automatically: the relay can only close after the operator presses A or F1.
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assist_planner import AssistPlanner, AssistRunner, PlannerConfig   # noqa: E402
from fes_output import SafetyLimits, StimController, make_backend       # noqa: E402

Point = Tuple[float, float]
Target = Tuple[object, Point]            # (stable key, (x_px, y_px))

DIR_ARROWS = {"left": "<", "right": ">", "up": "^", "down": "v"}


def _env(name, default):
    v = os.environ.get(name, "").strip()
    return v if v else default


class FesHook:
    def __init__(self, width: int, height: int, directions: Optional[int] = None,
                 backend: Optional[str] = None, port: Optional[str] = None,
                 dead_zone_px: Optional[float] = None, log_dir: Optional[str] = None,
                 clock=time.monotonic, sound: Optional[bool] = None):
        self.W, self.H = width, height
        self.clock = clock
        self.directions = int(directions or _env("FES_DIRS", "2"))
        if self.directions not in (2, 4):
            raise ValueError("FES_DIRS must be 2 or 4")
        self.backend_kind = (backend or _env("FES_BACKEND", "sim")).lower()
        dz_px = float(dead_zone_px or _env("FES_DEADZONE_PX", "55"))
        self.scale = float(height)                       # isotropic units: pixels / screen height
        self.dead_zone_px = dz_px

        if self.directions == 2:
            self.channels = ["left", "right"]
            cmap = {"+x": "right", "-x": "left"}
            groups = (("left", "right"),)
        else:
            self.channels = ["left", "right", "up", "down"]
            cmap = {"+x": "right", "-x": "left", "+y": "down", "-y": "up"}
            groups = (("left", "right"), ("up", "down"))
        self.channel_map = cmap
        limits = SafetyLimits(max_simultaneous=1, exclusive_groups=groups)
        self.limits = limits
        self.backend = make_backend(self.backend_kind, len(self.channels),
                                    port=port or _env("FES_PORT", ""))
        self.ctrl = StimController(self.backend, self.channels, limits, clock=clock)
        cfg = PlannerConfig(mode="immediate", dead_zone=dz_px / self.scale,
                            target_jump=0.08, channel_map=cmap)
        self.runner = AssistRunner(AssistPlanner(cfg), self.ctrl)

        self.intent = True                  # placeholder; later: EMG detector output
        self.info: dict = {"want": None, "accepted": True, "why": "none", "mask": 0, "on": [],
                           "planner": "idle", "dist": 0.0}
        self.kind = "-"
        self.target_px: Optional[Point] = None
        self._tkey = None
        self._prev_mask = 0
        self._last_row = None
        self._fonts = None
        self._click = None
        self._sound = (self.backend_kind == "sim") if sound is None else sound

        # ---- CSV logs --------------------------------------------------------
        stamp = time.strftime("%Y%m%d_%H%M%S")
        d = log_dir or _env("FES_LOG_DIR", ".")
        os.makedirs(d, exist_ok=True)
        self.log_path = os.path.join(d, f"fes_log_{stamp}.csv")
        self.ctrl_path = os.path.join(d, f"fes_ctrl_{stamp}.csv")
        self._f = open(self.log_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["t", "state", "target_kind", "hand_x", "hand_y", "target_x", "target_y",
                          "dist_px", "planner", "want", "accepted", "why", "relay_on", "mask"])
        self._t0 = clock()
        self.rows = 0
        print(f"[FES] {self.directions} directions, backend={self.backend_kind}, "
              f"dead zone {dz_px:.0f}px. Log: {self.log_path}")

    # ---- operator keys ----------------------------------------------------
    def handle_key(self, key) -> None:
        try:
            import pygame
        except Exception:
            return
        if key in (pygame.K_a, pygame.K_F1):
            if self.ctrl.state == StimController.ARMED:
                self.ctrl.disarm()
            else:
                self.ctrl.arm()
        elif key in (pygame.K_e, pygame.K_F2):
            self.ctrl.estop("operator")
        elif key == pygame.K_F3:
            self.ctrl.reset()

    # ---- target choice (sticky nearest) ------------------------------------
    def _pick(self, hand: Point, targets: Sequence[Target]) -> Optional[Target]:
        if not targets:
            self._tkey = None
            return None
        best = min(targets, key=lambda t: math.dist(hand, t[1]))
        cur = next((t for t in targets if t[0] == self._tkey), None)
        # keep the current target unless another one is clearly (30 %) closer
        if cur is not None and math.dist(hand, best[1]) >= 0.7 * math.dist(hand, cur[1]):
            return cur
        self._tkey = best[0]
        return best

    # ---- per frame -----------------------------------------------------------
    def step(self, hand_px: Optional[Point], targets: Sequence[Target], kind: str = "target") -> dict:
        now = self.clock()
        self.kind = kind
        tgt = self._pick(hand_px, targets) if hand_px is not None else None
        self.target_px = tgt[1] if tgt else None
        hand_n = (hand_px[0] / self.scale, hand_px[1] / self.scale) if hand_px is not None else None
        tgt_n = (tgt[1][0] / self.scale, tgt[1][1] / self.scale) if tgt else None
        self.info = self.runner.step(now, hand_n, tgt_n, self.intent)
        self.info["dist_px"] = self.info["dist"] * self.scale if tgt else 0.0
        want = self.info["want"]
        if want and want not in self.info["on"] and self.info["accepted"]:
            # accepted this frame but cut by tick() in the same frame (max_pulse / session budget)
            ev = next((e for e in reversed(self.ctrl.events)
                       if e["channel"] == want and e["action"] == "off"), None)
            self.info["accepted"] = False
            self.info["why"] = "limit:" + (ev["reason"] if ev else "?")
        elif self.info["why"] == "already_on":
            self.info["why"] = "ok"
        self._log(now, hand_px)
        if self.info["mask"] != self._prev_mask:
            self._play_click()
            self._prev_mask = self.info["mask"]
        return self.info

    def pause(self) -> None:
        """All relays off now (call before any blocking screen)."""
        self.step(None, [])

    def _log(self, now, hand_px) -> None:
        i = self.info
        # one row per change (state, reason, wanted channel, relay mask, target kind) - not per frame
        key = (self.ctrl.state, i["planner"], i["want"], i["why"] if i["want"] else "", i["mask"],
               self.kind if self.target_px else "-")
        if key == self._last_row:
            return
        self._last_row = key
        hx, hy = hand_px if hand_px is not None else (None, None)
        tx, ty = self.target_px if self.target_px else (None, None)
        fmt = lambda v: "" if v is None else f"{v:.0f}"
        self._w.writerow([f"{now - self._t0:.3f}", self.ctrl.state, key[5], fmt(hx), fmt(hy),
                          fmt(tx), fmt(ty), f"{i.get('dist_px', 0):.0f}", i["planner"],
                          i["want"] or "", int(bool(i["accepted"])), i["why"],
                          "+".join(i["on"]), f"{i['mask']:X}"])
        self._f.flush()
        self.rows += 1

    # ---- sim click ---------------------------------------------------------------
    def _play_click(self) -> None:
        if not self._sound:
            return
        try:
            import pygame, array
            if self._click is None:
                fmt = pygame.mixer.get_init()
                if not fmt or fmt[1] != -16:
                    self._sound = False
                    return
                freq, _, chn = fmt
                n = int(freq * 0.012)
                s = [int(14000 * math.exp(-5.0 * i / n) * (1 if i % 2 == 0 else -1)) for i in range(n)]
                if chn == 2:
                    s = [v for v in s for _ in (0, 1)]
                self._click = pygame.mixer.Sound(buffer=array.array("h", s).tobytes())
            self._click.play()
        except Exception:
            self._sound = False

    # ---- drawing -----------------------------------------------------------------
    def draw(self, win, hand_px: Optional[Point]) -> None:
        import pygame
        if self._fonts is None:
            self._fonts = (pygame.font.SysFont("arial", 22, bold=True),
                           pygame.font.SysFont("arial", 18))
        big, small = self._fonts
        W, H = self.W, self.H
        info = self.info
        on = info["on"]
        want = info["want"]
        GREEN, ORANGE, GREY, RED = (0, 230, 80), (255, 170, 0), (110, 110, 110), (255, 60, 60)
        state = self.ctrl.state

        # target ring + dead zone, and a line hand -> target (red while a relay is on)
        if self.target_px is not None:
            tp = (int(self.target_px[0]), int(self.target_px[1]))
            pygame.draw.circle(win, (255, 255, 255), tp, int(self.dead_zone_px), 2)
            if hand_px is not None:
                col = RED if on else (0, 200, 255)
                pygame.draw.line(win, col, (int(hand_px[0]), int(hand_px[1])), tp, 4 if on else 1)

        # edge bar on the side the active relay pushes towards
        if on:
            ch = on[0]
            bar = {"left": (0, 0, 14, H), "right": (W - 14, 0, 14, H),
                   "up": (0, 0, W, 14), "down": (0, H - 14, W, 14)}[ch]
            pygame.draw.rect(win, GREEN, bar)

        # panel (left edge, vertically centred: clear of the game HUD and basket zones)
        pw, ph = 310, 275
        px, py = 16, H // 2 - ph // 2
        panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 175))
        win.blit(panel, (px, py))
        scol = {"ARMED": GREEN, "DISARMED": GREY, "ESTOP": RED}[state]
        pygame.draw.rect(win, scol, (px, py, pw, 5))
        win.blit(big.render(f"FES RELAY  [{self.backend_kind}]", True, (255, 255, 255)), (px + 14, py + 12))
        win.blit(big.render(state, True, scol), (px + 14, py + 40))

        # compass: arrows light up for the energised relay, orange = wanted but refused
        cx, cy, r = px + pw // 2, py + 142, 52
        pos = {"left": (cx - r, cy), "right": (cx + r, cy), "up": (cx, cy - r), "down": (cx, cy + r)}
        pygame.draw.circle(win, (60, 60, 60), (cx, cy), 14)
        for ch in self.channels:
            if ch in on:
                col = GREEN
            elif ch == want:
                col = ORANGE
            else:
                col = GREY
            x, y = pos[ch]
            pygame.draw.circle(win, col, (x, y), 22)
            pygame.draw.circle(win, (255, 255, 255), (x, y), 22, 2)
            t = big.render(DIR_ARROWS[ch], True, (0, 0, 0))
            win.blit(t, (x - t.get_width() // 2, y - t.get_height() // 2))
        if self.directions == 2:
            for ch, (x, y) in (("up", pos["up"]), ("down", pos["down"])):
                pygame.draw.circle(win, (45, 45, 45), (x, y), 22, 1)

        relay = "+".join(c.upper() for c in on) if on else "off"
        why = info["planner"] if not want else (info["planner"] if info["accepted"] else info["why"])
        lines = [f"relay: {relay}", f"{self.kind}: {info.get('dist_px', 0):4.0f}px   {why}"]
        for k, ln in enumerate(lines):
            win.blit(small.render(ln, True, (255, 255, 255)), (px + 14, py + 208 + k * 22))
        hint = small.render("A arm  E e-stop  F3 reset", True, (170, 170, 170))
        win.blit(hint, (px + 14, py + ph - 24))

    # ---- end -----------------------------------------------------------------------
    def close(self) -> None:
        try:
            self.ctrl.close()
            self.ctrl.save_events(self.ctrl_path)
        finally:
            try:
                self._f.close()
            except Exception:
                pass
        print(f"[FES] relays off. Logs: {self.log_path} ({self.rows} rows), {self.ctrl_path}")
