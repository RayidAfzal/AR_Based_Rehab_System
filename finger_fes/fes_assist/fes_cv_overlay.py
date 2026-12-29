"""
fes_cv_overlay.py - OpenCV version of the relay indicator (fes_game_hook.FesHook.draw is pygame only).

    from fes_cv_overlay import draw_cv, handle_key_cv
    draw_cv(img, fes, hand_px)            # img = BGR numpy frame, drawn in place
    handle_key_cv(fes, key)               # key = cv2.waitKey(1) & 0xFF   (A arm/disarm, E e-stop, R reset)

Shows: which relay is ON (green arrow), which one is wanted but refused by a safety limit (orange),
the hand -> target line (red while a relay is on), a green edge bar on the side the relay pushes towards,
the arm state and the distance. Panel is top-right.
"""
from __future__ import annotations

import cv2
import numpy as np

# colours are BGR
GREEN, ORANGE, GREY, RED = (80, 230, 0), (0, 170, 255), (110, 110, 110), (60, 60, 255)
WHITE, CYAN, DARK = (255, 255, 255), (255, 200, 0), (45, 45, 45)
FONT = cv2.FONT_HERSHEY_DUPLEX


def handle_key_cv(fes, key: int) -> bool:
    """A = arm/disarm, E = e-stop (latched), R = reset e-stop (stays disarmed). Returns True if used."""
    from fes_output import StimController
    k = key & 0xFF
    if k in (ord("a"), ord("A")):
        if fes.ctrl.state == StimController.ARMED:
            fes.ctrl.disarm()
        else:
            fes.ctrl.arm()
        return True
    if k in (ord("e"), ord("E")):
        fes.ctrl.estop("operator")
        return True
    if k in (ord("r"), ord("R")):
        fes.ctrl.reset()
        return True
    return False


def _arrow(img, c, direction, r, col):
    cx, cy = c
    if direction == "left":
        pts = [(cx - r, cy), (cx + r // 2, cy - r), (cx + r // 2, cy + r)]
    elif direction == "right":
        pts = [(cx + r, cy), (cx - r // 2, cy - r), (cx - r // 2, cy + r)]
    elif direction == "up":
        pts = [(cx, cy - r), (cx - r, cy + r // 2), (cx + r, cy + r // 2)]
    else:
        pts = [(cx, cy + r), (cx - r, cy - r // 2), (cx + r, cy - r // 2)]
    cv2.fillPoly(img, [np.array(pts, np.int32)], col, cv2.LINE_AA)


def _text(img, s, x, y, scale=0.6, col=WHITE, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, col, thick, cv2.LINE_AA)


def draw_cv(img, fes, hand_px) -> None:
    H, W = img.shape[:2]
    info = fes.info
    on = info["on"]
    want = info["want"]
    state = fes.ctrl.state

    # target dead-zone ring + line hand -> target (red and thick while a relay is on)
    if fes.target_px is not None:
        tp = (int(fes.target_px[0]), int(fes.target_px[1]))
        cv2.circle(img, tp, int(fes.dead_zone_px), WHITE, 2, cv2.LINE_AA)
        if hand_px is not None:
            cv2.line(img, (int(hand_px[0]), int(hand_px[1])), tp,
                     RED if on else CYAN, 5 if on else 1, cv2.LINE_AA)

    # edge bar on the side the active relay pushes towards
    if on:
        ch = on[0]
        bar = {"left": (0, 0, 14, H), "right": (W - 14, 0, W, H),
               "up": (0, 0, W, 14), "down": (0, H - 14, W, H)}[ch]
        cv2.rectangle(img, (bar[0], bar[1]), (bar[2], bar[3]), GREEN, -1)

    # panel (top-right)
    pw, ph = 330, 290
    px, py = W - pw - 20, 20
    roi = img[py:py + ph, px:px + pw]
    img[py:py + ph, px:px + pw] = cv2.addWeighted(roi, 0.25, np.zeros_like(roi), 0.75, 0)
    scol = {"ARMED": GREEN, "DISARMED": GREY, "ESTOP": RED}[state]
    cv2.rectangle(img, (px, py), (px + pw, py + 6), scol, -1)
    _text(img, f"SIMULATED EMS RELAYS [{fes.backend_kind}]", px + 12, py + 32, 0.55, WHITE, 1)
    _text(img, state, px + 12, py + 64, 0.9, scol, 2)

    cx, cy, r = px + pw // 2, py + 150, 56
    pos = {"left": (cx - r, cy), "right": (cx + r, cy), "up": (cx, cy - r), "down": (cx, cy + r)}
    cv2.circle(img, (cx, cy), 12, (70, 70, 70), -1, cv2.LINE_AA)
    for ch, (x, y) in pos.items():
        if ch not in fes.channels:
            cv2.circle(img, (x, y), 24, DARK, 1, cv2.LINE_AA)
            continue
        col = GREEN if ch in on else ORANGE if ch == want else GREY
        cv2.circle(img, (x, y), 24, col, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 24, WHITE, 2, cv2.LINE_AA)
        _arrow(img, (x, y), ch, 11, (0, 0, 0))

    relay = "+".join(c.upper() for c in on) if on else "off"
    why = info["planner"] if not want else (info["planner"] if info["accepted"] else info["why"])
    if why == "tracking_lost":                         # say which one is missing
        why = "no hand" if hand_px is None else "no target"
    _text(img, f"relay: {relay}", px + 12, py + 232, 0.6, WHITE, 1)
    _text(img, f"{fes.kind}: {info.get('dist_px', 0):4.0f}px  {why}", px + 12, py + 257, 0.5, WHITE, 1)
    _text(img, "A arm   E e-stop   R reset", px + 12, py + 280, 0.45, (170, 170, 170), 1)
