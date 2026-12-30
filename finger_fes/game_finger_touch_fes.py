"""
game_finger_touch_fes.py - AR Finger Touch game + simulated EMS relay assist (proof of concept).

Launched from Rehab.py as the fifth game, "Finger Touch" (Finger Tap is still there). Also runs on its own.

Goal: touch the red ball with your fingertip. The program tracks the fingertip and the ball on screen.
When the ball is to the LEFT of the fingertip the LEFT relay switches on, RIGHT -> RIGHT relay, ABOVE -> UP
relay, BELOW -> DOWN relay. It switches off when the fingertip reaches the ball. There is no stimulator yet:
the relay click / LED / on-screen panel show what the EMS pads would be doing.

Keys:  A arm / disarm relays    E e-stop (latched)    R reset e-stop (stays disarmed)
       1 Index  2 Middle  3 Ring  4 Little (fingertip used)      ESC exit
Relays never switch before you press A.

Settings (environment variables, all optional):
    FES_BACKEND=sim|serial   default sim (on-screen only).  serial = ESP32 relays, also set FES_PORT=COM5
    FES_DIRS=2|4             default 4 (left/right/up/down).  2 = left/right only
    FES_GAME_SECONDS=120      session length (default by level)
    FES_MAX_DUTY=0.4         share of any 30 s the relays may be on (default 0.4; raise only for bench demos)
    CAMERA_INDEX=0           which webcam
    FES_LOG_DIR=.            where fes_log_*.csv / fes_ctrl_*.csv go
Needs the fes_assist/ folder (fes_game_hook.py, fes_cv_overlay.py, ...) next to this file. If it is missing the game
still runs, without relays.
"""


def run_finger_tap(level):
    """
    AR Finger Touch Rehabilitation Game (with simulated EMS relay assist)
    Returns: (score, accuracy, avg_response_time, motor_score)
    Press ESC at any time to exit back to the main UI.
    """

    import csv
    import math
    import os
    import random
    import sys
    import time
    from datetime import datetime

    import cv2
    import mediapipe as mp
    import numpy as np

    # ── Resolution ────────────────────────────────────────────────────────────
    W, H = 1920, 1080

    # ── Difficulty ────────────────────────────────────────────────────────────
    # duration (s), how long a ball stays before it counts as missed (s), pause before the next ball (s)
    if level == "Easy":
        duration, ball_life, gap_range = 60, 10.0, (0.8, 1.6)
    elif level == "Hard":
        duration, ball_life, gap_range = 30, 6.0, (0.4, 0.9)
    else:  # Medium
        duration, ball_life, gap_range = 45, 8.0, (0.6, 1.2)
    try:
        duration = float(os.environ.get("FES_GAME_SECONDS", duration))
    except ValueError:
        pass

    BALL_R = 45                     # drawn radius of the ball
    TOUCH_R = BALL_R + 10           # fingertip within this distance = touched (= relay dead zone)
    STALL_LIMIT = 150               # ~5 s of failed camera reads -> error

    # ── FES relay assist (optional) ───────────────────────────────────────────
    fes = None
    draw_cv = handle_key_cv = None
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        for p in (os.path.join(here, "fes_assist"), here):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        from fes_game_hook import FesHook
        from fes_cv_overlay import draw_cv, handle_key_cv
        fes = FesHook(W, H, directions=int(os.environ.get("FES_DIRS", "4") or 4),
                      dead_zone_px=TOUCH_R, sound=False)
        _duty = os.environ.get("FES_MAX_DUTY", "").strip()
        if _duty:                                            # optional: relax the 40 % duty limit for long bench demos
            fes.ctrl.limits.max_duty_in_window = float(_duty)
    except Exception as e:                                   # noqa: BLE001
        print(f"[FES] disabled: {e}")
        fes = None

    # ── MediaPipe & Camera ────────────────────────────────────────────────────
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.75,
                           min_tracking_confidence=0.75)
    mp_draw = mp.solutions.drawing_utils

    cam_index = int(os.environ.get("CAMERA_INDEX", "0") or 0)
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    win_name = "AR Finger Touch"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # ── State ─────────────────────────────────────────────────────────────────
    finger_map = {ord("1"): (8, "Index"), ord("2"): (12, "Middle"),
                  ord("3"): (16, "Ring"), ord("4"): (20, "Little")}
    selected_finger, finger_name = 8, "Index"

    score = hits = misses = 0
    response_times = []

    target_visible = False
    target_pos = (W // 2, H // 2)
    target_appear_t = 0.0
    next_spawn_t = time.time() + 1.0
    feedback_text, feedback_col, feedback_until = "", (255, 255, 255), 0.0
    last_hand = None
    prev_time, fps = 0.0, 0.0
    start_time = time.time()
    aborted = False
    fail_count = 0

    def new_target(hand):
        """Random spot clear of the HUD (top) and the relay panel (top-right), and not on top of the hand."""
        x0, x1, y0, y1 = 140, W - 140, 320, H - 140
        for _ in range(30):
            p = (random.randint(x0, x1), random.randint(y0, y1))
            if hand is None or math.hypot(p[0] - hand[0], p[1] - hand[1]) >= 350:
                return p
        return p

    def txt(img, s, x, y, scale=0.9, col=(255, 255, 255), thick=2):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, col, thick, cv2.LINE_AA)

    def finish_ball(now, gap_extra=0.0):
        nonlocal target_visible, next_spawn_t
        target_visible = False
        next_spawn_t = now + random.uniform(*gap_range) + gap_extra

    # ── Main loop ─────────────────────────────────────────────────────────────
    try:
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                fail_count += 1
                if fes:
                    fes.pause()                       # no frame = no tracking = relays off
                if fail_count > STALL_LIMIT:
                    raise RuntimeError("Webcam stopped delivering frames. Reconnect it and start again.")
                continue
            fail_count = 0

            img = cv2.flip(img, 1)                     # mirrored: what the user sees
            img = cv2.resize(img, (W, H))

            now = time.time()
            elapsed = now - start_time
            if elapsed >= duration:
                break

            results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            # ── Hand: fingertip position (mirrored screen pixels) ─────────────
            hand_px = None
            if results.multi_hand_landmarks:
                handLms = results.multi_hand_landmarks[0]
                tip = handLms.landmark[selected_finger]
                hand_px = (int(tip.x * W), int(tip.y * H))
                mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            last_hand = hand_px if hand_px is not None else last_hand

            # ── Ball logic ────────────────────────────────────────────────────
            if not target_visible and now >= next_spawn_t:
                target_visible = True
                target_pos = new_target(hand_px or last_hand)
                target_appear_t = now

            if target_visible:
                if hand_px is not None and math.hypot(hand_px[0] - target_pos[0],
                                                      hand_px[1] - target_pos[1]) <= TOUCH_R:
                    hits += 1
                    score += 10
                    response_times.append(now - target_appear_t)
                    feedback_text, feedback_col, feedback_until = "TOUCHED!", (0, 230, 80), now + 0.8
                    finish_ball(now)
                elif now - target_appear_t > ball_life:
                    misses += 1
                    score = max(0, score - 3)
                    feedback_text, feedback_col, feedback_until = "TOO SLOW", (0, 80, 255), now + 0.8
                    finish_ball(now)

            # ── Relays: hand -> target (a hidden ball = no target = relays off) ─
            if fes:
                fes.step(hand_px, [("ball", target_pos)] if target_visible else [], "ball")

            # ── Draw ──────────────────────────────────────────────────────────
            if target_visible:
                cv2.circle(img, target_pos, BALL_R, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.circle(img, target_pos, BALL_R + 2, (255, 255, 255), 2, cv2.LINE_AA)
                left = max(0.0, 1.0 - (now - target_appear_t) / ball_life)      # time-left ring
                cv2.ellipse(img, target_pos, (BALL_R + 14, BALL_R + 14), -90, 0, 360 * left,
                            (255, 255, 0), 3, cv2.LINE_AA)
            if hand_px is not None:
                cv2.circle(img, hand_px, 16, (0, 220, 80), -1, cv2.LINE_AA)
                cv2.circle(img, hand_px, 18, (255, 255, 255), 2, cv2.LINE_AA)
            if fes:
                draw_cv(img, fes, hand_px)

            time_left = max(0, int(duration - elapsed))
            bar_w = int((elapsed / duration) * (W - 80))
            cv2.rectangle(img, (40, H - 60), (W - 40, H - 34), (60, 60, 60), -1)
            cv2.rectangle(img, (40, H - 60), (40 + bar_w, H - 34), (0, 200, 100), -1)
            txt(img, f"Finger: {finger_name}", 20, 50, 1.0, (255, 220, 0))
            txt(img, f"Level:  {level}", 20, 95, 1.0, (255, 220, 0))
            txt(img, f"Score:  {score}", 20, 140, 1.0, (0, 255, 100))
            txt(img, f"Touched: {hits}   Missed: {misses}", 20, 185, 1.0, (0, 200, 255))
            txt(img, f"Time:   {time_left}s", 20, 230, 1.0, (255, 80, 80))
            if hand_px is None:
                txt(img, "show your hand to the camera", W // 2 - 260, H - 100, 0.9, (0, 180, 255))
            if now < feedback_until:
                txt(img, feedback_text, W // 2 - 110, 120, 1.3, feedback_col, 3)

            inst_fps = 1 / (now - prev_time) if prev_time and now > prev_time else 0
            prev_time = now
            fps = 0.9 * fps + 0.1 * inst_fps
            txt(img, f"FPS {int(fps)}", W - 160, H - 70, 0.7, (0, 255, 0))
            keys_hint = "1-Index 2-Middle 3-Ring 4-Little | ESC=exit"
            if fes:
                keys_hint += " | A=arm/disarm E=e-stop R=reset"
            txt(img, keys_hint, 20, H - 70, 0.6, (180, 180, 180), 1)

            cv2.imshow(win_name, img)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:                                # ESC
                aborted = True
                break
            if fes and handle_key_cv(fes, key):
                pass
            elif key in finger_map:
                selected_finger, finger_name = finger_map[key]
                score = hits = misses = 0                # reset session on finger switch
                response_times.clear()
                start_time = time.time()
                target_visible = False
                next_spawn_t = start_time + 1.0
    finally:
        # ── Cleanup (also on errors): relays off first ────────────────────────
        if fes:
            fes.close()
        cap.release()
        cv2.destroyAllWindows()

    # ── Metrics ───────────────────────────────────────────────────────────────
    attempts = hits + misses
    elapsed = max(time.time() - start_time, 1)
    accuracy = (hits / attempts * 100) if attempts > 0 else 0.0
    speed = hits / elapsed
    avg_rt = sum(response_times) / len(response_times) if response_times else 0.0
    motor_score = (speed * 40) + (accuracy * 0.4)

    try:
        with open("rehab_progress.csv", "a", newline="") as f:
            csv.writer(f).writerow([datetime.now(), finger_name, level, hits, round(speed, 2),
                                    round(accuracy, 2), round(motor_score, 2)])
    except Exception:
        pass

    return score, accuracy, avg_rt, motor_score


if __name__ == "__main__":
    import sys
    lvl = sys.argv[1] if len(sys.argv) > 1 else "Medium"
    print(run_finger_tap(lvl))
