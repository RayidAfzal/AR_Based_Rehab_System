from utils import resource_path

# ── Optional wrist IMU (ESP32 + MPU-6500) ────────────────────────────────────
# If pyserial / the sensor is missing, the game silently falls back to the webcam angle.
try:
    from wrist_imu import WristIMU
except Exception as _e:
    print(f"[Laser Slice] wrist_imu not available ({_e}); using webcam angle only")
    WristIMU = None

IMU_PORT        = None   # None = auto-detect the ESP32 board; or force e.g. "COM7"
IMU_AXIS        = "R"    # "R" = roll (rotation about the forearm axis), "P" = pitch
IMU_SIGN        = 1.0    # set to -1.0 if the beam turns the wrong way
HAND_LOST_GRACE = 0.7    # s: keep the last hand position while MediaPipe loses the hand

ANGLE_SCALE_MAX = 90     # degrees shown on each side of the live angle gauge

# Filled in at the end of every session so a caller (e.g. Rehab.py) can save it later
# without changing the 4-value return of run_laser_game().
LAST_SESSION_ANGLES = {"max_left": 0.0, "max_right": 0.0, "source": None}


def _draw_angle_gauge(win, W, fonts, dev, max_left, max_right, ready, neutral_deg):
    """Live angle bar, top-centre. 0 = neutral (centre), left = negative, right = positive.
    dev: degrees from neutral (None = no angle).  max_left / max_right: peak so far (deg)."""
    import pygame
    mono36, mono24, tick18 = fonts
    gw, gh = 700, 26
    gx, gy = W // 2 - gw // 2, 30
    mid    = gx + gw // 2
    ppd    = (gw / 2) / ANGLE_SCALE_MAX              # pixels per degree

    def px(d):
        d = max(-ANGLE_SCALE_MAX, min(ANGLE_SCALE_MAX, d))
        return int(mid + d * ppd)

    def text(s, font, col, x, y, center=False, right=False):
        sh, lb = font.render(s, True, (0, 0, 0)), font.render(s, True, col)
        if center:
            x -= lb.get_width() // 2
        elif right:
            x -= lb.get_width()
        win.blit(sh, (x + 2, y + 2))
        win.blit(lb, (x, y))

    # backdrop with the neutral band (same yellow as the arc on the circle)
    back = pygame.Surface((gw, gh), pygame.SRCALPHA)
    back.fill((0, 0, 0, 150))
    band = int(neutral_deg * ppd)
    pygame.draw.rect(back, (255, 255, 100, 80), (gw // 2 - band, 0, 2 * band, gh))
    win.blit(back, (gx, gy))
    pygame.draw.rect(win, (220, 220, 220), (gx, gy, gw, gh), 2)

    # live fill from the centre towards the side the hand is tilted to
    fill_col = (0, 255, 80) if ready else (255, 140, 0)
    if dev is not None:
        x1 = px(dev)
        if x1 != mid:
            pygame.draw.rect(win, fill_col, (min(mid, x1), gy + 4, abs(x1 - mid), gh - 8))
        pygame.draw.line(win, (255, 255, 255), (x1, gy - 4), (x1, gy + gh + 4), 4)

    # scale ticks and labels
    for d in range(-ANGLE_SCALE_MAX, ANGLE_SCALE_MAX + 1, 30):
        x = px(d)
        pygame.draw.line(win, (230, 230, 230), (x, gy + gh), (x, gy + gh + 8), 2)
        text(str(abs(d)), tick18, (230, 230, 230), x, gy + gh + 10, center=True)
    text("LEFT",  tick18, (230, 230, 230), gx - 12,      gy + 4, right=True)
    text("RIGHT", tick18, (230, 230, 230), gx + gw + 12, gy + 4)

    # peak markers (red triangles above the bar)
    for peak, sign in ((max_left, -1), (max_right, 1)):
        if peak > 0.5:
            x = px(sign * peak)
            pygame.draw.polygon(win, (255, 80, 80),
                                [(x, gy - 2), (x - 7, gy - 14), (x + 7, gy - 14)])

    # numeric readout + peaks
    if dev is None:
        text("-- °", mono36, (200, 200, 200), W // 2, gy + gh + 36, center=True)
    else:
        side = "LEFT" if dev < -0.5 else "RIGHT" if dev > 0.5 else "CENTER"
        label = "0° CENTER" if side == "CENTER" else f"{abs(dev):.0f}° {side}"
        text(label, mono36, fill_col, W // 2, gy + gh + 36, center=True)
    text(f"Peak   L {max_left:.0f}°    R {max_right:.0f}°", mono24, (255, 150, 150),
         W // 2, gy + gh + 78, center=True)


def run_laser_game(level, use_imu=True):
    """
    AR Laser Slice Rehabilitation Game
    Returns: (score, accuracy, avg_response_time, motor_index)
    Press ESC at any time to exit back to the main UI.
    use_imu: read the beam angle from the wrist IMU when one is connected
             (webcam is still used for the hand position / activation circle).
    """

    import pygame
    import cv2
    import numpy as np
    from random import randint
    import mediapipe as mp
    import time
    import math
 
    # ── Resolution ────────────────────────────────────────────────────────────
    W, H = 1920, 1080
 
    # ── Difficulty ───────────────────────────────────────────────────────────
    if level == "Easy":
        session_duration = 30
        spawn_every      = 60   # frames
        fruit_speed      = 8
    elif level == "Hard":
        session_duration = 30
        spawn_every      = 35
        fruit_speed      = 12
    else:  # Medium
        session_duration = 30
        spawn_every      = 45
        fruit_speed      = 10
 
    # ── Pygame init ───────────────────────────────────────────────────────────
    pygame.init()
    pygame.mixer.init()
    clock = pygame.time.Clock()
 
    mono24  = pygame.font.SysFont("monospace", 24)
    mono36  = pygame.font.SysFont("monospace", 36, bold=True)   # bigger HUD
    mono48  = pygame.font.SysFont("monospace", 48, bold=True)
    hint28  = pygame.font.SysFont("monospace", 28, bold=True)   # bigger hint
    tick18  = pygame.font.SysFont("monospace", 18, bold=True)   # angle gauge scale

    win = pygame.display.set_mode((W, H), pygame.FULLSCREEN)
    pygame.display.set_caption("AR Rehab – Laser Slice")
 
    # ── Camera + MediaPipe ────────────────────────────────────────────────────
    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
 
    mp_hands = mp.solutions.hands
    hands    = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.85
    )

    # ── Wrist IMU (optional) ──────────────────────────────────────────────────
    imu = None
    if use_imu and WristIMU is not None:
        try:
            imu = WristIMU(IMU_PORT, axis=IMU_AXIS, sign=IMU_SIGN)
        except Exception as e:
            print(f"[Laser Slice] IMU unavailable, using webcam angle: {e}")

    # ── Asset helpers ─────────────────────────────────────────────────────────
    def load_image(path, size):
        try:
            return pygame.transform.scale(pygame.image.load(path), size)
        except Exception:
            s = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.circle(s, (200, 100, 50, 200),
                               (size[0]//2, size[1]//2), size[0]//2)
            return s
 
    def load_sound(path):
        try:
            return pygame.mixer.Sound(resource_path(path))
        except Exception:
            return None
 
    # Hologram hand
    def draw_hologram_hand(surface, hand_landmarks, t):
        pts = [(int(lm.x * W), int(lm.y * H))
               for lm in hand_landmarks.landmark]
        pulse = int(120 + 100 * math.sin(t * 3))
        for a, b in mp_hands.HAND_CONNECTIONS:
            pygame.draw.line(surface, (0, pulse, 255),      pts[a], pts[b], 6)
            pygame.draw.line(surface, (0, pulse//2, 180),   pts[a], pts[b], 2)
        for x, y in pts:
            pygame.draw.circle(surface, (0, pulse, 255), (x, y), 6)
            pygame.draw.circle(surface, (0, 180, 255),   (x, y), 3)
 
    # ── Assets ────────────────────────────────────────────────────────────────
    FRUIT_SIZE = (140, 140)
    watermelon = load_image(resource_path("images/watermelon1.png"), FRUIT_SIZE)
    berry      = load_image(resource_path("images/berry1.png"),      FRUIT_SIZE)
    orange     = load_image(resource_path("images/orange1.png"),     FRUIT_SIZE)
    fruits     = [watermelon, berry, orange]
 
    slice_snd  = load_sound("sounds/pidiche.wav")
    miss_snd   = load_sound("sounds/miss.wav")
 
    # ── Fruit class ───────────────────────────────────────────────────────────
    class Fruit:
        def __init__(self, x, y, pic, speed):
            self.x, self.y = x, y
            self.pic       = pic
            self.speed     = speed
            self.spawn_t   = time.time()
 
        def update(self):
            self.y += self.speed
 
        def draw(self):
            win.blit(self.pic, (self.x, self.y))
 
        def rect(self):
            return pygame.Rect(self.x, self.y,
                               self.pic.get_width(), self.pic.get_height())
 
    # ── Session variables ─────────────────────────────────────────────────────
    score           = 0
    fruits_list     = []
    spawn_timer     = 0
    reaction_times  = []
    total_spawned   = 0
 
    # Hand smoothing
    smx = smy = None
    smooth_alpha = 0.3

    # ── Pronation / supination gate ───────────────────────────────────────────
    # "Neutral" = hand flat / laser pointing straight up  (angle ≈ -π/2 ± threshold)
    NEUTRAL_THRESHOLD = 0.35          # radians (~20°) tolerance around -π/2
    NEUTRAL_ANGLE     = -math.pi / 2  # laser pointing straight up
    ready             = True          # True  → can slice & will spawn fruits
                                      # False → must return to neutral first

    # IMU state
    calibrating     = imu is not None   # wait for the therapist to press SPACE at neutral
    using_imu       = False             # True while the beam angle comes from the IMU
    last_hand_t     = 0.0               # last time MediaPipe saw the hand
    last_hx = last_hy = None
    last_in_circle  = False

    # Range-of-motion tracking: peak tilt reached on each side of neutral (degrees)
    max_left        = 0.0
    max_right       = 0.0
    angle_samples   = 0                 # frames with a valid angle during the session
    imu_used        = False             # True if any of those came from the IMU

    # Laser circle (bottom-centre zone)
    cx = W // 2
    cy = int(H * 0.82)
    cr = 250        # radius (bigger on 1080p)
    LINE_LEN = 1750
 
    session_start = time.time()
    session_over  = False
    aborted       = False
 
    btn_rect = pygame.Rect(W//2 - 120, H//2 + 120, 240, 70)
 
    # ── Collision helper ──────────────────────────────────────────────────────
    def line_hits_rect(x1, y1, x2, y2, rect, steps=25):
        for i in range(steps + 1):
            t_ = i / steps
            px = x1 + (x2 - x1) * t_
            py = y1 + (y2 - y1) * t_
            if rect.collidepoint(px, py):
                return True
        return False
 
    def reset():
        nonlocal score, fruits_list, spawn_timer, reaction_times
        nonlocal total_spawned, smx, smy, session_start, session_over, ready
        nonlocal max_left, max_right, angle_samples, imu_used
        score = spawn_timer = total_spawned = 0
        fruits_list = []
        reaction_times = []
        smx = smy = None
        session_start = time.time()
        session_over  = False
        ready         = True
        max_left = max_right = 0.0
        angle_samples = 0
        imu_used      = False
 
    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        ret, frame = cam.read()
        if not ret:
            continue
 
        frame      = cv2.flip(frame, 1)
        rgb_frame  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results    = hands.process(rgb_frame)
 
        hand_in_circle = False
        line_angle     = None
        hx = hy        = None
 
        # ── Hand tracking ─────────────────────────────────────────────────────
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                draw_hologram_hand(win, hl, time.time())
 
                imcp  = hl.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
                pmcp  = hl.landmark[mp_hands.HandLandmark.PINKY_MCP]
                wrist = hl.landmark[mp_hands.HandLandmark.WRIST]
 
                px = (imcp.x + pmcp.x + wrist.x) / 3
                py = (imcp.y + pmcp.y + wrist.y) / 3
                rx, ry = int(px * W), int(py * H)
 
                if smx is None:
                    smx, smy = rx, ry
                else:
                    smx = int(smooth_alpha * rx + (1 - smooth_alpha) * smx)
                    smy = int(smooth_alpha * ry + (1 - smooth_alpha) * smy)
 
                hx, hy = smx, smy
                hand_in_circle = math.hypot(hx - cx, hy - cy) < cr
 
                dx = imcp.x - pmcp.x
                dy = imcp.y - pmcp.y
                line_angle = math.atan2(dy, dx)

        # ── Angle source: wrist IMU if streaming, otherwise the webcam angle ──
        now = time.time()
        if hx is not None:
            last_hand_t, last_hx, last_hy, last_in_circle = now, hx, hy, hand_in_circle

        imu_deg   = imu.get_angle() if imu is not None else None   # deg vs neutral, None if stale
        using_imu = imu_deg is not None
        if using_imu:
            # Neutral pose = NEUTRAL_ANGLE (straight up); wrist roll swings the beam from there.
            line_angle = NEUTRAL_ANGLE + math.radians(imu_deg)
            # MediaPipe tends to lose the hand when it is edge-on mid-rotation, so keep the
            # last known position for a moment instead of dropping the beam.
            if hx is None and last_hx is not None and now - last_hand_t < HAND_LOST_GRACE:
                hx, hy, hand_in_circle = last_hx, last_hy, last_in_circle

        # Tilt from neutral in degrees (negative = left, positive = right), from either source.
        # Peaks are tracked while a session is running, whether or not the hand is in the circle.
        dev_deg = None
        if line_angle is not None:
            dev_deg = math.degrees((line_angle - NEUTRAL_ANGLE + math.pi) % (2 * math.pi) - math.pi)
            if not calibrating and not session_over:
                angle_samples += 1
                imu_used = imu_used or using_imu
                if dev_deg < 0:
                    max_left  = max(max_left, -dev_deg)
                else:
                    max_right = max(max_right, dev_deg)

        # Gate: if not ready, check whether the hand has returned to neutral
        # (runs for both angle sources, and also when MediaPipe loses the hand)
        if not ready and line_angle is not None:
            if abs(line_angle - NEUTRAL_ANGLE) < NEUTRAL_THRESHOLD:
                ready = True

        # ── Events ───────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                aborted = True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    aborted = True
                elif (event.key == pygame.K_SPACE and imu is not None
                      and imu.get_angle() is not None):
                    imu.zero()                    # current wrist pose becomes "neutral"
                    if calibrating:
                        calibrating   = False
                        session_start = time.time()   # timer starts after calibration

        if aborted:
            break
 
        # ── Render camera frame ───────────────────────────────────────────────
        frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_surf = pygame.surfarray.make_surface(
            cv2.resize(frame_rgb, (W, H)).swapaxes(0, 1)
        )
        win.blit(frame_surf, (0, 0))

        # ── IMU calibration screen (before the timer starts) ──────────────────
        if calibrating:
            live  = imu.get_angle()
            cover = pygame.Surface((W, H), pygame.SRCALPHA)
            cover.fill((0, 0, 0, 150))
            win.blit(cover, (0, 0))
            msgs = [
                ("Wrist sensor calibration", mono48, (0, 150, 255)),
                ("Hold the hand in the NEUTRAL pose (knuckles vertical, thumb up)",
                 hint28, (255, 255, 255)),
                (("Press SPACE to set neutral and start" if live is not None
                  else "Waiting for sensor data..."),
                 hint28, (0, 255, 80) if live is not None else (255, 160, 0)),
                ("ESC = exit", hint28, (160, 160, 160)),
            ]
            for i, (txt_, font_, col_) in enumerate(msgs):
                surf_ = font_.render(txt_, True, col_)
                win.blit(surf_, (W // 2 - surf_.get_width() // 2, 300 + i * 70))
            pygame.display.update()
            clock.tick(30)
            continue

        elapsed   = time.time() - session_start
        remaining = max(0, int(session_duration - elapsed))
        if remaining == 0:
            session_over = True
 
        # ── Results screen ────────────────────────────────────────────────────
        if session_over:
            avg_rt = (sum(reaction_times) / len(reaction_times)
                      if reaction_times else 0.0)
            overlay = pygame.Surface((W, H), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 160))
            win.blit(overlay, (0, 0))
 
            title = mono48.render("Session Complete!", True, (0, 150, 255))
            win.blit(title, (W//2 - title.get_width()//2, 220))
 
            for i, txt in enumerate([
                f"Score: {score}",
                f"Avg Reaction: {avg_rt:.2f}s",
                f"Fruits sliced: {score}",
            ]):
                s = mono24.render(txt, True, (0, 200, 255))
                win.blit(s, (W//2 - s.get_width()//2, 340 + i * 46))

            # Range of motion reached this session
            if angle_samples > 0:
                rom_lines = [
                    (f"Max angle: {max(max_left, max_right):.1f}°", mono36, (255, 255, 80)),
                    (f"Left: {max_left:.1f}°    Right: {max_right:.1f}°    "
                     f"Total arc: {max_left + max_right:.1f}°", mono24, (0, 200, 255)),
                    (f"(measured by {'wrist IMU' if imu_used else 'camera'})",
                     mono24, (170, 170, 170)),
                ]
            else:
                rom_lines = [("Max angle: no angle data recorded", mono24, (200, 200, 200))]
            for j, (txt_, font_, col_) in enumerate(rom_lines):
                s = font_.render(txt_, True, col_)
                win.blit(s, (W//2 - s.get_width()//2, 490 + j * 50))

            pygame.draw.rect(win, (0, 150, 255), btn_rect, 3, border_radius=10)
            bt = mono24.render("New Game", True, (0, 150, 255))
            win.blit(bt, (btn_rect.x + (btn_rect.w - bt.get_width())//2,
                          btn_rect.y + 20))
 
            if hx and hy and btn_rect.collidepoint(hx, hy):
                reset()
 
            pygame.display.update()
            clock.tick(30)
            continue
 
        # ── Spawn (only when ready — user is at neutral position) ────────────
        if ready:
            spawn_timer += 1
            if spawn_timer >= spawn_every:
                spawn_timer = 0
                side = randint(0, 1)
                fx   = randint(50, cx - cr - 60) if side == 0 \
                       else randint(cx + cr + 60, W - 100)
                fruits_list.append(
                    Fruit(fx, 0, fruits[randint(0, 2)], fruit_speed)
                )
                total_spawned += 1
 
        # ── Activation circle ─────────────────────────────────────────────────
        # Green  = ready to slice   Orange = must return to neutral first
        if not hand_in_circle:
            circ_col = (120, 120, 120)          # grey when hand is outside
        elif ready:
            circ_col = (0, 255, 0)              # green  – slice!
        else:
            circ_col = (255, 140, 0)            # orange – return to neutral
        pygame.draw.circle(win, circ_col, (cx, cy), cr, 4)
        # Inner glow
        inner_surf = pygame.Surface((cr*2, cr*2), pygame.SRCALPHA)
        pygame.draw.circle(inner_surf, (*circ_col[:3], 35), (cr, cr), cr)
        win.blit(inner_surf, (cx - cr, cy - cr))

        # Neutral-position indicator: small arc at top of circle showing target zone
        arc_rect = pygame.Rect(cx - cr, cy - cr, cr * 2, cr * 2)
        pygame.draw.arc(win, (255, 255, 100), arc_rect,
                        math.pi/2 - NEUTRAL_THRESHOLD,
                        math.pi/2 + NEUTRAL_THRESHOLD, 6)
 
        # ── Laser beam + collision ────────────────────────────────────────────
        remove = []
        if hand_in_circle and line_angle is not None:
            x1, y1 = cx, cy
            x2 = int(x1 + LINE_LEN * math.cos(line_angle))
            y2 = int(y1 + LINE_LEN * math.sin(line_angle))

            if ready:
                # Active laser – bright green, slicing enabled
                for col_, thick in [
                    ((0,  40,   0), 28),
                    ((0,  80,   0), 18),
                    ((0,  160,  0), 12),
                    ((0,  255,  0),  6),
                ]:
                    pygame.draw.line(win, col_, (x1, y1), (x2, y2), thick)

                sliced_this_frame = False
                for f in fruits_list:
                    if line_hits_rect(x1, y1, x2, y2, f.rect()):
                        score += 1
                        reaction_times.append(time.time() - f.spawn_t)
                        if slice_snd:
                            slice_snd.play()
                        remove.append(f)
                        sliced_this_frame = True
                if sliced_this_frame:
                    ready = False   # must return to neutral before next fruit
            else:
                # Inactive laser – dimmed orange, no collision
                for col_, thick in [
                    ((60,  20,   0), 28),
                    ((120, 50,   0), 18),
                    ((200, 100,  0), 12),
                    ((255, 140,  0),  6),
                ]:
                    pygame.draw.line(win, col_, (x1, y1), (x2, y2), thick)
 
        # ── Draw & update fruits ──────────────────────────────────────────────
        for f in fruits_list:
            f.update()
            f.draw()
            if f.y > H:
                if miss_snd:
                    miss_snd.play()
                remove.append(f)
 
        for item in remove:
            if item in fruits_list:
                fruits_list.remove(item)
 
        # ── HUD (top-left, bigger font with drop-shadow) ──────────────────────
        hud = [
            (f"Score:  {score}",                  (255, 255,  80)),
            (f"Time:   {remaining}s",              (80,  220, 255)),
            (f"Level:  {level}",                   (255, 200,   0)),
            (f"Sliced: {score}/{total_spawned}",   (80,  255, 160)),
            (f"Input:  {'Wrist IMU' if using_imu else 'Camera'}", (200, 200, 200)),
        ]
        for idx, (txt_, col_) in enumerate(hud):
            shadow = mono36.render(txt_, True, (0, 0, 0))
            label  = mono36.render(txt_, True, col_)
            win.blit(shadow, (22, 22 + idx * 52))
            win.blit(label,  (20, 20 + idx * 52))

        # Status badge: tells user what to do next
        if not hand_in_circle:
            status_txt = "Move hand into circle"
            status_col = (200, 200, 200)
        elif ready:
            status_txt = "SLICE!  Tilt hand to aim"
            status_col = (0, 255, 80)
        else:
            status_txt = "Return to neutral (straight up)"
            status_col = (255, 160, 0)
        s_shadow = hint28.render(status_txt, True, (0, 0, 0))
        s_label  = hint28.render(status_txt, True, status_col)
        win.blit(s_shadow, (W - s_label.get_width() - 18, 22))
        win.blit(s_label,  (W - s_label.get_width() - 20, 20))

        # ESC hint below status
        esc_s = hint28.render("ESC = exit" + ("   SPACE = re-zero" if imu else ""),
                              True, (160, 160, 160))
        win.blit(esc_s, (W - esc_s.get_width() - 20, 58))

        # Live angle gauge (top-centre)
        _draw_angle_gauge(win, W, (mono36, mono24, tick18), dev_deg, max_left, max_right,
                          ready, math.degrees(NEUTRAL_THRESHOLD))

        pygame.display.update()
        clock.tick(30)
 
    # ── Cleanup ───────────────────────────────────────────────────────────────
    if imu is not None:
        imu.close()
    cam.release()
    cv2.destroyAllWindows()
    pygame.quit()
 
    # Peak angles for whoever wants to save them (see LAST_SESSION_ANGLES at the top)
    LAST_SESSION_ANGLES.update(max_left=max_left, max_right=max_right,
                               source="wrist IMU" if imu_used else "camera")

    # ── Metrics ───────────────────────────────────────────────────────────────
    hits     = len(reaction_times)
    spawned  = max(total_spawned, hits)
    accuracy = (hits / spawned * 100) if spawned > 0 else 0.0
    avg_rt   = (sum(reaction_times) / hits) if hits > 0 else 0.0
    motor    = (accuracy * 0.5) + ((1.0 / avg_rt) * 50 if avg_rt > 0 else 0)
 
    return score, accuracy, avg_rt, motor

if __name__ == "__main__":
    # Standalone test: python game_laser_slice.py  (needs utils.py and wrist_imu.py in this folder)
    print(run_laser_game("Easy"))
