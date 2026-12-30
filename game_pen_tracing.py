"""
AR Pen Tracing Rehabilitation Module
======================================
Patient holds a pen/marker with a small ArUco marker taped near its tip.
The system tracks the marker with OpenCV, computes the real pen-tip position
(offset-corrected so it works as the pen rotates/tilts), and asks the patient
to trace shapes shown on screen — a handwriting / fine-motor-control exercise.

Designed for: tremor assessment (Parkinson's), fine motor control (CP, stroke,
upper-limb impairment), pre-writing / writing readiness practice.

SHAPE TYPES (press during a session to switch, like the finger-select keys
in Finger Tap):
    1 = Wrist & Finger Precision  — small shapes, movement confined to the
        wrist/fingers only (no arm swing). This is the handwriting-specific
        exercise and the main clinical focus of this module.
    2 = Basic Shapes              — circle, square, line. Large, simple.
    3 = Wavy & Bends              — zigzag, wave, gentle curves.
    4 = Complex                   — stars, tight curves, small tolerance.
The dropdown "level" (Easy/Medium/Hard) just picks a sensible starting type
and session length; the patient/operator can switch types anytime with 1-4.

HARDWARE SETUP
--------------
1. Run `generate_pen_marker.py` once to create/print `pen_marker.png`
   (ArUco DICT_4X4_50, ID 0). Print at ~3-4 cm square.
2. Tape/glue it flat near the tip of a marker/pen, on a small cardboard tab,
   perpendicular to the pen barrel, facing the camera. Trim any white border.
3. Make sure the marker isn't fully covered by the patient's grip.

Returns: (score, accuracy, avg_response_time, motor_score)
Press ESC at any time to exit back to the main UI.
Press 'r' during a session to redo calibration.
Press 1/2/3/4 during a session to switch shape type.
"""

def run_pen_tracing(level):
    import cv2
    import numpy as np
    import time
    import math
    import random
    from datetime import datetime

    # ── Resolution ────────────────────────────────────────────────────────
    W, H = 1920, 1080

    # ── Palette (converted from Rehab.py's hex COLORS to OpenCV's BGR order)
    PAL = {
        "accent":    (196, 144, 74),   # #4a90c4 steel blue
        "accent2":   (122, 170, 91),   # #5baa7a sage green
        "warn":      (58, 168, 232),   # #e8a83a amber
        "danger":    (85, 85, 224),    # #e05555 soft red
        "success":   (104, 166, 61),   # #3da668 green
        "header":    (165, 127, 74),   # #4a7fa5 header blue
        "subtext":   (141, 122, 107),  # #6b7a8d muted blue-grey
        "highlight": (242, 223, 200),  # #c8dff2 light blue
        "white":     (255, 255, 255),
        "yellow":    (0, 255, 255),
        "panel_bg":  (35, 28, 22),     # dark translucent panel backing
    }

    # ── Session duration by level (shape difficulty is chosen via 1-4 keys)
    if level == "Easy":
        duration     = 120
        default_type = 2
    elif level == "Hard":
        duration     = 75
        default_type = 4
    else:  # Medium
        duration     = 100
        default_type = 3

    # ── Shape "type" tiers ─────────────────────────────────────────────────
    # box_w_frac/box_h_frac: size of the tracing area as a fraction of W/H.
    # Type 1 is deliberately small and screen-centered so only wrist/finger
    # motion is needed — no reaching or arm swinging.
    TYPES = {
        1: dict(label="Wrist & Finger Precision", shapes=["wave", "circle", "zigzag"],
                box_w_frac=0.20, box_h_frac=0.10, tolerance=16, trial_time_cap=40,
                n_checkpoints=50, wave_cycles=4.0, zigzag_peaks=6, color=PAL["accent2"]),
        2: dict(label="Basic Shapes", shapes=["line", "circle", "square"],
                box_w_frac=0.50, box_h_frac=0.50, tolerance=65, trial_time_cap=35,
                n_checkpoints=40, wave_cycles=2.5, zigzag_peaks=5, color=PAL["accent"]),
        3: dict(label="Wavy & Bends", shapes=["zigzag", "wave", "square"],
                box_w_frac=0.50, box_h_frac=0.50, tolerance=45, trial_time_cap=30,
                n_checkpoints=55, wave_cycles=2.5, zigzag_peaks=5, color=PAL["warn"]),
        4: dict(label="Complex", shapes=["star", "wave", "zigzag"],
                box_w_frac=0.42, box_h_frac=0.42, tolerance=28, trial_time_cap=28,
                n_checkpoints=70, wave_cycles=3.5, zigzag_peaks=7, color=PAL["danger"]),
    }
    KEY_TO_TYPE = {ord('1'): 1, ord('2'): 2, ord('3'): 3, ord('4'): 4}

    current_type = default_type

    # ── ArUco setup (compatible with both old and new OpenCV APIs) ─────────
    ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50
    MARKER_ID     = 0

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    if hasattr(cv2.aruco, "ArucoDetector"):
        aruco_params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

        def detect_markers(gray):
            corners, ids, _ = detector.detectMarkers(gray)
            return corners, ids
    else:  # legacy OpenCV (<4.7)
        aruco_params = cv2.aruco.DetectorParameters_create()

        def detect_markers(gray):
            corners, ids, _ = cv2.aruco.detectMarkers(
                gray, aruco_dict, parameters=aruco_params)
            return corners, ids

    # ── Camera ───────────────────────────────────────────────────────────
    # Camera pinned to index 1 -- confirmed via diagnostic to be the actual
    # USB webcam on this setup. Backends are validated with an actual
    # read(), not just isOpened() -- some backends (MSMF, CAP_ANY) can
    # report isOpened()=True while never delivering a single frame.
    import time as _time
    _BACKENDS_TO_TRY = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    cap = None
    for backend in _BACKENDS_TO_TRY:
        cap = cv2.VideoCapture(1, backend)
        if cap.isOpened():
            _ok, _frame = cap.read()
            if (_ok and _frame is not None and _frame.ndim == 3
                    and _frame.shape[2] == 3 and _frame.shape[0] > 0
                    and _frame.shape[1] > 0):
                break
        cap.release()
        _time.sleep(0.3)
    else:
        cap = None
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(
            "Could not open the webcam (index 1). Check that it's plugged in, "
            "not in use by another application, and allowed under Windows camera "
            "privacy settings."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    # Bounds how long we'll wait for frames once opened, so a camera that
    # opens but never delivers frames raises a clear error instead of
    # spinning the main loop forever.
    CAMERA_STALL_LIMIT = 150   # ~5s of consecutive failed reads at 30fps
    consecutive_fail_count = 0

    cv2.namedWindow("AR Pen Tracing", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("AR Pen Tracing",
                           cv2.WND_PROP_FULLSCREEN,
                           cv2.WINDOW_FULLSCREEN)

    def txt(img, s, x, y, scale=0.9, col=(255, 255, 255), thick=2):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_DUPLEX,
                    scale, col, thick, cv2.LINE_AA)

    def panel(img, x, y, w, h, color=PAL["panel_bg"], alpha=0.6, accent=None):
        """Translucent HUD card, optionally with a colored top accent stripe."""
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
        if accent is not None:
            cv2.rectangle(img, (x, y), (x + w, y + 4), accent, -1)

    # ── Shape/template generators ───────────────────────────────────────
    # All shapes are centered on the same fixed screen point (cx, cy) — the
    # "writing zone" — regardless of type, only the box size changes. This
    # keeps the patient reaching to one consistent spot every session.
    cx, cy = W // 2, H // 2 + 20
    MAX_BOX_W, MAX_BOX_H = int(W * 0.5), int(H * 0.5)  # for the backdrop only

    def shape_line(n, bw, bh, **kw):
        y = cy
        return [(int(cx - bw/2 + i * bw/(n-1)), y) for i in range(n)]

    def shape_circle(n, bw, bh, **kw):
        r = min(bw, bh) // 2
        return [(int(cx + r*math.cos(2*math.pi*i/n)),
                  int(cy + r*math.sin(2*math.pi*i/n))) for i in range(n)]

    def shape_square(n, bw, bh, **kw):
        pts = []
        x0, y0 = cx - bw//2, cy - bh//2
        x1, y1 = cx + bw//2, cy + bh//2
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        per_side = max(2, n // 4)
        for i in range(4):
            ax, ay = corners[i]
            bx, by = corners[i+1]
            for j in range(per_side):
                t = j / per_side
                pts.append((int(ax + (bx-ax)*t), int(ay + (by-ay)*t)))
        return pts

    def shape_zigzag(n, bw, bh, peaks=5, **kw):
        pts = []
        x0, x1 = cx - bw//2, cx + bw//2
        top, bot = cy - bh//2, cy + bh//2
        for i in range(n):
            t = i / (n - 1)
            x = x0 + t * (x1 - x0)
            phase = (t * peaks) % 1.0
            y = top + (bot - top) * phase if int(t * peaks) % 2 == 0 else bot - (bot - top) * phase
            pts.append((int(x), int(y)))
        return pts

    def shape_wave(n, bw, bh, cycles=2.5, **kw):
        amp = bh // 2
        pts = []
        x0, x1 = cx - bw//2, cx + bw//2
        for i in range(n):
            t = i / (n - 1)
            x = x0 + t * (x1 - x0)
            y = cy + amp * math.sin(2*math.pi*cycles*t)
            pts.append((int(x), int(y)))
        return pts

    def shape_star(n, bw, bh, **kw):
        outer = min(bw, bh) // 2
        inner = outer * 0.45
        pts_outer, pts_inner = [], []
        for i in range(5):
            ang = -math.pi/2 + i * 2*math.pi/5
            pts_outer.append((cx + outer*math.cos(ang), cy + outer*math.sin(ang)))
        for i in range(5):
            ang = -math.pi/2 + (i + 0.5) * 2*math.pi/5
            pts_inner.append((cx + inner*math.cos(ang), cy + inner*math.sin(ang)))
        verts = []
        for i in range(5):
            verts.append(pts_outer[i])
            verts.append(pts_inner[i])
        verts.append(pts_outer[0])
        pts = []
        per_seg = max(2, n // len(verts))
        for i in range(len(verts) - 1):
            ax, ay = verts[i]
            bx, by = verts[i+1]
            for j in range(per_seg):
                t = j / per_seg
                pts.append((int(ax + (bx-ax)*t), int(ay + (by-ay)*t)))
        return pts

    SHAPE_FUNCS = {
        "line": shape_line, "circle": shape_circle, "square": shape_square,
        "zigzag": shape_zigzag, "wave": shape_wave, "star": shape_star,
    }

    def build_shape(name, type_cfg, n):
        fn = SHAPE_FUNCS.get(name, shape_line)
        bw = int(W * type_cfg["box_w_frac"])
        bh = int(H * type_cfg["box_h_frac"])
        return fn(n, bw, bh,
                  cycles=type_cfg["wave_cycles"], peaks=type_cfg["zigzag_peaks"])

    # ── Calibration state ───────────────────────────────────────────────
    calibrated       = False
    calib_offset     = None   # (frac_x, frac_y) in marker-local basis
    calib_hold_start = None
    CALIB_POINT      = (cx, cy - MAX_BOX_H // 2 - 100)
    CALIB_HOLD_TIME  = 1.5
    CALIB_RADIUS     = 90

    def get_marker_frame(gray):
        """Detect marker; return (origin, basis_x, basis_y, center, corners) or None."""
        corners, ids = detect_markers(gray)
        if ids is None:
            return None
        for c, mid in zip(corners, ids.flatten()):
            if mid == MARKER_ID:
                pts = c[0]  # 4x2: TL, TR, BR, BL
                origin  = pts[0]
                basis_x = pts[1] - pts[0]
                basis_y = pts[3] - pts[0]
                center  = pts.mean(axis=0)
                return origin, basis_x, basis_y, center, pts
        return None

    def pen_tip_from_frame(frame_info, offset):
        origin, basis_x, basis_y, center, pts = frame_info
        fx, fy = offset
        tip = origin + fx * basis_x + fy * basis_y
        return int(tip[0]), int(tip[1])

    # ── Session state ────────────────────────────────────────────────────
    trials = []           # list of dicts per completed/timed-out trial
    trace_points = []     # current trial's traced pen path (for drawing + jerk calc)
    score = 0
    total_checkpoints_hit = 0

    def pick_shape_for(type_id):
        return random.choice(TYPES[type_id]["shapes"])

    trial_type_id     = current_type
    trial_shape_name  = pick_shape_for(trial_type_id)
    trial_checkpoints = build_shape(trial_shape_name, TYPES[trial_type_id], TYPES[trial_type_id]["n_checkpoints"])
    trial_idx         = 0
    trial_start_time  = None
    trial_active      = False  # becomes True once pen reaches checkpoint 0

    prev_pen_pos = None
    prev_vel     = None
    jerk_samples = []

    start_time = time.time()
    aborted    = False
    prev_frame_time = 0

    # Transient on-screen message shown briefly whenever a trial ends, so a
    # timeout (or a completion) is always visible feedback rather than the
    # shape silently swapping out from under the patient.
    flash_message  = None
    flash_until    = 0.0
    FLASH_DURATION = 1.4

    def new_trial():
        nonlocal trial_type_id, trial_shape_name, trial_checkpoints, trial_idx
        nonlocal trial_start_time, trial_active, trace_points, prev_pen_pos, prev_vel
        trial_type_id     = current_type
        cfg               = TYPES[trial_type_id]
        trial_shape_name  = pick_shape_for(trial_type_id)
        trial_checkpoints = build_shape(trial_shape_name, cfg, cfg["n_checkpoints"])
        trial_idx         = 0
        trial_start_time  = None
        trial_active       = False
        trace_points.clear()
        prev_pen_pos = None
        prev_vel     = None

    def finish_trial(reason="completed"):
        nonlocal jerk_samples, flash_message, flash_until
        hit = trial_idx
        total = len(trial_checkpoints)
        elapsed_trial = (time.time() - trial_start_time) if trial_start_time else 0.0
        completion_pct = (hit / total) * 100 if total else 0.0
        avg_jerk = float(np.mean(jerk_samples)) if jerk_samples else 0.0
        trials.append({
            "type": trial_type_id, "shape": trial_shape_name,
            "hit": hit, "total": total, "completion_pct": completion_pct,
            "time": elapsed_trial, "avg_jerk": avg_jerk,
        })
        jerk_samples = []
        if reason == "completed":
            flash_message = ("Shape Complete!", PAL["success"])
        else:
            flash_message = (f"Time's up -- {completion_pct:.0f}% traced, new shape", PAL["warn"])
        flash_until = time.time() + FLASH_DURATION
        new_trial()

    def switch_type(new_id):
        nonlocal current_type
        current_type = new_id
        new_trial()  # discard in-progress trial without logging it as an attempt

    # ── Main loop ────────────────────────────────────────────────────────
    while True:
        ok, raw = cap.read()
        frame_valid = (ok and raw is not None and raw.ndim == 3
                       and raw.shape[2] == 3 and raw.shape[0] > 0 and raw.shape[1] > 0)
        if not frame_valid:
            consecutive_fail_count += 1
            if consecutive_fail_count > CAMERA_STALL_LIMIT:
                cap.release()
                cv2.destroyAllWindows()
                raise RuntimeError(
                    "Webcam stopped delivering frames. Try reconnecting it and "
                    "starting the session again."
                )
            continue
        consecutive_fail_count = 0
        raw = cv2.resize(raw, (W, H))

        # IMPORTANT: detect the marker on the UN-flipped frame. ArUco tags are
        # not mirror-symmetric, so running detection on a horizontally flipped
        # image causes the dictionary lookup to fail even when the marker is
        # clearly visible. We detect first, then mirror the coordinates to
        # match the flipped image we actually show the patient.
        gray_raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        frame_info_raw = get_marker_frame(gray_raw)

        img = cv2.flip(raw, 1)  # mirrored view for display

        elapsed = time.time() - start_time
        if calibrated and elapsed >= duration:
            break

        frame_info = None
        if frame_info_raw is not None:
            _, _, _, _, pts_raw = frame_info_raw
            pts = np.array([[W - 1 - p[0], p[1]] for p in pts_raw], dtype=np.float32)
            origin  = pts[0]
            basis_x = pts[1] - pts[0]
            basis_y = pts[3] - pts[0]
            center  = pts.mean(axis=0)
            frame_info = (origin, basis_x, basis_y, center, pts)

        if frame_info is not None:
            origin, basis_x, basis_y, center, pts = frame_info
            poly = pts.astype(int).reshape(-1, 1, 2)
            cv2.polylines(img, [poly], True, PAL["yellow"], 2)

        # ── Calibration phase ────────────────────────────────────────────
        if not calibrated:
            panel(img, W//2 - 480, 30, 960, 110, accent=PAL["accent"])
            txt(img, "Hold your PEN TIP steady on the yellow circle",
                W//2 - 430, 80, 1.0, PAL["yellow"])
            txt(img, "(or press SPACE once aligned)",
                W//2 - 260, 118, 0.7, PAL["white"])

            cv2.circle(img, CALIB_POINT, CALIB_RADIUS, PAL["yellow"], 3)
            cv2.circle(img, CALIB_POINT, 6, PAL["yellow"], -1)

            if frame_info is not None:
                dist_to_target = np.hypot(center[0]-CALIB_POINT[0], center[1]-CALIB_POINT[1])
                if dist_to_target < CALIB_RADIUS + 40:
                    if calib_hold_start is None:
                        calib_hold_start = time.time()
                    held = time.time() - calib_hold_start
                    bar_w = int(220 * min(1.0, held / CALIB_HOLD_TIME))
                    bx, by = W//2-110, H//2+H//4
                    panel(img, bx, by, 220, 26, accent=None)
                    cv2.rectangle(img, (bx, by), (bx + bar_w, by + 26), PAL["success"], -1)
                    if held >= CALIB_HOLD_TIME:
                        target = np.array(CALIB_POINT, dtype=float) - origin
                        Bmat = np.array([basis_x, basis_y]).T
                        try:
                            frac = np.linalg.solve(Bmat, target)
                            calib_offset = (float(frac[0]), float(frac[1]))
                            calibrated = True
                            start_time = time.time()
                            new_trial()
                        except np.linalg.LinAlgError:
                            calib_hold_start = None
                else:
                    calib_hold_start = None
            else:
                calib_hold_start = None
                panel(img, W//2 - 320, H - 110, 640, 50, accent=PAL["danger"])
                txt(img, "Show the pen marker to the camera",
                    W//2 - 290, H - 78, 0.8, PAL["warn"])

            cv2.imshow("AR Pen Tracing", img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                aborted = True
                break
            if key == 32 and frame_info is not None:  # SPACE manual calibrate
                target = np.array(CALIB_POINT, dtype=float) - origin
                Bmat = np.array([basis_x, basis_y]).T
                try:
                    frac = np.linalg.solve(Bmat, target)
                    calib_offset = (float(frac[0]), float(frac[1]))
                    calibrated = True
                    start_time = time.time()
                    new_trial()
                except np.linalg.LinAlgError:
                    pass
            continue

        # ── Tracing phase ────────────────────────────────────────────────
        cfg = TYPES[trial_type_id]
        tolerance      = cfg["tolerance"]
        trial_time_cap = cfg["trial_time_cap"]
        type_color     = cfg["color"]

        # persistent "writing zone" backdrop, sized to the largest possible
        # box, so the target area always appears in the same place
        bx0, by0 = cx - MAX_BOX_W//2 - 30, cy - MAX_BOX_H//2 - 30
        bx1, by1 = cx + MAX_BOX_W//2 + 30, cy + MAX_BOX_H//2 + 30
        overlay = img.copy()
        cv2.rectangle(overlay, (bx0, by0), (bx1, by1), (50, 45, 40), -1)
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (90, 85, 80), 1)

        pen_pos = None
        if frame_info is not None and calib_offset is not None:
            pen_pos = pen_tip_from_frame(frame_info, calib_offset)
            cv2.circle(img, pen_pos, 12, (0, 100, 255), -1)
            cv2.circle(img, pen_pos, 14, PAL["white"], 2)

        # draw template (ghost path), with hit checkpoints highlighted
        for i, p in enumerate(trial_checkpoints):
            col = PAL["success"] if i < trial_idx else (130, 130, 130)
            cv2.circle(img, p, 4, col, -1)
        if len(trial_checkpoints) > 1:
            cv2.polylines(img, [np.array(trial_checkpoints, dtype=np.int32)],
                          False, (100, 100, 100), 1)

        # start point highlight before trial becomes active
        if not trial_active and trial_checkpoints:
            cv2.circle(img, trial_checkpoints[0], tolerance, type_color, 2)

        if pen_pos is not None:
            if not trial_active:
                d0 = np.hypot(pen_pos[0]-trial_checkpoints[0][0],
                              pen_pos[1]-trial_checkpoints[0][1])
                if d0 < tolerance:
                    trial_active = True
                    trial_start_time = time.time()
                    trial_idx = 1
                    total_checkpoints_hit += 1
                    score += 10
            else:
                # Lookahead forgiveness for fast movement that skips slightly
                # past the exact next checkpoint -- but kept SHORT (2, not 4)
                # and skip-ahead matches require a tighter tolerance than the
                # immediate next checkpoint. A wide lookahead + equal
                # tolerance let a shape's bend/loop bring a checkpoint 3-4
                # indices ahead spatially close to the pen, which could
                # wrongly jump straight to the final checkpoint and end the
                # trial early on curved shapes.
                window = trial_checkpoints[trial_idx: trial_idx + 2]
                for k, cp in enumerate(window):
                    d = np.hypot(pen_pos[0]-cp[0], pen_pos[1]-cp[1])
                    effective_tolerance = tolerance if k == 0 else tolerance * 0.6
                    if d < effective_tolerance:
                        trial_idx += (k + 1)
                        total_checkpoints_hit += 1
                        score += 10
                        break

                trace_points.append(pen_pos)

                if prev_pen_pos is not None:
                    vel = (pen_pos[0]-prev_pen_pos[0], pen_pos[1]-prev_pen_pos[1])
                    if prev_vel is not None:
                        jerk = math.hypot(vel[0]-prev_vel[0], vel[1]-prev_vel[1])
                        jerk_samples.append(jerk)
                    prev_vel = vel
                prev_pen_pos = pen_pos

                if trial_idx >= len(trial_checkpoints):
                    score += 20  # completion bonus
                    finish_trial(reason="completed")
                elif trial_start_time and (time.time() - trial_start_time) > trial_time_cap:
                    finish_trial(reason="timeout")

        if len(trace_points) > 1:
            cv2.polylines(img, [np.array(trace_points, dtype=np.int32)],
                          False, (0, 200, 255), 3)

        # ── Flash message: shown briefly whenever a trial ends (completed
        # or timed out), so the shape swap is always explained, never silent.
        if flash_message and time.time() < flash_until:
            msg_text, msg_col = flash_message
            (tw, th), _ = cv2.getTextSize(msg_text, cv2.FONT_HERSHEY_DUPLEX, 1.1, 3)
            panel(img, W//2 - tw//2 - 30, cy - 160, tw + 60, 70, accent=msg_col)
            txt(img, msg_text, W//2 - tw//2, cy - 115, 1.1, msg_col, 3)
        else:
            flash_message = None

        # ── HUD: top-left stats card ──────────────────────────────────────
        panel(img, 20, 20, 340, 210, accent=type_color)
        txt(img, f"Type {trial_type_id}: {cfg['label']}", 36, 55, 0.68, type_color)
        txt(img, f"Shape: {trial_shape_name}", 36, 92, 0.85, PAL["white"])
        txt(img, f"Score: {score}", 36, 130, 0.85, PAL["success"])
        txt(img, f"Trials done: {len(trials)}", 36, 165, 0.75, PAL["accent"])
        time_left = max(0, int(duration - elapsed))
        txt(img, f"Time left: {time_left}s", 36, 200, 0.75, PAL["danger"])

        # ── HUD: type-tab strip (top-center) ───────────────────────────────
        tab_w, tab_h, gap = 190, 46, 10
        total_tab_w = tab_w * 4 + gap * 3
        tx0 = W//2 - total_tab_w//2
        ty0 = 20
        for i in range(1, 5):
            tcfg = TYPES[i]
            x = tx0 + (i-1) * (tab_w + gap)
            active = (i == trial_type_id)
            bg = tcfg["color"] if active else (55, 50, 45)
            alpha = 0.85 if active else 0.45
            overlay = img.copy()
            cv2.rectangle(overlay, (x, ty0), (x + tab_w, ty0 + tab_h), bg, -1)
            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
            label_col = PAL["white"] if active else PAL["subtext"]
            txt(img, f"{i}: {tcfg['label']}", x + 10, ty0 + 31, 0.52, label_col, 1)

        if pen_pos is None:
            panel(img, W//2 - 260, H - 110, 520, 50, accent=PAL["danger"])
            txt(img, "Pen marker not visible", W//2 - 220, H - 78, 0.8, PAL["warn"])

        # ── HUD: bottom progress + hint bar ─────────────────────────────────
        bar_w = int((elapsed / duration) * (W - 80))
        panel(img, 40, H - 70, W - 80, 26, accent=None)
        cv2.rectangle(img, (40, H - 70), (40 + bar_w, H - 44), PAL["success"], -1)
        txt(img, "1-4 = shape type   r = recalibrate   ESC = exit",
            20, H - 82, 0.6, PAL["subtext"], 1)

        curr_frame_time = time.time()
        inst_fps = 1 / (curr_frame_time - prev_frame_time) if prev_frame_time else 0
        prev_frame_time = curr_frame_time
        txt(img, f"FPS {int(inst_fps)}", W - 140, H - 82, 0.6, PAL["accent2"])

        cv2.imshow("AR Pen Tracing", img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            aborted = True
            break
        if key == ord('r'):
            calibrated = False
            calib_offset = None
            calib_hold_start = None
        elif key in KEY_TO_TYPE:
            switch_type(KEY_TO_TYPE[key])

    # if a trial was mid-way when time ran out, log it as a timed-out trial
    if calibrated and trial_active and trial_idx < len(trial_checkpoints):
        finish_trial()

    cap.release()
    cv2.destroyAllWindows()

    # ── Metrics ──────────────────────────────────────────────────────────
    if trials:
        completion_pcts = [t["completion_pct"] for t in trials]
        jerks           = [t["avg_jerk"] for t in trials if t["avg_jerk"] > 0]

        accuracy = float(np.mean(completion_pcts))              # 0-100
        avg_response_time = float(np.mean([t["time"] / max(t["hit"], 1) for t in trials]))
        elapsed_total = max(time.time() - start_time, 1)
        speed = total_checkpoints_hit / elapsed_total            # checkpoints/sec

        avg_jerk = float(np.mean(jerks)) if jerks else 0.0
        # Smoothness score: lower jerk -> higher score. 40px/frame^2 chosen as a
        # rough "very tremorous" reference point; this is a relative progress
        # indicator, not a clinical tremor measurement.
        smoothness = max(0.0, 100.0 - min(avg_jerk, 40.0) / 40.0 * 100.0)

        motor_score = (accuracy * 0.4) + (smoothness * 0.4) + (speed * 20)
    else:
        accuracy = 0.0
        avg_response_time = 0.0
        motor_score = 0.0

    # Optional CSV log (module-local, mirrors other games' local logging)
    try:
        import csv as _csv
        with open("rehab_progress.csv", "a", newline="") as f:
            w = _csv.writer(f)
            w.writerow([
                datetime.now(), "PenTracing", level,
                score, round(accuracy, 2),
                round(avg_response_time, 2), round(motor_score, 2)
            ])
    except Exception:
        pass

    return score, accuracy, avg_response_time, motor_score
