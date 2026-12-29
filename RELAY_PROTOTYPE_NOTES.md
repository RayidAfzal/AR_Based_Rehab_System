# Relay prototype (no stimulator, no EMG) - run notes, 2026-10-12

What it does: when a target exists and the hand is outside the dead zone, the relay for the direction
towards the target switches on at once (intent fixed True, no stall wait). It switches off when the hand
reaches the target. Opposite directions are exclusive (planner, controller, firmware). Nothing moves.

## 1. Wiring (ESP32 + HL-52S, 4 channels = 2 boards)
| Channel | mask bit | ESP32 pin | Relay board input |
| --- | --- | --- | --- |
| left  | 0 | GPIO16 | board A IN1 |
| right | 1 | GPIO17 | board A IN2 |
| up    | 2 | GPIO18 | board B IN1 (4-direction only) |
| down  | 3 | GPIO19 | board B IN2 (4-direction only) |
- GND of ESP32 to GND of both boards. Boards powered from 5 V (VIN/USB), jumper JD-VCC/VCC fitted.
- If a relay is on at idle with the jumper fitted: remove it, VCC from 3.3V, JD-VCC from 5V (see Context_v4).
- Relay load side: COM + NO only. For now nothing is connected there (LED/click only).
- Flash `relay_controller.ino` (sketch folder must be named `relay_controller/`). `ACTIVE_LOW = true` is the guess.

## 2. Bench test
`python bench_test.py --backend serial --port COMx --channels left right`  (add `up down` for 4)
Order: 1 idle check -> 2 click test -> 7 exclusivity -> 5 watchdog -> 6 limit. Polarity lives in the .ino
(`--active-high` is gpio only). Idle check fails = flip ACTIVE_LOW or fix the jumper, reflash.

## 3. Game
`claude/game_balloon_rehab_fes.py` (in the project) = `game_balloon_rehab.py` plus six `# FES` blocks (drop-in, same function name; copy it next to your game files and diff against your original).
Put `fes_assist/` next to it. Settings via environment: `FES_DIRS=2|4`, `FES_BACKEND=sim|serial`,
`FES_PORT=COMx`, `FES_DEADZONE_PX=55`, `FES_LOG_DIR=.`.
Keys: F1 arm/disarm, F2 e-stop (latched), F3 reset (stays disarmed). Never arms by itself.
Target = nearest target-colour balloon (sticky), or the basket while a balloon is held.
Why Balloon and not Laser Slice: Laser Slice is aimed by wrist tilt from a fixed spot, so there is no
hand-to-target travel for a relay to assist.

## 4. Indicator and logs
Panel (left, mid-height): state, arrows (green = relay on, orange = wanted but refused), distance, reason;
green edge bar on the active side; ring + line hand -> target (red while a relay is on). Sim click when sim.
`fes_log_<time>.csv`: one row per change (state, reason, wanted channel, relay mask, target kind) with hand,
target, distance. `fes_ctrl_<time>.csv`: controller on/off/blocked events (max_pulse, resting, interlock...).

## 5. Behaviour to expect / not verified
- Safety limits are kept (max_pulse 1.5 s, rest 1 s, duty 40 %/30 s), so a long approach is pulses:
  on -> `limit:max_pulse` -> resting -> on. "Off when reached" still holds.
- 2 directions only use the horizontal offset; the relay drops out once |dx| is under half the dead zone.
- Tested: 41 unit tests, firmware logic compiled and run on the PC with an Arduino stub
  (`host_fw/`), the real game run headless with a fake camera/MediaPipe and a simulated patient.
- NOT tested: real ESP32 flash, real relay polarity, real serial link, real camera/MediaPipe, the F1-F3 keys
  on a real keyboard, 1920x1080 fullscreen layout (checked on a 1024x768 dummy display), the sim click sound.
