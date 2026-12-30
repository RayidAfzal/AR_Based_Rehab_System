# PROJECT CONTEXT UPDATE (v4): stimulator approach = relay-gated consumer/clinical TENS-EMS unit

Read after `Context_v3_Hardware_EMG_FES.md`. Where they conflict on HOW the stimulator is
integrated, this file wins (Context_v3 section 7 "buy a ready module with an external trigger"
and section 9 open item on the stimulator model).

## Decision (2026-10-11)
- Inspiration: a YouTuber's "neuromuscular aim assist" (screen -> YOLO -> Raspberry Pi -> 4 relays
  -> TENS/EMS unit -> pads on the arm). From his video: the stimulator runs at a preset intensity
  and relays gate which pad circuit is connected. Details of his wiring are NOT confirmed.
- Consumer/clinical TENS-EMS units have no data/trigger interface, and research stimulators with
  an API (Hasomed, Digitimer, g.tec, EGZOTech Stella BIO, Biotech Striker BRIO) are too expensive.
- So: use a cheap TENS/EMS unit left running at a hand-set intensity, with a relay in ONE pad
  lead per channel. Software decides only WHEN and WHICH channel, never intensity.
- 2 channels = 2 movements (e.g. wrist extension/flexion or grasp/release). Not finger-level.
- Limits to state honestly in the report: coarse movements, device-set timing/ramps, intensity set
  by hand, consumer unit not a medical rehab device (EMS "for healthy muscles" per iSTIM manual).

## Hardware update (2026-10-12)
- Controller: ESP32 (3.3 V logic). Arduino/Pi remain options.
- Relay boards: bought 4x HL-52S V1.0 2-channel boards (8 channels total): SRD-05VDC-SL-C relays
  (5 V coil, 10 A), PC817 optocouplers, JD-VCC/VCC/GND jumper fitted, header GND/IN1/IN2/VCC,
  3 screw terminals per relay (NC/COM/NO). Use COM + NO only.
- Trigger polarity not yet confirmed (probably active-LOW): do the click test (IN to GND vs VCC).
  Set ACTIVE_LOW in the firmware / `--active-high` in bench_test.py accordingly.
- ESP32 note: with the jumper fitted, a 3.3 V HIGH may not fully switch the opto off. If so, remove
  the jumper, power VCC from 3.3V and JD-VCC from 5V; change PINS in the firmware (e.g. 16, 17, 18, 19).
- Also have one single-channel relay (JQC3F-05VDC-C, transistor driven, no opto) as a bench spare.
- Test every board with the click test + COM-NO continuity before relying on it.
- No stimulator unit and no EMG sensor yet.

## Prototype plan without the stimulator (next)
- Skip intent (intent=True placeholder) and trigger the relay for the needed direction when a target
  appears and the hand has to move towards it. One relay per direction (2 now, up to 4 with two boards).
- Nothing moves physically; demonstrate relay switching (LED/click + on-screen indicator) based on
  hand position versus target position on screen. Log events to CSV.

## Stimulator candidates (all unverified until bench-tested)
- Borrowed clinical unit via college/physio (Chattanooga Intelect TENS Basic: dual isolated
  channels, 0-80 mA, 9 V battery, adjustable frequency and pulse duration) - first choice if available.
  The Intelect Mobile Ultrasound seen is NOT usable (ultrasound only).
- TENS 7000 Digital (2 ch, 100 mA, battery) on Amazon.in - Amazon.in listing says pulse rate 2-50 Hz,
  width 50-300 us; confirm a continuous/Normal mode on arrival (10-day return window).
- iStim EV-805 (4 ch, battery; manual checked) - not obtainable in India.
- Physiocare 4-channel TENS (mains powered, unknown brand, no certification shown) - prototype/bench
  only; extra caution for any use on a person (mains).

## What to check before buying (shop checklist)
>= 2 independent channels with own intensity; pulse rate adjustable to ~50 Hz; pulse width to
200-300 us; continuous mode (no forced ramp / on-off cycle); timer 30+ min or continuous; ~60 mA+
per channel; battery powered or certified clinical; standard 2 mm lead pins; written return policy.
Key test on a resistor load: does the output survive an open lead (relay opening/closing) mid-session
and resume at the set intensity? If it stops/pauses/errors, that unit is out.

## Safety position
- Bench first (resistor load). Any person-testing needs supervisor + college approval and a
  physiotherapist/doctor setting pad placement and maximum dial.
- Hardware kill switch in the pad lead, relay NO contacts, device-side watchdog in the firmware.
- RCD outlet if the unit is mains powered. No electrodes across chest, neck or head.

## Built so far (folder `fes_assist/`, tested in simulation only)
`fes_output.py`, `assist_planner.py`, `fes_sim_demo.py`, `bench_test.py`, `test_fes.py`,
`firmware/relay_controller/relay_controller.ino` (not compiled), `FES_RELAY_NOTES.md`.

## Open items
- Which unit is obtained; its open-lead behaviour; real latency.
- Which two movements first, pad placement, channel_map (physio).
- Intent source: keyboard placeholder now, EMG later; stimulation artifact vs EMG on the same limb.
- Compile and test the firmware on the ESP32; relay click test on all boards.
- Hook the runner into a game loop (not done; games not modified).
- Supervisor, college and doctor sign-off before any human test.
