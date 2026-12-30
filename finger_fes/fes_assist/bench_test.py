"""
bench_test.py - hardware bring-up for the relay board. NEVER with electrodes on a person.

  python bench_test.py --backend sim                                   # dry run, no hardware
  python bench_test.py --backend serial --port COM5                    # ESP32, 2 directions (left right)
  python bench_test.py --backend serial --port COM5 --channels left right up down
  python bench_test.py --backend gpio --pins 17 27 --channels left right     (Raspberry Pi)

Stage A: relay board only (no stimulator). Listen for the clicks / watch the relay LEDs.
   1 = IDLE CHECK first (all relays commanded OFF: nothing may click or light up)
   2 = click test, asks you per channel (also tells you if the polarity is wrong)
   7 = exclusivity test (opposite directions must never be on together)
Stage B: stimulator + 500 ohm resistor load in place of the pads, dial at ZERO first.
Nothing starts until you type ARM.

Polarity: with --backend serial the polarity (ACTIVE_LOW) is set in relay_controller.ino, NOT here.
`--active-high` only affects the gpio backend. Wrong polarity shows up in the idle check.
"""
from __future__ import annotations

import argparse
import time

from fes_output import SafetyLimits, StimController, make_backend

BENCH_LIMITS = SafetyLimits(max_pulse_s=2.0, min_rest_s=0.05, max_session_on_s=300.0,
                            max_duty_in_window=1.0, max_simultaneous=1)

PAIRS = (("left", "right"), ("up", "down"))
RESULTS = []          # (test, channel, outcome) printed at the end and saved with the events


def record(test, ch, outcome):
    RESULTS.append((test, ch, outcome))


def ask(msg):
    return input(f"  {msg} [y/n] ").strip().lower().startswith("y")


def pause(msg):
    input(f"\n{msg}  [Enter]")


def hold(ctrl, seconds):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        ctrl.tick()
        time.sleep(0.02)


def idle_check(ctrl):
    print("  all relays are commanded OFF for 3 s. Watch the relay LEDs and listen.")
    ctrl.request(ctrl.channels[0], False)
    hold(ctrl, 3.0)
    if ask("Did ANY relay click or any relay LED light up?"):
        record("idle", "-", "FAIL: relay on at idle")
        print("  -> polarity is wrong or the ESP32 3.3 V HIGH does not switch the opto off.\n"
              "     Flip ACTIVE_LOW in relay_controller.ino and re-flash, or remove the JD-VCC jumper\n"
              "     (VCC from 3.3V, JD-VCC from 5V). Do NOT connect a stimulator until this passes.")
    else:
        record("idle", "-", "pass")
        print("  idle OK.")


def click_test(ctrl):
    for ch in ctrl.channels:
        print(f"  clicking '{ch}' 3 times (relay LED on = closed)...")
        for _ in range(3):
            ctrl.request(ch, True)
            hold(ctrl, 0.5)
            ctrl.request(ch, False)
            ctrl.tick()
            hold(ctrl, 0.4)
        ok = ask(f"Did '{ch}' click ON/OFF 3 times, and ONLY that relay?")
        record("click", ch, "pass" if ok else "FAIL")
        if not ok:
            print("  -> check wiring/pin for this channel; if ALL are inverted (on when it should be off) flip ACTIVE_LOW.")


def exclusivity_test(ctrl, backend):
    pairs = [p for p in PAIRS if all(c in ctrl.channels for c in p)]
    if not pairs:
        print("  needs channels named left/right (and up/down)")
        return
    for a, b in pairs:
        print(f"  [{a}/{b}] controller path: asking '{a}' then '{b}' immediately.")
        ctrl.limits = SafetyLimits(max_pulse_s=2.0, min_rest_s=0.05, max_duty_in_window=1.0,
                                   exclusive_groups=(tuple(p for p in pairs if a in p)[0],))
        ctrl.request(a, True)
        ok, why = ctrl.request(b, True)
        print(f"  second request -> accepted={ok} ({why}); expected False")
        record("exclusive-controller", f"{a}/{b}", "pass" if not ok else "FAIL")
        hold(ctrl, 0.4)
        ctrl.request(a, False)
        ctrl.tick()
        hold(ctrl, 0.4)
        ctrl.limits = BENCH_LIMITS
        # raw mask straight to the device (bypasses the controller) - only the firmware can stop this
        if hasattr(backend, "ser"):
            ia, ib = ctrl.index[a], ctrl.index[b]
            print(f"  [{a}/{b}] firmware path: sending raw mask with BOTH bits for 1.5 s.")
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                backend.write((1 << ia) | (1 << ib))
                time.sleep(0.03)
            backend.write(0)
            ok2 = ask(f"Did NEITHER '{a}' nor '{b}' close?")
            record("exclusive-firmware", f"{a}/{b}", "pass" if ok2 else "FAIL")
        else:
            print("  (firmware path needs --backend serial)")


def timing_test(ctrl):
    ch = ctrl.channels[0]
    n = 10
    print(f"  toggling '{ch}' {n} times: 0.5 s on / 0.5 s off. Watch the resistor with a scope/multimeter.")
    for _ in range(n):
        ctrl.request(ch, True)
        hold(ctrl, 0.5)
        ctrl.request(ch, False)
        hold(ctrl, 0.5)


def open_lead_hint():
    print("  Open-lead test (manual): with output running into the resistor, open the toggle\n"
          "  switch in one lead, then close it. Note: does the unit keep running, beep, pause, or\n"
          "  restart? Does it resume at the SET intensity or from zero? Write the answer down.")


def watchdog_test(ctrl, backend):
    ch = ctrl.channels[0]
    print(f"  turning '{ch}' ON, then deliberately going silent for 1.5 s (simulates a frozen program).")
    ctrl.request(ch, True)
    ctrl.tick()
    time.sleep(1.5)                       # no ticks = no heartbeat
    if hasattr(backend, "effective_mask"):
        print(f"  simulated device output after silence: mask={backend.effective_mask()} (expect 0)")
    else:
        ok = ask("The relay should have OPENED about 0.25 s after the last heartbeat. Did it?")
        record("watchdog", ch, "pass" if ok else "FAIL")
    ctrl.request(ch, False)
    ctrl.tick()


def limit_test(ctrl):
    ch = ctrl.channels[0]
    ctrl.limits = SafetyLimits(max_pulse_s=1.0, min_rest_s=0.05, max_duty_in_window=1.0)
    print(f"  asking '{ch}' to stay ON for 3 s; the controller must cut it at 1.0 s.")
    time.sleep(0.2)                                   # let the previous test's rest period pass
    ok, why = ctrl.request(ch, True)
    if not ok:
        print(f"  could not start the test ({why}); run it again")
        ctrl.limits = BENCH_LIMITS
        return
    t0 = time.monotonic()
    off_at = None
    while time.monotonic() - t0 < 3.0:
        ctrl.tick()
        if off_at is None and ch not in ctrl.on_channels():
            off_at = time.monotonic() - t0
        time.sleep(0.02)
    print(f"  cut off after {off_at:.2f} s" if off_at else "  NOT CUT OFF - STOP AND CHECK THE CODE")
    record("limit", ch, f"cut at {off_at:.2f}s" if off_at else "FAIL: not cut off")
    ctrl.limits = BENCH_LIMITS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="sim", choices=["sim", "serial", "gpio"])
    ap.add_argument("--port", default="")
    ap.add_argument("--pins", type=int, nargs="*", default=[])
    ap.add_argument("--channels", nargs="+", default=["left", "right"])
    ap.add_argument("--active-high", action="store_true",
                    help="gpio backend only: relay board switches ON with a HIGH signal "
                         "(for serial/ESP32 set ACTIVE_LOW in relay_controller.ino)")
    args = ap.parse_args()

    backend = make_backend(args.backend, len(args.channels), port=args.port, pins=args.pins,
                           active_low=not args.active_high)
    ctrl = StimController(backend, args.channels, BENCH_LIMITS)
    print("BENCH TEST - relay board / resistor load only. No electrodes on any person.")
    if input("Type ARM to continue: ").strip().upper() != "ARM":
        print("not armed; exiting")
        return
    ctrl.arm()
    try:
        while True:
            print("\n1 idle check   2 click test   3 timing   4 open-lead notes   5 watchdog   "
                  "6 limit   7 exclusivity   e e-stop   q quit")
            c = input("> ").strip().lower()
            if c == "1":
                idle_check(ctrl)
            elif c == "2":
                click_test(ctrl)
            elif c == "3":
                timing_test(ctrl)
            elif c == "4":
                open_lead_hint()
            elif c == "5":
                watchdog_test(ctrl, backend)
            elif c == "6":
                limit_test(ctrl)
            elif c == "7":
                exclusivity_test(ctrl, backend)
            elif c == "e":
                ctrl.estop()
                print("  e-stop latched; restart the script to continue")
                break
            elif c == "q":
                break
    finally:
        ctrl.close()
        ctrl.save_events("bench_events.csv")
        print("all relays off; events saved to bench_events.csv")
        if RESULTS:
            print("\nRESULTS")
            for test, ch, outcome in RESULTS:
                print(f"  {test:22s} {ch:12s} {outcome}")


if __name__ == "__main__":
    main()
