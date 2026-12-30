LATEST FILES - replace your old ones with these (the 11 Oct versions are outdated)

Put in your project folder (next to your games):
  game_finger_touch_fes.py

Put in your fes_assist/ folder (replace the old files, say yes to overwrite):
  fes_output.py, assist_planner.py, bench_test.py            <- replace old
  fes_game_hook.py, fes_cv_overlay.py                        <- new
  firmware/relay_controller/relay_controller.ino             <- replace old (pins 16,17,18,19), then RE-FLASH the ESP32

You do NOT need to replace test_fes.py or fes_sim_demo.py for the demo.

Run without hardware:   python game_finger_touch_fes.py Medium
Run with the ESP32 (Command Prompt):
    set FES_BACKEND=serial
    set FES_PORT=COM5
    set FES_DIRS=4
    python game_finger_touch_fes.py Medium
Keys: A arm/disarm   E e-stop   R reset   1-4 finger   ESC exit.   Relays never switch before you press A.
