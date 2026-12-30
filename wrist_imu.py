"""Reads the ESP32 wrist IMU stream ("R,<roll>,P,<pitch>") in a background thread.

Usage in the game:
    imu = WristIMU(None, axis="R")  # None = auto-detect the ESP32 port, or pass "COM7"
    imu.zero()                      # call when the wrist is in its neutral pose
    a = imu.get_angle()             # degrees relative to neutral, or None if stale
Close the Arduino Serial Monitor first: only one program can hold COM7.
"""
import sys
import threading
import time

import serial
from serial.tools import list_ports

# USB-serial chips commonly found on ESP32 dev boards: CP210x, CH340, Espressif native USB, FTDI
_ESP_VIDS = {0x10C4, 0x1A86, 0x303A, 0x0403}


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def find_esp32_port():
    """Return the first serial port that looks like an ESP32 board, else None."""
    for p in list_ports.comports():
        if p.vid in _ESP_VIDS:
            return p.device
    return None


class WristIMU:
    def __init__(self, port=None, baud=115200, axis="R", sign=1.0,
                 alpha=0.3, stale_s=0.25):
        # port=None -> auto-detect (so the game works on any PC, not only when the board is COM7)
        if port is None:
            port = find_esp32_port()
        if port is None:
            raise serial.SerialException("No ESP32 serial port found")
        self.axis, self.sign, self.alpha, self.stale_s = axis, sign, alpha, stale_s
        self._raw = {"R": None, "P": None}
        self._smooth = None
        self._zero = 0.0
        self._t = 0.0
        self._lock = threading.Lock()
        self._run = True

        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, baud, 0.1
        self.ser.dtr = False          # avoid resetting the ESP32 on open (board-dependent)
        self.ser.rts = False
        self.ser.open()
        time.sleep(0.2)
        self.ser.reset_input_buffer()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._run:
            try:
                line = self.ser.readline().decode("ascii", errors="ignore").strip()
            except Exception:                  # port closed / USB unplugged -> data goes stale,
                break                          # get_angle() returns None and the game falls back
            p = line.split(",")
            if len(p) != 4 or p[0] != "R" or p[2] != "P":
                continue                      # ignores WHO_AM_I / READY / garbage lines
            try:
                vals = {"R": float(p[1]), "P": float(p[3])}
            except ValueError:
                continue
            with self._lock:
                self._raw = vals
                v = vals[self.axis]
                if self._smooth is None:
                    self._smooth = v
                else:                          # EMA that is safe across the +-180 wrap
                    self._smooth = wrap180(self._smooth + self.alpha * wrap180(v - self._smooth))
                self._t = time.time()

    def zero(self):
        """Declare the current pose as neutral (angle = 0)."""
        with self._lock:
            if self._smooth is not None:
                self._zero = self._smooth

    def wait_settled(self, window=1.0, tol=0.5, timeout=15.0):
        """Block until the angle has stayed within +-tol degrees for `window` seconds.
        Use before zero(): right after the ESP32 resets, the filter is still converging."""
        t_end = time.time() + timeout
        samples = []
        while time.time() < t_end:
            now = time.time()
            with self._lock:
                v, t = self._smooth, self._t
            if v is not None and now - t < self.stale_s:
                samples.append((now, v))
                samples = [(ts, x) for ts, x in samples if ts > now - window]
                if samples[-1][0] - samples[0][0] >= 0.9 * window:
                    if max(abs(wrap180(x - v)) for _, x in samples) < tol:
                        return True
            time.sleep(0.05)
        return False

    def get_angle(self):
        with self._lock:
            if self._smooth is None or time.time() - self._t > self.stale_s:
                return None                    # no/old data -> caller falls back to webcam
            return self.sign * wrap180(self._smooth - self._zero)

    def close(self):
        self._run = False
        self._thread.join(timeout=0.5)         # let the reader exit before the port goes away
        self.ser.close()


if __name__ == "__main__":
    # python wrist_imu.py [COMx]   (no argument = auto-detect the ESP32)
    imu = WristIMU(sys.argv[1] if len(sys.argv) > 1 else None, axis="R")
    print("Keep the sensor still while the filter settles...")
    ok = imu.wait_settled()                    # not a fixed delay: the filter needs time after a reset
    imu.zero()
    print("Zeroed." if ok else "Zeroed (angle never fully settled).",
          "Rotate the wrist (pronate/supinate); Ctrl+C to stop.")
    try:
        while True:
            print(f"angle = {imu.get_angle()}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        imu.close()
