/*
  relay_controller.ino - device-side safety for the FES relay board (ESP32 + HL-52S, 4 channels).

  Sketch folder must be named relay_controller/ for the Arduino IDE.
  Board: "ESP32 Dev Module" (any ESP32 core). Serial monitor not needed; the PC talks 115200 baud.

  Protocol from the PC:   M<hex mask>\n      "M1" = channel 0 on, "M2" = channel 1 on, "M0" = all off
  Channel / mask bit / ESP32 pin / relay board:
      bit0 LEFT   GPIO5   board A IN1
      bit1 RIGHT  GPIO18  board A IN2
      bit2 UP     GPIO19  board B IN1      (only needed for the 4-direction version)
      bit3 DOWN   GPIO21  board B IN2
  The PC sends the mask every control tick (~30 Hz) as a heartbeat.

  Safety enforced HERE, independent of the PC:
    - Watchdog: no valid message for WATCHDOG_MS -> every relay opens.
    - Opposite directions are exclusive (PARTNER[]): if a message requests both, NEITHER is energised;
      a channel only closes after its partner has been open for at least GAP_MS (break before make).
    - Max on-time per channel (MAX_ON_MS), then latched off until the PC sends that bit as 0.
    - Minimum rest between activations of the same channel (MIN_REST_MS).
    - At most MAX_ON_AT_ONCE channels on at the same time.
    - Optional hardware e-stop input (LOW = pressed): all relays open and stay open until reset.
  Wire the relay NORMALLY-OPEN (COM + NO) so that a dead/unpowered board = no stimulation.
  This does not replace the physical kill switch in the pad lead.

  Onboard LED (GPIO2) is on while any relay is energised.

  HL-52S + ESP32 (3.3 V logic): see Context_v4. With the JD-VCC jumper fitted the board is driven from
  5 V; a 3.3 V HIGH may not fully switch the optocoupler off (relay stays on / LED dim). Run the idle
  check in bench_test.py FIRST. If any relay is on at idle: remove the jumper, power VCC from 3.3V and
  JD-VCC from 5V, and/or flip ACTIVE_LOW.
*/
#include <Arduino.h>
#include <stdlib.h>

// ---- CHANGE THESE TO MATCH YOUR WIRING ---------------------------------------------------
const uint8_t PINS[] = {5, 18, 19, 21};   // bit0..bit3 = left, right, up, down (A IN1, A IN2, B IN1, B IN2)
const int8_t PARTNER[] = {1, 0, 3, 2};    // exclusive pair of each channel, -1 = none
const bool ACTIVE_LOW = true;             // HL-52S is normally active-LOW: confirm with the click test
const int8_t ESTOP_PIN = -1;              // e.g. 4 (INPUT_PULLUP, button to GND). -1 = unused
const int8_t LED_PIN = 2;                 // onboard LED on most ESP32 dev boards, -1 = unused

// ---- LIMITS (keep these at or below the limits in fes_output.py) --------------------------
const unsigned long WATCHDOG_MS = 250;
const unsigned long MAX_ON_MS = 2000;
const unsigned long MIN_REST_MS = 500;
const unsigned long GAP_MS = 150;         // partner must be open this long before a channel closes
const uint8_t MAX_ON_AT_ONCE = 1;
// -------------------------------------------------------------------------------------------

const uint8_t N = sizeof(PINS);
bool isOn[8];
bool latched[8];                       // tripped by MAX_ON_MS; cleared when the PC asks for 0
unsigned long onSince[8];
unsigned long offAt[8];
uint8_t desired = 0;
unsigned long lastMsg = 0;
char buf[12];
uint8_t len = 0;
bool estopLatched = false;

void drive(uint8_t i, bool on) {
  bool level = on ? !ACTIVE_LOW : ACTIVE_LOW;   // true = HIGH
  digitalWrite(PINS[i], level ? HIGH : LOW);
}

void setup() {
  for (uint8_t i = 0; i < N; i++) {
    digitalWrite(PINS[i], ACTIVE_LOW ? HIGH : LOW);   // off level BEFORE making it an output
    pinMode(PINS[i], OUTPUT);
    drive(i, false);
    offAt[i] = millis();
  }
  if (ESTOP_PIN >= 0) pinMode(ESTOP_PIN, INPUT_PULLUP);
  if (LED_PIN >= 0) { pinMode(LED_PIN, OUTPUT); digitalWrite(LED_PIN, LOW); }
  Serial.begin(115200);
  lastMsg = millis();
}

void parseLine() {
  if (len >= 2 && buf[0] == 'M') {
    buf[len] = 0;
    desired = (uint8_t)(strtoul(buf + 1, NULL, 16) & ((1u << N) - 1));
    lastMsg = millis();
  }
  len = 0;
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') parseLine();
    else if (len < sizeof(buf) - 1) buf[len++] = c;
    else len = 0;                                      // overflow: drop the line
  }

  unsigned long now = millis();
  if (ESTOP_PIN >= 0 && digitalRead(ESTOP_PIN) == LOW) estopLatched = true;
  uint8_t req = desired;
  if (estopLatched || (now - lastMsg) > WATCHDOG_MS) req = 0;

  // a request for both channels of an exclusive pair energises neither
  for (uint8_t i = 0; i < N; i++) {
    int8_t p = PARTNER[i];
    if (p >= 0 && ((req >> i) & 1) && ((req >> p) & 1)) { req &= ~(1u << i); req &= ~(1u << p); }
  }

  uint8_t count = 0;
  for (uint8_t i = 0; i < N; i++) if (isOn[i]) count++;

  // pass 1: switch OFF first (break before make)
  for (uint8_t i = 0; i < N; i++) {
    bool want = (req >> i) & 1;
    if (!want) latched[i] = false;
    if (isOn[i] && (!want || (now - onSince[i]) > MAX_ON_MS)) {
      if (want) latched[i] = true;                     // timed out while still requested
      isOn[i] = false;
      offAt[i] = now;
      drive(i, false);
      count--;
    }
  }
  // pass 2: switch ON, only if the partner is open and has been for GAP_MS
  for (uint8_t i = 0; i < N; i++) {
    bool want = (req >> i) & 1;
    if (isOn[i] || !want || latched[i]) continue;
    if ((now - offAt[i]) < MIN_REST_MS || count >= MAX_ON_AT_ONCE) continue;
    int8_t p = PARTNER[i];
    if (p >= 0 && (isOn[p] || (now - offAt[p]) < GAP_MS)) continue;
    isOn[i] = true;
    onSince[i] = now;
    drive(i, true);
    count++;
  }

  if (LED_PIN >= 0) digitalWrite(LED_PIN, count > 0 ? HIGH : LOW);
}
