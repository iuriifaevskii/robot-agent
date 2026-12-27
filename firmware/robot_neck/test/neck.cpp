// Run the actual sketch against fake UART, clock, GPIO and I2C.
#include "../robot_neck.ino"

void send(const std::string &bytes, const char *reply) {
  neckPort.input = bytes;
  neckPort.reply.clear();
  while (neckPort.available()) loop();
  assert(neckPort.reply == reply);
}

void testLockoutAndFraming() {
  setup();
  assert(oeHigh && !ready);
  send("N 1 S 0 0\nN 2 M 50 0\n", "E 1\nE 2\n");
  assert(oeHigh);
  neck::Calibration bad = {1400, 1402, 1600, false};
  ready = setupPwm(true, bad, TILT);
  assert(!ready);
  ready = setupPwm(true, PAN, bad);
  assert(!ready);
  send("N 1 S 0 0\nN 2 C 0 0\n", "E 1\nE 2\n");
  assert(oeHigh);
  ready = setupPwm(true, PAN, TILT);  // Simulate completed bench calibration.
  assert(ready && Wire.reg[0xfe] == 121 && Wire.reg[0xfd] == 16);
  send("N 1 M 20 0\nN 2 H 0 0\n", "E 1\nE 2\n");  // No S handshake.
  send("N 0 S 0 0\nN 2147483648 S 0 0\nN 7 H 0 1\nN 7 X 0 0\n", "");
  send("N 2147483647 S 0 0\nN 1 H 0 0\n", "A 2147483647\nA 1\n");
  send("N 2 M -101 0\nN 2 M 1 0!\nN 2 C 0 -1\nN 2 M 0 0\n", "");
  send(std::string(40, ' ') + "N 2 C 0 0\n", "");
  send(std::string("N 2 C 0 0") + '\0' + "\n", "");
  send("N 2 M 10", "");
  delay(60);
  send(" 0\n", "");
  assert(oeHigh);
}

void testMotionAndFault() {
  send("N 2 C 0 0\n", "A 2\n");
  assert(!oeHigh && Wire.pulse(0) == PAN.ticks(0) && Wire.pulse(1) == TILT.ticks(0));
  send("N 3 M 100 -100\n", "A 3\n");
  assert(motion.pose().pan == 2 && motion.pose().tilt == -2);
  send("N 3 M 100 -100\n", "E 3\n");
  for (int i = 0; i < 6; ++i) {
    delay(20);
    loop();
  }
  assert(Wire.pulse(0) > PAN.ticks(0) && Wire.pulse(1) < TILT.ticks(0));
  send("N 4 S 0 0\n", "A 4\n");
  delay(100);
  loop();
  assert(motion.pose().pan == 50);
  send("N 5 C 0 0\n", "A 5\n");
  assert(motion.pose().pan == 48);
  send("N 4 S 0 0\n", "E 4\n");  // Stops even with a stale sequence.
  delay(100);
  loop();
  assert(motion.pose().pan == 48);
  send("N 6 M 100 0\n", "E 6\n");
  send("N 10 S 0 0\nN 11 S 0 0\n", "A 10\nA 11\n");
  Wire.offline = true;
  send("N 12 H 0 0\n", "E 12\n");
  assert(oeHigh);
  Wire.offline = false;
  send("N 13 S 0 0\n", "E 13\n");  // Fault stays latched.
}

void testHeldPulseFault() {
  motion = neck::Motion();
  enabled = false;
  ready = setupPwm(true, PAN, TILT);
  send("N 1 S 0 0\nN 2 C 0 0\n", "A 1\nA 2\n");
  delay(neck::WATCHDOG_MS);
  loop();
  assert(!oeHigh);  // Lost UART holds position with a healthy PCA9685.
  Wire.reg[MODE2] |= 0x10;  // Unexpected inverted polarity during a hold.
  delay(HEALTH_MS);
  loop();
  assert(oeHigh && !ready);
}

void testRampAndReversal() {
  neck::Motion m;
  assert(m.accept({1, 'S', 0, 0}, 0));
  assert(m.accept({2, 'M', 100, -100}, 0));
  int last = 0;
  for (int i = 1; i <= 15; ++i) {
    int before = m.pose().pan;
    m.tick(i * 20);
    int step = m.pose().pan - before;
    assert(step >= 0 && step <= 10 && step - last <= 2 && last - step <= 2);
    assert(m.pose().pan == -m.pose().tilt);
    last = step;
  }
  assert(last == 0 && m.pose().pan == 100);
  assert(m.accept({3, 'M', 100, -100}, 300));
  for (int i = 1; i <= 5; ++i) assert(m.tick(300 + i * 20));
  assert(m.pose().pan == 130);
  assert(m.accept({4, 'M', -100, 0}, 400));
  for (int i = 1; i <= 6; ++i) {
    int before = m.pose().pan;
    m.tick(400 + i * 20);
    assert(m.pose().pan - before == 10 - 2 * i);
    assert(m.pose().tilt == -130);  // The other axis holds immediately.
  }
  for (int i = 7; i <= 22; ++i) m.tick(400 + i * 20);
  assert(m.pose().pan == 30);
}

void testBounds() {
  neck::Calibration tilt = {1100, 1450, 1800, true};
  assert(tilt.valid() && tilt.ticks(1000) < tilt.ticks(-1000));
  assert(tilt.ticks(1000) * 122 >= 1100 * 25);
  assert(tilt.ticks(-1000) * 122 <= 1800 * 25);
  tilt.low = tilt.center;
  assert(!tilt.valid());
  neck::Motion m;
  assert(m.accept({1, 'S', 0, 0}, 0));
  for (uint32_t i = 0; i < 14; ++i) {
    assert(m.accept({i + 2, 'M', 100, -100}, 200 * i));
    for (int j = 1; j <= 10; ++j) m.tick(200 * i + 20 * j);
  }
  assert(m.pose().pan == 1000 && m.pose().tilt == -1000);
}

void testWatchdog() {
  neck::Motion m;
  uint32_t start = UINT32_MAX - 175;
  assert(m.accept({1, 'S', 0, 0}, start));
  assert(m.accept({2, 'M', -100, 0}, start + 1));
  assert(m.tick(start + 20) && !m.tick(start + 39));
  assert(m.accept({3, 'H', 0, 0}, start + 150));
  assert(m.tick(start + 550) && m.pose().pan == -6);  // No catch-up.
  assert(!m.accept({4, 'H', 0, 0}, start + 600));      // Late even before tick.
  assert(!m.tick(start + 610) && m.pose().pan == -6);
  assert(!m.accept({5, 'M', 100, 0}, start + 620));
  assert(m.accept({10, 'S', 0, 0}, start + 630));
  assert(m.accept({11, 'C', 0, 0}, start + 640));
  assert(!m.tick(start + 1090) && m.pose().pan == -6);
}

int main() {
  testLockoutAndFraming();
  testMotionAndFault();
  testHeldPulseFault();
  testRampAndReversal();
  testBounds();
  testWatchdog();
}
