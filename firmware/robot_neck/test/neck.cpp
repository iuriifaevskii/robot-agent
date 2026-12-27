// Run the actual sketch against fake UART, clock, GPIO and I2C.
#include "../robot_neck.ino"

HardwareSerial &neckPort = Serial2;
const neck::Calibration PAN = {1400, 1500, 1600, false};
const neck::Calibration TILT = {1400, 1500, 1600, false};

void restart() {
  // Keep NVS, discard RAM as on a power cycle.
  owner = nullptr;
  usbReader = piReader = neck::Reader();
  Serial = Serial2 = HardwareSerial();
  benchNext = 0;
  now = 0;
  active = {};
  disarm();
  setup();
  assert(oeHigh && !enabled && !owner);
}

void seed() {
  assert(profiles.save({PAN, TILT}));
  restart();
}

void send(const std::string &bytes, const char *reply) {
  neckPort.input = bytes;
  neckPort.reply.clear();
  while (neckPort.available()) loop();
  assert(neckPort.reply == reply);
}

void testLockoutAndFraming() {
  restart();
  assert(ready && !active.valid());
  send("N 1 S 0 0\nN 2 M 50 0\n", "E 1\nE 2\n");
  assert(oeHigh);
  neck::Calibration bad = {1400, 1402, 1600, false};
  assert(!profiles.save({bad, TILT}));
  assert(!profiles.save({PAN, bad}));
  send("N 1 S 0 0\nN 2 C 0 0\n", "E 1\nE 2\n");
  assert(oeHigh);
  seed();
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
  restart();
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

std::string exchange(HardwareSerial &port, const std::string &bytes) {
  port.input = bytes;
  port.reply.clear();
  while (port.available()) loop();
  return port.reply;
}

struct Bench {
  HardwareSerial &port;
  int sequence = 1;

  explicit Bench(HardwareSerial &p) : port(p) {}

  std::string request(std::string op, char reply) {
    std::string seq = std::to_string(sequence);
    std::string response = exchange(port, "B " + seq + " " + op + "\n");
    if (reply == 'K') assert(response.find("K " + seq + " ") == 0);
    else assert(response == reply + (" " + seq + "\n"));
    if (reply != 'E') ++sequence;
    return response;
  }

  void move(const char *action) {
    request("S 0 0", 'A');
    request(action, 'A');
    for (int i = 0; i < 25; ++i) {
      delay(20);
      loop();
      if (i % 5 == 4) request("H 0 0", 'A');
    }
    request("S 0 0", 'A');
    delay(800);
    loop();
  }

  void markBothAxes() {
    move("C 0 0");
    request("P 2 0", 'K');
    request("P 5 0", 'K');
    move("M 100 0");  // The physical pan axis is reversed.
    request("P 1 0", 'K');
    move("C 0 0");
    move("M -100 0");
    request("P 3 0", 'K');
    move("M 0 -100");
    request("P 4 0", 'K');
    move("C 0 0");
    move("M 0 100");
    request("P 6 0", 'K');
  }
};

void testFirstSetupAndRestart() {
  nvs = FakeNvs();
  restart();
  Bench usb(Serial);
  assert(exchange(Serial, "B 1 S 0 0\nB 1 C 0 0\n") == "E 1\nE 1\n");
  assert(usb.request("O 0 0", 'K') == "K 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n");
  usb.request("S 0 0", 'E');
  usb.request("C 0 0", 'E');
  assert(exchange(Serial, "B 2 T 9 0\nB 2 T 101 0\nN 2 T 50 0\n").empty());
  usb.request("T 100 0", 'K');
  usb.request("T 100 0", 'E');
  usb.request("P 1 0", 'E');
  usb.request("S 0 0", 'A');
  usb.request("M 100 0", 'E');
  assert(exchange(Serial, "N 3 S 0 0\nN 4 M 100 0\n") == "E 3\nE 4\n");
  assert(oeHigh);
  usb.move("C 0 0");
  usb.request("P 1 0", 'K');
  usb.request("V 1 1", 'E');  // Missing five marks.
  assert(nvs.writes == 0);
  usb.markBothAxes();
  assert(nvs.writes == 0);
  std::string result = usb.request("V 1 1", 'K');
  assert(result.find(" 1 1490 1500 1510 1 1490 1500 1510 0 0 0 0 0 0 0 0 0\n") != std::string::npos);
  assert(nvs.writes == 1 && oeHigh && !enabled && !centered);
  restart();
  assert(active.valid() && active.pan.invert && !active.tilt.invert);
  send("N 42 S 0 0\n", "A 42\n");
  assert(oeHigh);
  send("N 43 M 100 0\n", "A 43\n");
  assert(!oeHigh && owner == &Serial2);
}

void testIsolationAndHandover() {
  restart();
  assert(exchange(Serial, "B 1 O 0") == "");
  send(" 0\n", "");  // Never combine fragments from the two ports.
  assert(!owner);
  assert(exchange(Serial, " 0\n").find("K 1 1 ") == 0);
  delay(3000);
  send("N 2 S 0 0\nB 2 O 0 0\nB 2 R -1 -1\n", "E 2\nE 2\nE 2\n");
  assert(exchange(Serial, "B 1 R -1 -1\nB 3 Q 0 0\n") == "E 1\nE 3\n");
  assert(exchange(Serial, "B 2 R 0 0\nN 2 R -1 -1\nB 2 V 0 0\n") == "");
  assert(owner == &Serial && oeHigh && active.valid());
  // Neither a buffered robot handshake nor a partial one may outlive the bench.
  Serial2.input = "N 20 S 0 0\nN 21 M 0 100\nN 22 S";
  assert(exchange(Serial, "B 2 Q 0 0\nN 23 S 0 0\n") == "A 2\n");
  send(" 0 0\n", "");
  assert(!owner && oeHigh);
  send("N 3 M 0 50\nN 4 S 0 0\nN 5 C 0 0\n", "E 3\nA 4\nA 5\n");
  assert(owner == &Serial2);
  assert(exchange(Serial, "N 6 M 0 50\nB 6 O 0 0\n") == "E 6\nE 6\n");
  send("B 6 O 0 0\nN 6 H 0 0\n", "E 6\nA 6\n");
  delay(500);
  loop();
  assert(exchange(Serial, "N 7 S 0 0\n") == "E 7\n");
  Bench pi(Serial2);
  pi.request("O 0 0", 'K');
  assert(oeHigh);
  pi.request("Q 0 0", 'A');
  assert(exchange(Serial, "N 7 S 0 0\nN 8 C 0 0\n") == "A 7\nA 8\n");
}

void testPreviewLoadQuitAndErase() {
  seed();
  int writes = nvs.writes;
  Bench pi(Serial2);
  pi.request("O 0 0", 'K');
  pi.move("C 0 0");
  pi.request("P 2 0", 'K');
  pi.request("F -1 0", 'K');
  assert(oeHigh && active.pan.low == 1390 && active.tilt.low == 1400 && trial);
  pi.request("L 0 0", 'K');
  assert(!marks[1] && active.pan.low == 1400 && !trial && !centered);
  for (int i = 0; i < 40; ++i) pi.request("F 0 1", 'K');
  pi.request("F 0 1", 'E');
  assert(active.tilt.high == 2000);
  pi.request("Q 0 0", 'A');
  assert(nvs.writes == writes && active.tilt.high == 1600 && !trial && !owner);
  pi.request("O 0 0", 'K');
  pi.move("C 0 0");
  pi.request("R -1 -1", 'K');
  assert(oeHigh && nvs.bytes.empty());
  pi.request("Q 0 0", 'A');
  send("N 5 S 0 0\n", "E 5\n");
  restart();
  assert(!active.valid());
}

void testFaultsAndCorruption() {
  nvs = FakeNvs();
  seed();
  std::string good = nvs.bytes;
  for (size_t i = 0; i < good.size(); ++i) {
    nvs.bytes = good;
    nvs.bytes[i] ^= 1;
    restart();
    send("N 1 S 0 0\nN 2 M 0 100\n", "E 1\nE 2\n");
    assert(!active.valid() && oeHigh);
  }
  nvs.bytes = good.substr(1);
  restart();
  assert(!active.valid() && oeHigh);
  for (int failure = 0; failure < 3; ++failure) {
    nvs = FakeNvs();
    seed();
    Bench usb(Serial);
    usb.request("O 0 0", 'K');
    usb.markBothAxes();
    nvs.shortWrite = failure == 0;
    nvs.corruptReadback = failure == 1;
    nvs.eraseFailed = failure == 2;
    usb.request(failure == 2 ? "R -1 -1" : "V 1 1", 'E');
    assert(oeHigh && !ready);
    usb.request("O 0 0", 'E');
    if (failure == 0) assert(nvs.bytes == good);
  }
  nvs.offline = true;
  restart();
  assert(!ready && oeHigh);
  nvs = FakeNvs();
  restart();
  Bench usb(Serial);
  usb.request("O 0 0", 'K');
  Wire.offline = true;
  usb.request("T 20 0", 'E');
  Wire.offline = false;
  assert(!ready && oeHigh);
}

int main() {
  testLockoutAndFraming();
  testMotionAndFault();
  testHeldPulseFault();
  testRampAndReversal();
  testBounds();
  testWatchdog();
  testFirstSetupAndRestart();
  testIsolationAndHandover();
  testPreviewLoadQuitAndErase();
  testFaultsAndCorruption();
}
