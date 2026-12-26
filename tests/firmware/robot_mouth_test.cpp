#include <algorithm>
#include <array>
#include "../../firmware/robot_mouth/robot_mouth.ino"

using Frame = std::array<bool, 512>;

// Decode the actual wire writes for top DIN on the left and bottom DIN on the right.
Frame panel() {
  Frame frame{};
  for (int chip = 0; chip < 8; ++chip) {
    for (int digit = 0; digit < 8; ++digit) {
      for (int bit = 0; bit < 8; ++bit) {
        int x = chip < 4 ? chip * 8 + bit : (7 - chip) * 8 + 7 - bit;
        int y = chip < 4 ? 7 - digit : 8 + digit;
        frame.at(y * 32 + x) = SPI.registers[chip][1 + digit] & (1 << bit);
      }
    }
  }
  return frame;
}

void allPixels() {
  for (int n = 0; n < 512; ++n) {
    memset(pixels, 0, sizeof(pixels));
    setPixel(n % 32, n / 32);
    flushFrame();
    Frame expected{};
    expected[n] = true;
    assert(panel() == expected);
  }
}

void tileTest() {
  Serial.input = "T\n";
  loop();
  for (int tile = 0; tile < 8; ++tile) {
    ticks = 650 * tile + 33;
    loop();
    Frame expected{};
    int origin = (8 * (tile / 4) + 1) * 32 + 8 * (tile % 4) + 1;
    for (int y = 0; y < 6; ++y) expected[origin + 32 * y] = true;
    for (int x = 1; x < 5; ++x) expected[origin + x] = true;
    for (int x = 1; x < 4; ++x) expected[origin + 64 + x] = true;
    assert(panel() == expected);
  }
}

void step(const std::string& input, unsigned elapsed = 33, FakeSerial& port = Serial) {
  ticks += elapsed;
  port.input = input;
  loop();
}

void recoverAfterPartialLine(const Frame& idle, FakeSerial& port) {
  step("2", 33, port);
  step("!\n55\n", 33, port);  // Host sends a delimiter after a write timeout.
  assert(target == 55);
  step("S\n", 33, port);
  step("2", 33, port);
  step("", 200, port);
  step("55\n", 33, port);
  assert(target == 55);
  step("1", 33, port);
  step("S\n", 33, port);
  assert(target == 0 && panel() == idle);
  // A stale overflow must not discard the next valid level, even at rollover.
  ticks = UINT32_MAX - 90;
  step("12345", 33, port);
  step("90\r\n", 200, port);
  assert(target == 90);
  step("S\n", 33, port);
  assert(panel() == idle);
}

#ifdef ARDUINO_ARCH_ESP32
// Pi UART levels are applied, and a partial USB line does not corrupt them.
void piUart(const Frame& idle) {
  assert(SPI.sck == 18 && SPI.mosi == 23);
  assert(Serial2.rx == 16 && Serial2.tx == 17);
  step("25");  // partial line on USB
  assert(panel() == idle);
  step("255\n", 33, Serial2);
  assert(panel() != idle);
  step("5\n");  // completes the USB line "255"
  step("", 201);
  assert(panel() == idle);
  step("T\n", 33, Serial2);
  step("S\n");
  assert(panel() == idle);
}
#endif

int main() {
  setup();
  Frame idle{};
  std::fill(idle.begin() + 8 * 32, idle.begin() + 9 * 32, true);
  assert(panel() == idle);
  allPixels();
  tileTest();
  step("S\n");
  assert(panel() == idle);
  step("2555\n256\n-1\n2\r5\n" + std::string("25\0\n", 4) + "25");
  assert(panel() == idle);
  step("5\r\n");
  Frame wave = panel();
  assert(wave != idle && wave[8 * 32] && wave[8 * 32 + 31]);
  for (int x = 0; x < 32; ++x) {
    bool lit = false;
    for (int y = 0; y < 16; ++y) {
      if (!wave[y * 32 + x]) continue;
      lit = true;
      if (x > 0) {
        bool touches = false;
        for (int dy = -1; dy <= 1; ++dy) {
          if (y + dy >= 0 && y + dy < 16) touches |= wave[(y + dy) * 32 + x - 1];
        }
        // Vertical bridge pixels can connect via the same column.
        if (!touches) assert((y > 0 && wave[(y - 1) * 32 + x]) ||
                             (y < 15 && wave[(y + 1) * 32 + x]));
      }
    }
    assert(lit);
  }
  step("", 201);
  assert(panel() == idle);
  step("255\n");
  step("S\n");
  assert(panel() == idle);
  for (int i = 0; i < 8; ++i) step("0\n");
  assert(panel() == idle);
  recoverAfterPartialLine(idle, Serial);
#ifdef ARDUINO_ARCH_ESP32
  recoverAfterPartialLine(idle, Serial2);
  piUart(idle);
#endif
}
