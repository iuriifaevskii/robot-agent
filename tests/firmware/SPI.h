// Model only the MAX7219 daisy-chain shift and latch operation.
#pragma once
#include <array>
#include <vector>

constexpr int MSBFIRST = 1, SPI_MODE0 = 0;
struct SPISettings { SPISettings(unsigned long, int, int) {} };
struct FakeSPI {
  bool selected = false;
  std::vector<uint8_t> bytes;
  std::array<std::array<uint8_t, 16>, 8> registers{};
  void begin() {}
  void beginTransaction(SPISettings) { assert(!selected && bytes.empty()); }
  void transfer(uint8_t value) {
    assert(selected);
    bytes.push_back(value);
  }
  void endTransaction() { assert(!selected && bytes.empty()); }
} SPI;

void digitalWrite(uint8_t pin, int state) {
  assert(pin == 10);
  if (state == HIGH && SPI.selected) {
    assert(SPI.bytes.size() == 16);
    for (unsigned i = 0; i < 8; ++i) {
      SPI.registers.at(7 - i).at(SPI.bytes[2 * i]) = SPI.bytes[2 * i + 1];
    }
    SPI.bytes.clear();
  }
  SPI.selected = state == LOW;
}
