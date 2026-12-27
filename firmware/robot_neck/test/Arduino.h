#pragma once

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>

constexpr int INPUT = 1, OUTPUT_OPEN_DRAIN = 2, LOW = 0, SERIAL_8N1 = 3;
uint32_t now = 0;
uint32_t millis() { return now; }
void delay(uint32_t ms) { now += ms; }

bool oeHigh = true;
void pinMode(int pin, int mode) {
  assert(pin == 25);
  oeHigh = mode == INPUT;
}
void digitalWrite(int pin, int value) { assert(pin == 25 && value == LOW); }

struct HardwareSerial {
  std::string input, reply;
  void begin(int baud, int mode = SERIAL_8N1, int rx = 16, int tx = 17) {
    assert(baud == 115200 && mode == SERIAL_8N1 && rx == 16 && tx == 17);
  }
  int availableForWrite() { return 127; }
  void print(const char *line) { reply += line; }
  int available() { return input.size(); }
  int read() {
    char c = input.front();
    input.erase(0, 1);
    return c;
  }
  void printf(const char *format, char status, unsigned long seq) {
    char buffer[20];
    snprintf(buffer, sizeof(buffer), format, status, seq);
    reply += buffer;
  }
} Serial, Serial2;
