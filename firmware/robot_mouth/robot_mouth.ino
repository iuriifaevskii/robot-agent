// Two four-in-one MAX7219 strips, viewed from the LED side. USB or TTL UART,
// 115200 baud, one line per command: 0..255 speech level, S stop, T tile test.
#include <Arduino.h>
#include <SPI.h>
#include <math.h>
#include <string.h>

// Uno R3. The USB bridge and GPIO UART both feed hardware RX (D0).
// Connect one data source at a time. Hardware SPI uses D11/DIN and D13/CLK.
constexpr uint8_t LOAD_PIN = 10;

// Daisy-chain the top strip first. Its OUT goes to the lower strip's IN.
constexpr bool INPUT_AT_LEFT[2] = {true, false};   // top, bottom (from front)
// Defaults fit FC-16 modules. If the test F is sideways or mirrored, adjust
// just the affected strip's tile transform, one setting at a time.
constexpr bool SWAP_AXES[2] = {false, false};
constexpr bool MIRROR_X[2] = {false, false};
constexpr bool MIRROR_Y[2] = {false, false};
constexpr uint8_t INTENSITY = 1;  // 0..15; start dim
constexpr uint32_t FRAME_MS = 33, INPUT_TIMEOUT_MS = 200, CONFIG_MS = 1000;
constexpr float WAVE_TAU = 6.28318530718f;
uint8_t pixels[8][8];  // [device nearest DIN first][MAX7219 digit index]
uint8_t target = 0;
float level = 0;
uint32_t lastInput = 0, lastFrame = 0, lastConfig = 0, testStart = 0;
bool testing = false;

void setPixel(uint8_t x, uint8_t y) {
  uint8_t strip = y / 8;
  uint8_t tile = x / 8;
  uint8_t dx = x % 8, dy = y % 8;
  // With DIN on the right, FC-16 digit 0 is at the top, bit 7 on the left.
  if (INPUT_AT_LEFT[strip]) {
    dx = 7 - dx;
    dy = 7 - dy;
  } else {
    tile = 3 - tile;
  }
  if (SWAP_AXES[strip]) {
    uint8_t previousX = dx;
    dx = dy;
    dy = previousX;
  }
  if (MIRROR_X[strip]) dx = 7 - dx;
  if (MIRROR_Y[strip]) dy = 7 - dy;
  pixels[strip * 4 + tile][dy] |= uint8_t(1U << (7 - dx));
}

// Send eight register/data pairs before raising LOAD. The first pair ends up
// in the last chip in the chain. A negative row broadcasts a control value.
void writeChain(uint8_t reg, uint8_t value, int8_t row) {
  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));
  digitalWrite(LOAD_PIN, LOW);
  for (int device = 7; device >= 0; --device) {
    SPI.transfer(reg);
    SPI.transfer(row < 0 ? value : pixels[device][row]);
  }
  digitalWrite(LOAD_PIN, HIGH);
  SPI.endTransaction();
}

void flushFrame() {
  for (uint8_t row = 0; row < 8; ++row) writeChain(1 + row, 0, row);
}

void drawMouth(uint32_t now) {
  float phase = (now % 500) / 500.0f;
  int previousY = 8;
  for (uint8_t x = 0; x < 32; ++x) {
    float u = x / 31.0f;
    float taper = sinf(0.5f * WAVE_TAU * u);
    int y = lroundf(8 + 6 * (level / 255.0f) * taper * sinf(WAVE_TAU * (1.5f * u - phase)));
    // Connect changes of more than one row, leaving normal diagonals thin.
    for (int stepY = previousY; abs(y - stepY) > 1;) {
      stepY += y > stepY ? 1 : -1;
      setPixel(x, stepY);
    }
    setPixel(x, y);
    previousY = y;
  }
}

void drawTest(uint32_t now) {
  uint8_t tile = ((now - testStart) / 650) % 8;
  uint8_t x = (tile % 4) * 8 + 1, y = (tile / 4) * 8 + 1;
  for (uint8_t offset = 0; offset < 6; ++offset) setPixel(x, y + offset);
  for (uint8_t offset = 1; offset < 5; ++offset) setPixel(x + offset, y);
  for (uint8_t offset = 1; offset < 4; ++offset) setPixel(x + offset, y + 2);
}

void applyCommand(const char* line, uint32_t now) {
  if (strcmp(line, "T") == 0) {
    testing = true;
    testStart = now;
  } else if (strcmp(line, "S") == 0) {
    testing = false;
    level = target = 0;
    lastInput = now;
  } else {
    if (!*line || strlen(line) > 3) return;
    unsigned value = 0;
    for (const char* p = line; *p; ++p) {
      if (*p < '0' || *p > '9') return;
      value = value * 10 + (*p - '0');
    }
    if (value > 255) return;
    target = value;
    lastInput = now;
    testing = false;
  }
}

void readSerial(uint32_t now) {
  static char line[5];  // up to three digits, optional CR, and NUL
  static uint8_t length = 0;
  static bool discard = false;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      if (length && line[length - 1] == '\r') --length;
      line[length] = '\0';
      if (!discard) applyCommand(line, now);
      length = 0;
      discard = false;
    } else if (!discard) {
      if (c != '\0' && length < sizeof(line) - 1) line[length++] = c;
      else discard = true;
    }
  }
}

// Rewritten periodically so a power or SPI glitch cannot leave a chip in a
// wrong mode until the next reset.
void configureChips() {
  writeChain(0x0f, 0, -1);          // display test off
  writeChain(0x09, 0, -1);          // direct segment control
  writeChain(0x0b, 7, -1);          // scan all eight digits
  writeChain(0x0a, INTENSITY, -1);
}

void setup() {
  Serial.begin(115200);
  pinMode(LOAD_PIN, OUTPUT);
  digitalWrite(LOAD_PIN, HIGH);
  SPI.begin();
  writeChain(0x0c, 0, -1);          // blank while configuring
  configureChips();
  drawMouth(0);
  flushFrame();
  writeChain(0x0c, 1, -1);          // normal operation
}

void loop() {
  uint32_t now = millis();
  readSerial(now);
  if (now - lastFrame < FRAME_MS) return;
  lastFrame = now;
  if (now - lastConfig >= CONFIG_MS) {
    lastConfig = now;
    configureChips();
    writeChain(0x0c, 1, -1);        // normal operation
  }
  memset(pixels, 0, sizeof(pixels));
  if (testing) {
    drawTest(now);
  } else {
    if (now - lastInput >= INPUT_TIMEOUT_MS) level = target = 0;
    level += (target - level) * (target > level ? 0.75f : 0.35f);
    drawMouth(now);
  }
  flushFrame();
}
