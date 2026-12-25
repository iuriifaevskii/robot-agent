// Dedicated ESP32-WROOM-32. See docs/esp32-eyes.md for power and wiring.
#include <Arduino.h>
#include <SPI.h>
#include <Adafruit_GC9A01A.h>
#include "eyes.h"

constexpr int LEFT_CS = 25, RIGHT_CS = 33, DC_PIN = 27, RESET_PIN = 26;
constexpr int CLOCK_PIN = 18, MOSI_PIN = 23, PI_RX_PIN = 16, PI_TX_PIN = 17;
constexpr int LEFT_ROTATION = 0, RIGHT_ROTATION = 0;
constexpr uint32_t SPI_HZ = 40000000, FRAME_MS = 40;

// Reset both panels once. A second hardware reset would undo the first begin().
Adafruit_GC9A01A leftDisplay(LEFT_CS, DC_PIN, -1);
Adafruit_GC9A01A rightDisplay(RIGHT_CS, DC_PIN, -1);
eyes::Reader usb, pi;
eyes::Face face;

void setup() {
  Serial.begin(115200);
  Serial2.begin(115200, SERIAL_8N1, PI_RX_PIN, PI_TX_PIN);
  pinMode(LEFT_CS, OUTPUT);
  pinMode(RIGHT_CS, OUTPUT);
  digitalWrite(LEFT_CS, HIGH);
  digitalWrite(RIGHT_CS, HIGH);
  SPI.begin(CLOCK_PIN, -1, MOSI_PIN, -1);
  pinMode(RESET_PIN, OUTPUT);
  digitalWrite(RESET_PIN, LOW);
  delay(20);
  digitalWrite(RESET_PIN, HIGH);
  delay(150);
  leftDisplay.begin(SPI_HZ);
  leftDisplay.setRotation(LEFT_ROTATION);
  leftDisplay.fillScreen(0);
  rightDisplay.begin(SPI_HZ);
  rightDisplay.setRotation(RIGHT_ROTATION);
  rightDisplay.fillScreen(0);
}

void readCommands(Stream &port, eyes::Reader &reader, uint32_t now) {
  // Bound work even if another device is accidentally sending continuous data.
  for (int i = 0; i < 64 && port.available(); ++i) {
    face.receive(reader.feed(port.read(), now), now);
  }
}

void paintEye(Adafruit_GC9A01A &display, eyes::Pose pose, bool left, uint32_t now) {
  static uint16_t line[eyes::WIDTH];
  eyes::Eye eye(pose, face.state, left, now);
  display.startWrite();
  display.setAddrWindow((240 - eyes::WIDTH) / 2, (240 - eyes::HEIGHT) / 2,
                        eyes::WIDTH, eyes::HEIGHT);
  for (int y = 0; y < eyes::HEIGHT; ++y) {
    eye.drawRow(y, line);
    display.writePixels(line, eyes::WIDTH);
  }
  display.endWrite();
}

void loop() {
  static uint32_t lastFrame = 0;
  uint32_t now = millis();
  readCommands(Serial, usb, now);
  readCommands(Serial2, pi, now);
  if (now - lastFrame >= FRAME_MS) {
    lastFrame = now;
    eyes::Pose pose = face.sample(now);
    paintEye(leftDisplay, pose, true, now);
    paintEye(rightDisplay, pose, false, now);
  }
  delay(1);
}
