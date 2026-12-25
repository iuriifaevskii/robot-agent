// Host-only tests for the same byte reader, state transitions and scanlines
// used in the sketch. No Arduino headers or devices required.
#include "../eyes.h"
#include <assert.h>

using namespace eyes;

void send(Reader &reader, Face &face, const char *bytes, uint32_t now) {
  while (*bytes) face.receive(reader.feed(*bytes++, now), now);
}

void testCommands() {
  Reader usb, pi;
  Face face;
  send(usb, face, "L", 10);
  send(pi, face, "\n", 12);
  assert(face.state == 'I');
  send(pi, face, "P\r\n", 13);
  assert(face.state == 'P');
  send(usb, face, "\n", 14);
  assert(face.state == 'L');
  send(usb, face, "S\n", 15);
  assert(face.state == 'S');
  send(pi, face, "L\nZ\n", 16);
  assert(face.state == 'Z');
  send(pi, face, "E\n", 17);
  assert(face.state == 'E');
  send(pi, face, "H\n", 18);
  assert(face.state == 'H');
  send(usb, face, "I\n", 19);
  assert(face.state == 'I');
}

void testLinkLoss() {
  Reader usb, pi;
  Face face;
  uint32_t start = UINT32_MAX - 1200;
  send(pi, face, "S\n", start);
  send(pi, face, "S\n", start + 500);
  send(usb, face, "P", start);
  send(pi, face, "Q\nPE\n\rH\n1\nS\r\r\n", start + 1800);
  face.receive(pi.feed('\0', start + 1801), start + 1801);
  send(pi, face, "Z\n", start + 1801);
  send(usb, face, "\n", start + 2000);
  face.sample(start + 2499);
  assert(face.state == 'S');  // Valid heartbeat refreshed the timeout.
  face.sample(start + 2500);
  assert(face.state == 'I');  // Corrupt lines did not refresh it.
  send(pi, face, "L\n", start + 2600);
  assert(face.state == 'L');
}

void testExpressions() {
  Reader usb;
  Face face;
  send(usb, face, "P\n", 100);
  send(usb, face, "P\n", 600);
  assert(face.sample(600).x > 10);  // Repeated input did not reset motion.
  send(usb, face, "I\n", 700);
  assert(face.sample(1000).opening > 60);
  assert(face.sample(3000).opening < 5);
  assert(face.sample(3300).opening > 60);
  send(usb, face, "Z\n", 3500);
  Pose sleep = face.sample(3800);
  assert(sleep.opening < 8 && sleep.curve < 0);
  send(usb, face, "H\n", 3900);
  Pose happy = face.sample(4200);
  assert(happy.opening < 12 && happy.curve > 0);
  send(usb, face, "E\n", 4300);
  Pose worried = face.sample(4600);
  Eye left(worried, face.state, true, 4600), right(worried, face.state, false, 4600);
  uint16_t a[WIDTH], b[WIDTH];
  int litLeft = 0, litRight = 0;
  for (int y = 0; y < HEIGHT; ++y) {
    left.drawRow(y, a);
    right.drawRow(y, b);
    for (int i = 0; i < WIDTH; ++i) {
      litLeft += a[i] != 0;
      litRight += b[i] != 0;
    }
  }
  assert(litLeft > 0 && litRight > litLeft);
}

int main() {
  testCommands();
  testLinkLoss();
  testExpressions();
}
