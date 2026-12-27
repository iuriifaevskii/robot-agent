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

void testDirectedGaze() {
  Reader pi;
  Face face;
  send(pi, face, "L\nG+99-99\r\n", 100);
  Pose look = face.sample(250);
  assert(face.state == 'L' && look.green == 255);
  assert(look.pupilX == -23 && look.pupilY == -15);
  for (bool left : {false, true}) {
    Eye eye(look, face.state, left, 250);
    uint16_t line[WIDTH];
    eye.drawRow(HEIGHT / 2, line);
    // Robot right moves both dark pupils to the viewer's left.
    int center = WIDTH / 2 + (left ? -3 : 3);
    assert(line[center - 50] < line[center + 50]);
  }
  send(pi, face, "S\n", 280);
  assert(face.sample(400).pupilX == -23 && face.state == 'S');
  send(pi, face, "G+00+00\n", 405);
  assert(face.sample(530).pupilX == 0);
  send(pi, face, "L\nG-99+99\n", 2750);
  Pose blink = face.sample(3000);
  assert(blink.opening < 5 && blink.pupilX == 23 && blink.pupilY == 15);
  send(pi, face, "Z\nG-99+99\nL\n", 3010);
  assert(face.sample(3150).pupilY == 0);
}

void testGazeExpiry() {
  Reader pi;
  Face face;
  uint32_t start = UINT32_MAX - 250;
  send(pi, face, "L\nG-99+99\n", start);
  assert(face.sample(start).pupilX == 23);
  send(pi, face, "G+07@09\nG0-1+02\nG+0A+01\nG-99+100\nG+01\r+01\n", start + 300);
  assert(face.sample(start + 320).pupilX == 23);
  send(pi, face, "L\n", start + 330);
  assert(face.sample(start + GAZE_MS).pupilX == 0 && face.state == 'L');
  send(pi, face, "G-99", start + 600);
  send(pi, face, "+99\n", start + 1200);
  assert(face.sample(start + 1300).pupilX == 0);
  send(pi, face, "G+99+99\n", start + 1310);
  assert(face.sample(start + 1500).pupilX == -23);
}

int main() {
  testCommands();
  testLinkLoss();
  testExpressions();
  testDirectedGaze();
  testGazeExpiry();
}
