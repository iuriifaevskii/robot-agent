#pragma once

#include <initializer_list>
#include <math.h>
#include <stdint.h>

namespace eyes {

constexpr uint32_t TIMEOUT_MS = 2000;
constexpr uint32_t GAZE_MS = 500;

struct Command {
  char op;
  int x, y;
};

// One reader per UART. A malformed line is ignored in its entirety.
class Reader {
  char line[7] = {};
  unsigned size = 0;
  bool cr = false;
  bool discard = false;
  uint32_t lastByte = 0;

  static bool axis(const char *p, int &value) {
    if ((p[0] != '+' && p[0] != '-') || p[1] < '0' || p[1] > '9' ||
        p[2] < '0' || p[2] > '9') return false;
    value = (p[0] == '-' ? -1 : 1) * (10 * (p[1] - '0') + (p[2] - '0'));
    return true;
  }

  Command parse() const {
    if (discard || !size) return {};
    char c = line[0];
    if (size == 1 && (c == 'I' || c == 'L' || c == 'P' || c == 'S' ||
                      c == 'E' || c == 'Z' || c == 'H')) return {c, 0, 0};
    int x, y;
    if (size == 7 && c == 'G' && axis(line + 1, x) && axis(line + 4, y))
      return {c, x, y};
    return {};
  }

 public:
  Command feed(char c, uint32_t now) {
    if (now - lastByte >= GAZE_MS) *this = Reader();
    lastByte = now;
    if (c == '\n') {
      Command command = parse();
      *this = Reader();
      return command;
    }
    if (cr) discard = true;
    else if (c == '\r') cr = true;
    else if (size < sizeof(line)) line[size++] = c;
    else discard = true;
    return {};
  }
};

struct Pose {
  float x, y, opening, curve, pupil;
  float red, green, blue;
  float pupilX, pupilY;
};

class Face {
  uint32_t lastSeen = 0;
  uint32_t lastFrame = 0;
  uint32_t changed = 0;
  uint32_t lastGaze = 0;
  int gazeX = 0, gazeY = 0;
  Pose current = {0, 0, 6, -20, 45, 15, 65, 140, 0, 0};

 public:
  char state = 'I';

  void receive(Command command, uint32_t now) {
    if (!command.op) return;
    if (command.op == 'G') {
      if (state != 'Z') {
        gazeX = command.x;
        gazeY = command.y;
        lastGaze = now;
      }
      return;
    }
    if (command.op == 'Z') gazeX = gazeY = 0;
    lastSeen = now;
    if (state != command.op) {
      changed = now;
      state = command.op;
    }
  }

  // Sample once per pair. A heartbeat keeps the current motion running.
  Pose sample(uint32_t now) {
    if (now - lastSeen >= TIMEOUT_MS) receive({'I', 0, 0}, now);
    float t = ((now - changed) % 60000) * 0.001f;
    float breath = sinf(3.141593f * 0.5f * t);
    Pose target = {0, 0, 72, 0, 43, 42, 180, 255, 0, 0};
    switch (state) {
      case 'I': {  // Small glances, eased back to center between them.
        int glance = (now / 1200) % 5;
        target.x = (glance == 1 ? 13 : glance == 3 ? -11 : 0) + 2 * breath;
        target.y = 3 * breath;
        target.pupil += 3 * breath;
        break;
      }
      case 'L':  // Bright, wide, focused
        target = {0, -2, 82, 0, 51 + 2 * breath, 20, 255, 185, 0, 0};
        break;
      case 'P':  // Look up, with a point of light tracing the iris
        target = {12 * sinf(3.141593f * t), -13, 59, 0, 42, 172, 110, 255, 0, 0};
        break;
      case 'S': {
        float beat = sinf(12.56637f * t);
        target = {3 * breath, -3 * beat, 69 + 7 * beat, 6, 44 + 6 * beat,
                  20, 232, 255, 0, 0};
        break;
      }
      case 'E':  // Uneven worried lids
        target = {0, 5, 48, -8, 40, 255, 107, 40, 0, 0};
        break;
      case 'Z':
        target = {0, 14 + 3 * breath, 4, -27, 43, 25, 70 + 14 * breath, 145, 0, 0};
        break;
      case 'H':
        target = {0, -5 * breath, 10, 40, 43, 255, 205, 52, 0, 0};
        break;
    }

    if (now - lastGaze >= GAZE_MS) gazeX = gazeY = 0;
    if (gazeX || gazeY) {
      // Robot right is viewer left on both panels. Suppress spontaneous
      // glances but preserve lid motion, breathing and expression colors.
      target.x = target.y = 0;
      target.pupilX = -23.0f * gazeX / 99;
      target.pupilY = 15.0f * gazeY / 99;
    }

    float f = fminf(1.0f, (now - lastFrame) / 110.0f);
    lastFrame = now;
    current.x += f * (target.x - current.x);
    current.y += f * (target.y - current.y);
    current.opening += f * (target.opening - current.opening);
    current.curve += f * (target.curve - current.curve);
    current.pupil += f * (target.pupil - current.pupil);
    current.pupilX += f * (target.pupilX - current.pupilX);
    current.pupilY += f * (target.pupilY - current.pupilY);
    current.red += f * (target.red - current.red);
    current.green += f * (target.green - current.green);
    current.blue += f * (target.blue - current.blue);

    // Close faster than we open. One quick double blink in each cycle.
    Pose frame = current;
    if (state != 'H' && state != 'Z') {
      uint32_t phase = now % 13000;
      for (uint32_t start : {2900U, 8200U, 8600U, 11900U}) {
        uint32_t age = phase - start;
        if (age < 240) {
          float shut = age < 80 ? age / 80.0f :
                       age < 130 ? 1.0f : (240 - age) / 110.0f;
          frame.opening += (3 - frame.opening) * shut;
          frame.curve += (-14 - frame.curve) * shut;
        }
      }
    }
    return frame;
  }
};

// Render only the central rectangle. Build one palette per frame and reuse one
// scanline across both displays, with no full-frame buffers or PSRAM.
constexpr int WIDTH = 220, HEIGHT = 200;

inline uint16_t rgb(int r, int g, int b) {
  return uint16_t(((r & 248) << 8) | ((g & 252) << 3) | (b >> 3));
}

class Eye {
  uint16_t palette[256];
  int top[WIDTH], bottom[WIDTH];
  int cx, cy, pupil2, pupilX, pupilY, lightX, lightY;
  bool closed, orbit;

 public:
  Eye(Pose p, char state, bool left, uint32_t now) {
    cx = int(p.x) + (left ? -3 : 3);
    cy = int(p.y);
    pupil2 = int(p.pupil * p.pupil);
    pupilX = int(p.pupilX);
    pupilY = int(p.pupilY);
    closed = p.opening < 17;
    orbit = state == 'P';
    float angle = (now % 1200) * (6.283185f / 1200.0f);
    lightX = int(65 * cosf(angle));
    lightY = int(46 * sinf(angle));
    for (int i = 0; i < 256; ++i) {
      palette[i] = rgb(int(p.red) * i / 255, int(p.green) * i / 255,
                       int(p.blue) * i / 255);
    }
    for (int i = 0; i < WIDTH; ++i) {
      int x = i - WIDTH / 2 - cx;
      float u = x * x / 6400.0f;
      float mid = cy + p.curve * (u - 0.45f);
      float span = p.opening * (1 - 0.36f * u);
      if (state == 'E') {
        mid += (left ? x : -x) * 0.30f;
        span *= left ? 0.82f : 1.08f;
      }
      top[i] = int(mid - span);
      bottom[i] = int(mid + span);
    }
  }

  void drawRow(int row, uint16_t *line) const {
    int y = row - HEIGHT / 2;
    int dy = y - cy;
    for (int i = 0; i < WIDTH; ++i) {
      int x = i - WIDTH / 2 - cx;
      int r2 = x * x + dy * dy;
      // Approximate the distance to the nearer lid or circular iris rim.
      int edge = y - top[i] < bottom[i] - y ? y - top[i] : bottom[i] - y;
      int rim = (84 * 84 - r2) / 168;
      if (rim < edge) edge = rim;
      uint16_t color = 0;
      if (edge >= 0) {
        int u = x - pupilX, v = dy - pupilY;
        int fromPupil = u * u + v * v - pupil2;
        if (closed) {
          color = palette[edge == 0 ? 145 : 255];
        } else if (edge < 3) {
          color = palette[240];
        } else if (fromPupil >= 0) {
          // Keep the light falloff bounded even opposite an off-center pupil.
          int glow = 215 - fromPupil / 40 + dy / 3;
          if (glow < 30) glow = 30;
          color = palette[edge < 7 ? 75 : fromPupil < 200 ? 250 : glow];
        } else {
          color = palette[13 + (v + 55) / 6];
        }
        if (!closed && edge > 2) {
          int large = (u + 22) * (u + 22) + (v + 24) * (v + 24);
          int small = (u + 3) * (u + 3) + (v + 36) * (v + 36);
          int spark = (x - lightX) * (x - lightX) + (dy - lightY) * (dy - lightY);
          if (large < 130 || small < 22 || (orbit && spark < 45)) color = 0xffff;
        }
      } else if (edge > -7) {
        color = palette[2 * (edge + 7) * (edge + 7)];
      }
      line[i] = color;
    }
  }
};

}  // namespace eyes
