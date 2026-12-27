#pragma once

#include <Preferences.h>
#include <string.h>
#include "neck.h"

namespace neck {

struct Profile {
  Calibration pan, tilt;

  bool valid() const { return pan.valid() && tilt.valid(); }

  // The operator labels physical directions. A larger first pulse means inversion.
  static Calibration axis(const int *points) {
    bool reverse = points[0] > points[2];
    return {points[reverse ? 2 : 0], points[1], points[reverse ? 0 : 2], reverse};
  }

  static Profile marked(const int *points) {
    return {axis(points), axis(points + 3)};
  }
};

// One versioned NVS value for the complete pair. No compiler padding or bool layout.
class ProfileStore {
  Preferences prefs;
  static constexpr uint16_t VERSION = 1;
  using Record = uint16_t[10];

  static uint16_t checksum(const Record &words) {
    // CRC-16/CCITT-FALSE over the first nine little-endian words.
    uint16_t crc = 0xffff;
    for (int i = 0; i < 9; ++i) {
      for (int shift = 0; shift <= 8; shift += 8) {
        crc ^= uint16_t(((words[i] >> shift) & 0xff) << 8);
        for (int bit = 0; bit < 8; ++bit) {
          crc = (crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0);
        }
      }
    }
    return crc;
  }

  bool read(Record &data) {
    return prefs.getBytesLength("axes") == sizeof(data) &&
           prefs.getBytes("axes", data, sizeof(data)) == sizeof(data);
  }

 public:
  bool begin() { return prefs.begin("robot_neck", false); }

  Profile load() {
    Record data;
    if (!prefs.isKey("axes") || !read(data) || data[0] != VERSION ||
        data[4] > 1 || data[8] > 1 || data[9] != checksum(data)) return {};
    Profile profile = {{data[1], data[2], data[3], data[4] == 1},
                       {data[5], data[6], data[7], data[8] == 1}};
    return profile.valid() ? profile : Profile{};
  }

  bool save(const Profile &profile) {
    if (!profile.valid()) return false;
    const Calibration &p = profile.pan, &t = profile.tilt;
    Record data = {VERSION, uint16_t(p.low), uint16_t(p.center), uint16_t(p.high),
                   p.invert, uint16_t(t.low), uint16_t(t.center), uint16_t(t.high),
                   t.invert, 0};
    data[9] = checksum(data);
    Record check;
    return prefs.putBytes("axes", data, sizeof(data)) == sizeof(data) &&
           read(check) && memcmp(data, check, sizeof(data)) == 0;
  }

  bool erase() {
    return (!prefs.isKey("axes") || prefs.remove("axes")) && !prefs.isKey("axes");
  }
};

}  // namespace neck
