#pragma once

#include <cassert>
#include <cstring>
#include <string>

struct FakeNvs {
  std::string bytes;
  int writes = 0;
  bool offline = false, shortWrite = false, corruptReadback = false, eraseFailed = false;
} nvs;

struct Preferences {
  bool begin(const char *name, bool readOnly) {
    assert(strcmp(name, "robot_neck") == 0 && !readOnly);
    return !nvs.offline;
  }
  bool isKey(const char *key) {
    assert(strcmp(key, "axes") == 0);
    return !nvs.bytes.empty();
  }
  size_t getBytesLength(const char *) { return nvs.bytes.size(); }
  size_t getBytes(const char *, void *dst, size_t size) {
    assert(size == nvs.bytes.size());
    memcpy(dst, nvs.bytes.data(), size);
    if (nvs.corruptReadback) static_cast<char *>(dst)[1] ^= 1;
    return size;
  }
  size_t putBytes(const char *, const void *src, size_t size) {
    ++nvs.writes;
    if (nvs.shortWrite) return size - 1;
    nvs.bytes.assign(static_cast<const char *>(src), size);
    return size;
  }
  bool remove(const char *) {
    if (nvs.eraseFailed) return false;
    nvs.bytes.clear();
    return true;
  }
};
