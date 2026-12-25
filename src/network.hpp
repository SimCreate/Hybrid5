#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>

// Addresses and artifact directories have no compiled-in cluster defaults.
inline const char* h5_config(const char* name) {
  const char* value = std::getenv(name);
  if (value && *value) return value;
  std::fprintf(stderr, "Hybrid5: set %s in the local environment\n", name);
  std::exit(2);
}
inline const char* h5_device(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return value && *value ? value : fallback;
}
inline int h5_gid() {
  const char* v = std::getenv("HYBRID5_GID_INDEX");
  if (!v) return 5;
  char* end = nullptr;
  errno = 0;
  long x = std::strtol(v, &end, 10);
  if (!errno && *v && !*end && x >= 0 && x <= 255) return int(x);
  std::fprintf(stderr, "Hybrid5: invalid HYBRID5_GID_INDEX\n");
  std::exit(2);
}
