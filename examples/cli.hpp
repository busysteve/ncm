#pragma once

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace ncm_example {

inline int parse_int(const char* text, const char* name, int min_value) {
  if (text == nullptr || *text == '\0') throw std::invalid_argument(name);
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || errno == ERANGE || value < min_value ||
      value > static_cast<long>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(name);
  }
  return static_cast<int>(value);
}

inline float parse_float(const char* text, const char* name) {
  if (text == nullptr || *text == '\0') throw std::invalid_argument(name);
  char* end = nullptr;
  errno = 0;
  const float value = std::strtof(text, &end);
  if (end == text || *end != '\0' || errno == ERANGE || !std::isfinite(value)) throw std::invalid_argument(name);
  return value;
}

inline uint32_t parse_seed(const char* text) {
  if (text == nullptr || *text == '\0') throw std::invalid_argument("seed");
  if (text[0] < '0' || text[0] > '9') throw std::invalid_argument("seed");
  char* end = nullptr;
  errno = 0;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || errno == ERANGE || value > 0xFFFFFFFFUL) throw std::invalid_argument("seed");
  return static_cast<uint32_t>(value);
}

inline const char* need(int argc, char** argv, int& i, const char* name) {
  if (i + 1 >= argc) throw std::invalid_argument(name);
  return argv[++i];
}

inline std::string flag_name(const std::string& arg) {
  if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') return arg.substr(2);
  return arg;
}

}  // namespace ncm_example
