#include "ncm/generate.hpp"

#include <stdexcept>
#include <string>

namespace ncm {

std::string bytes_from_ids(const std::vector<int64_t>& ids) {
  std::string text;
  text.resize(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || ids[i] > 255) throw std::invalid_argument("byte");
    text[i] = static_cast<char>(static_cast<unsigned char>(ids[i]));
  }
  return text;
}

}  // namespace ncm
