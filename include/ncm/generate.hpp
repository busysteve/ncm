#pragma once

#include "ncm/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ncm {

// Ids outside 0..255 throw byte.
std::string bytes_from_ids(const std::vector<int64_t>& ids);

}  // namespace ncm
