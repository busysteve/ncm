#pragma once

#include "nn/context.hpp"
#include "nn/index_tensor.hpp"

#include <cstdint>
#include <random>
#include <string>

namespace ncm {

// Byte corpus. Token id is the raw byte, so the codec vocab is 256.
class Corpus {
 public:
  explicit Corpus(std::string text);

  const std::string& text() const { return text_; }
  nn::IndexTensor batch(nn::Context& ctx, int batch_size, int seq_len, std::mt19937& rng) const;

 private:
  std::string text_;
};

}  // namespace ncm
