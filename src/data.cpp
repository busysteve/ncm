#include "ncm/data.hpp"

#include "device.hpp"

#include <stdexcept>
#include <vector>

namespace ncm {

Corpus::Corpus(std::string text) : text_(std::move(text)) {
  if (text_.empty()) throw std::invalid_argument("text");
}

nn::IndexTensor Corpus::batch(nn::Context& ctx, int batch_size, int seq_len, std::mt19937& rng) const {
  if (seq_len < 1) throw std::invalid_argument("seq_len");
  if (batch_size < 1) throw std::invalid_argument("batch");
  nn::IndexTensor ids(ctx, {batch_size, seq_len});
  std::uniform_int_distribution<size_t> start(0, text_.size() - 1);
  std::vector<int64_t> host(static_cast<size_t>(batch_size) * static_cast<size_t>(seq_len));
  for (int row = 0; row < batch_size; ++row) {
    const size_t at = start(rng);
    for (int col = 0; col < seq_len; ++col) {
      const unsigned char byte = static_cast<unsigned char>(text_[(at + static_cast<size_t>(col)) % text_.size()]);
      host[static_cast<size_t>(row) * static_cast<size_t>(seq_len) + static_cast<size_t>(col)] = byte;
    }
  }
  upload_ids(ids, host);
  return ids;
}

}  // namespace ncm
