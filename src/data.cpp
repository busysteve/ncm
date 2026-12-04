#include "ncm/data.hpp"

#include "device.hpp"

#include <stdexcept>
#include <vector>

namespace ncm {
namespace {

bool starts_with_at(const std::string& text, size_t pos, const char* prefix, size_t len) {
  return pos + len <= text.size() && text.compare(pos, len, prefix, len) == 0;
}

std::vector<size_t> find_boundaries(const std::string& text) {
  std::vector<size_t> out;
  constexpr const char kUser[] = "User: ";
  constexpr size_t kUserLen = sizeof(kUser) - 1;
  constexpr const char kChatML[] = "<|im_start|>user\n";
  constexpr size_t kChatMLLen = sizeof(kChatML) - 1;
  constexpr const char kChatMLSys[] = "<|im_start|>system\n";
  constexpr size_t kChatMLSysLen = sizeof(kChatMLSys) - 1;

  if (starts_with_at(text, 0, kUser, kUserLen) || starts_with_at(text, 0, kChatML, kChatMLLen) ||
      starts_with_at(text, 0, kChatMLSys, kChatMLSysLen)) {
    out.push_back(0);
  }
  for (size_t i = 0; i + 1 < text.size(); ++i) {
    if (text[i] != '\n') continue;
    const size_t next = i + 1;
    if (starts_with_at(text, next, kUser, kUserLen) || starts_with_at(text, next, kChatML, kChatMLLen) ||
        starts_with_at(text, next, kChatMLSys, kChatMLSysLen)) {
      out.push_back(next);
    }
  }
  return out;
}

}  // namespace

Corpus::Corpus(std::string text) : text_(std::move(text)), boundaries_(find_boundaries(text_)) {
  if (text_.empty()) throw std::invalid_argument("text");
}

nn::IndexTensor Corpus::batch(nn::Context& ctx, int batch_size, int seq_len, std::mt19937& rng) const {
  if (seq_len < 1) throw std::invalid_argument("seq_len");
  if (batch_size < 1) throw std::invalid_argument("batch");
  nn::IndexTensor ids(ctx, {batch_size, seq_len});
  std::uniform_int_distribution<size_t> any_start(0, text_.size() - 1);
  std::uniform_int_distribution<size_t> bound_pick(0, boundaries_.empty() ? 0 : boundaries_.size() - 1);
  std::uniform_int_distribution<int> coin(0, 1);
  std::vector<int64_t> host(static_cast<size_t>(batch_size) * static_cast<size_t>(seq_len));
  for (int row = 0; row < batch_size; ++row) {
    // Mix turn-aligned starts (matching prompted inference) with uniform byte offsets.
    const size_t at = (!boundaries_.empty() && coin(rng) == 0) ? boundaries_[bound_pick(rng)] : any_start(rng);
    for (int col = 0; col < seq_len; ++col) {
      const unsigned char byte = static_cast<unsigned char>(text_[(at + static_cast<size_t>(col)) % text_.size()]);
      host[static_cast<size_t>(row) * static_cast<size_t>(seq_len) + static_cast<size_t>(col)] = byte;
    }
  }
  upload_ids(ids, host);
  return ids;
}

}  // namespace ncm
