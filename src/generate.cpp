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

std::string continuation(const std::string& window, size_t prompt_len, bool plain) {
  if (prompt_len > window.size()) throw std::invalid_argument("seq_len");
  std::string reply = window.substr(prompt_len);
  const size_t nul = reply.find('\0');
  if (nul != std::string::npos) reply.resize(nul);
  if (!plain) {
    const size_t cut = reply.find("\nUser:");
    if (cut != std::string::npos) reply.resize(cut);
  }
  while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r')) reply.pop_back();
  return reply;
}

std::string chatml_continuation(const std::string& window, size_t prompt_len) {
  if (prompt_len > window.size()) throw std::invalid_argument("seq_len");
  std::string reply = window.substr(prompt_len);
  const size_t nul = reply.find('\0');
  if (nul != std::string::npos) reply.resize(nul);
  const size_t end = reply.find("<|im_end|>");
  const size_t start = reply.find("<|im_start|>");
  size_t cut = std::string::npos;
  if (end != std::string::npos) cut = end;
  if (start != std::string::npos && start < cut) cut = start;
  if (cut != std::string::npos) reply.resize(cut);
  while (!reply.empty() && (reply.back() == '\n' || reply.back() == '\r')) reply.pop_back();
  return reply;
}

int reply_room(int seq_len) {
  if (seq_len < 2) throw std::invalid_argument("seq_len");
  int room = seq_len / 4;
  if (room < 1) room = 1;
  if (seq_len >= 16 && room < 8) room = 8;
  if (room > seq_len - 1) room = seq_len - 1;
  return room;
}

}  // namespace ncm
