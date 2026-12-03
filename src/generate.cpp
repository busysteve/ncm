#include "ncm/generate.hpp"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace ncm {
namespace {

constexpr int kChrOrder = 6;
constexpr double kChrBeta2 = 4.0;

int overlap_ngrams(const std::string& hypothesis, const std::string& reference, int order) {
  const int n = order;
  const int hyp_total = static_cast<int>(hypothesis.size()) - n + 1;
  const int ref_total = static_cast<int>(reference.size()) - n + 1;
  if (hyp_total <= 0 || ref_total <= 0) return 0;
  std::unordered_map<std::string, int> counts;
  counts.reserve(static_cast<size_t>(hyp_total));
  for (int i = 0; i < hyp_total; ++i) {
    ++counts[hypothesis.substr(static_cast<size_t>(i), static_cast<size_t>(n))];
  }
  int overlap = 0;
  for (int i = 0; i < ref_total; ++i) {
    const auto found = counts.find(reference.substr(static_cast<size_t>(i), static_cast<size_t>(n)));
    if (found == counts.end() || found->second == 0) continue;
    --found->second;
    ++overlap;
  }
  return overlap;
}

std::string reply_text(const std::vector<int64_t>& ids, size_t prompt_len, bool plain, bool chatml) {
  const std::string window = bytes_from_ids(ids);
  if (chatml) return chatml_continuation(window, prompt_len);
  return continuation(window, prompt_len, plain);
}

}  // namespace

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

float chrf(const std::string& hypothesis, const std::string& reference) {
  if (hypothesis.empty() && reference.empty()) return 1.f;
  double precision = 0.0;
  double recall = 0.0;
  for (int order = 1; order <= kChrOrder; ++order) {
    const int hyp_total = static_cast<int>(hypothesis.size()) - order + 1;
    const int ref_total = static_cast<int>(reference.size()) - order + 1;
    if (hyp_total <= 0 || ref_total <= 0) continue;
    const double overlap = static_cast<double>(overlap_ngrams(hypothesis, reference, order));
    precision += overlap / static_cast<double>(hyp_total);
    recall += overlap / static_cast<double>(ref_total);
  }
  precision /= static_cast<double>(kChrOrder);
  recall /= static_cast<double>(kChrOrder);
  const double denom = kChrBeta2 * precision + recall;
  if (!(denom > 0.0)) return 0.f;
  return static_cast<float>((1.0 + kChrBeta2) * precision * recall / denom);
}

size_t mbr_select(const std::vector<std::string>& candidates) {
  const size_t count = candidates.size();
  if (count == 0) throw std::invalid_argument("candidates");
  if (count == 1) return 0;
  size_t best = 0;
  double best_score = -1.0;
  for (size_t i = 0; i < count; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < count; ++j) {
      if (i == j) continue;
      sum += static_cast<double>(chrf(candidates[i], candidates[j]));
    }
    const double mean = sum / static_cast<double>(count - 1);
    if (mean > best_score) {
      best_score = mean;
      best = i;
    }
  }
  return best;
}

std::vector<int64_t> mbr_complete(ConceptModel& model, Codec& codec, const std::string& prompt,
                                  const SampleConfig& cfg, int candidates, bool plain, bool chatml,
                                  std::mt19937& rng) {
  if (candidates < 1) throw std::invalid_argument("candidates");
  if (plain && chatml) throw std::invalid_argument("chatml");
  if (candidates == 1 || !(cfg.temperature > 0.f)) return model.complete(codec, prompt, cfg, rng);

  std::vector<std::vector<int64_t>> windows;
  std::vector<std::string> replies;
  windows.reserve(static_cast<size_t>(candidates));
  replies.reserve(static_cast<size_t>(candidates));
  for (int i = 0; i < candidates; ++i) {
    std::vector<int64_t> ids = model.complete(codec, prompt, cfg, rng);
    replies.push_back(reply_text(ids, prompt.size(), plain, chatml));
    windows.push_back(std::move(ids));
  }
  return windows[mbr_select(replies)];
}

}  // namespace ncm
