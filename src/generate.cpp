#include "ncm/generate.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace ncm {
namespace {

constexpr int kChrOrder = 6;
constexpr double kChrBeta2 = 4.0;

struct NgramProfile {
  size_t length = 0;
  std::array<std::unordered_map<uint64_t, int>, kChrOrder> counts;
};

uint64_t pack_ngram(const std::string& text, size_t offset, int order) {
  uint64_t key = 0;
  for (int k = 0; k < order; ++k) {
    key = (key << 8) | static_cast<unsigned char>(text[offset + static_cast<size_t>(k)]);
  }
  return key;
}

NgramProfile make_profile(const std::string& text) {
  NgramProfile profile;
  profile.length = text.size();
  for (int order = 1; order <= kChrOrder; ++order) {
    if (text.size() < static_cast<size_t>(order)) break;
    const size_t total = text.size() - static_cast<size_t>(order) + 1;
    auto& map = profile.counts[static_cast<size_t>(order - 1)];
    map.reserve(total);
    for (size_t i = 0; i < total; ++i) {
      ++map[pack_ngram(text, i, order)];
    }
  }
  return profile;
}

float chrf_profiles(const NgramProfile& hyp, const NgramProfile& ref) {
  if (hyp.length == 0 && ref.length == 0) return 1.f;
  if (hyp.length == 0 || ref.length == 0) return 0.f;
  const int effective_order = static_cast<int>(std::min<size_t>(kChrOrder, std::max(hyp.length, ref.length)));
  double precision = 0.0;
  double recall = 0.0;
  for (int order = 1; order <= effective_order; ++order) {
    if (hyp.length < static_cast<size_t>(order) || ref.length < static_cast<size_t>(order)) continue;
    const size_t hyp_total = hyp.length - static_cast<size_t>(order) + 1;
    const size_t ref_total = ref.length - static_cast<size_t>(order) + 1;
    const auto& hmap = hyp.counts[static_cast<size_t>(order - 1)];
    const auto& rmap = ref.counts[static_cast<size_t>(order - 1)];
    const auto& smaller = hmap.size() <= rmap.size() ? hmap : rmap;
    const auto& larger = hmap.size() <= rmap.size() ? rmap : hmap;
    int overlap = 0;
    for (const auto& kv : smaller) {
      const auto found = larger.find(kv.first);
      if (found != larger.end()) overlap += std::min(kv.second, found->second);
    }
    precision += static_cast<double>(overlap) / static_cast<double>(hyp_total);
    recall += static_cast<double>(overlap) / static_cast<double>(ref_total);
  }
  precision /= static_cast<double>(effective_order);
  recall /= static_cast<double>(effective_order);
  const double denom = kChrBeta2 * precision + recall;
  if (!(denom > 0.0)) return 0.f;
  return static_cast<float>((1.0 + kChrBeta2) * precision * recall / denom);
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
  return chrf_profiles(make_profile(hypothesis), make_profile(reference));
}

size_t mbr_select(const std::vector<std::string>& candidates) {
  const size_t count = candidates.size();
  if (count == 0) throw std::invalid_argument("candidates");
  if (count == 1) return 0;
  std::vector<NgramProfile> profiles;
  profiles.reserve(count);
  for (const std::string& text : candidates) profiles.push_back(make_profile(text));
  size_t best = 0;
  double best_score = -1.0;
  for (size_t i = 0; i < count; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < count; ++j) {
      if (i == j) continue;
      sum += static_cast<double>(chrf_profiles(profiles[i], profiles[j]));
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
  if (cfg.batch_size != 1) throw std::invalid_argument("batch");
  if (candidates == 1 || !(cfg.temperature > 0.f)) return model.complete(codec, prompt, cfg, rng);

  SampleConfig batch_cfg = cfg;
  batch_cfg.batch_size = candidates;
  const std::vector<int64_t> flat = model.complete_batch(codec, prompt, batch_cfg, rng);
  const size_t seq = static_cast<size_t>(model.config().seq_len);
  std::vector<std::vector<int64_t>> windows;
  std::vector<std::string> replies;
  windows.reserve(static_cast<size_t>(candidates));
  replies.reserve(static_cast<size_t>(candidates));
  for (int i = 0; i < candidates; ++i) {
    const auto begin = flat.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(i) * seq);
    std::vector<int64_t> ids(begin, begin + static_cast<std::ptrdiff_t>(seq));
    replies.push_back(reply_text(ids, prompt.size(), plain, chatml));
    windows.push_back(std::move(ids));
  }
  return windows[mbr_select(replies)];
}

}  // namespace ncm
