#pragma once

#include "ncm/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ncm {

// Ids outside 0..255 throw byte.
std::string bytes_from_ids(const std::vector<int64_t>& ids);

// Bytes after prompt_len. A NUL ends the reply. Unless plain, a newline and
// "User:" ends it too. Trailing CR and LF are removed. prompt_len past the
// window throws seq_len.
std::string continuation(const std::string& window, size_t prompt_len, bool plain);

// Bytes after prompt_len. A NUL, <|im_end|>, or <|im_start|> ends the reply.
// The marker is left off. Trailing CR and LF are removed. A leading space
// stays. prompt_len past the window throws seq_len.
std::string chatml_continuation(const std::string& window, size_t prompt_len);

// Bytes of a window kept for the reply. A prompt has to fit in the rest.
// seq_len below 2 throws seq_len.
int reply_room(int seq_len);

// chrF of hypothesis against reference. Character n-grams of order 1
// through 6, beta 2. A byte is a character. Empty against empty is 1.
// Empty against any other string is 0.
float chrf(const std::string& hypothesis, const std::string& reference);

// Index of the string with the highest mean chrF against the others.
// That is the minimum Bayes risk pick in Kumbong et al., Appendix F.4:
// the candidate with the highest average similarity to the rest. The
// candidate is the hypothesis. An empty list throws candidates. One
// string returns 0. A tie keeps the earlier index.
size_t mbr_select(const std::vector<std::string>& candidates);

// candidates draws from complete. Returns the window whose reply has the
// highest mean chrF to the other replies. chatml cuts with
// chatml_continuation. Otherwise the cut is continuation, and plain is
// that flag. candidates below 1 throws candidates. plain together with
// chatml throws chatml. Temperature 0, and a single candidate, draw once.
std::vector<int64_t> mbr_complete(ConceptModel& model, Codec& codec, const std::string& prompt,
                                  const SampleConfig& cfg, int candidates, bool plain, bool chatml,
                                  std::mt19937& rng);

}  // namespace ncm
