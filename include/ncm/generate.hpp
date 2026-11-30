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

}  // namespace ncm
