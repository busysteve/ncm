#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ncm {

// One User / Assistant turn. The rendered line is "User: " + user + "\nAssistant: " + assistant.
struct DialogueTurn {
  std::string user;
  std::string assistant;
};

// turns come from user/assistant objects, messages, or conversations.
// prose is the text fields. bytes is that input in encounter order.
// A system role is left out.
struct Dialogue {
  std::vector<DialogueTurn> turns;
  std::string prose;
  std::string bytes;
};

// Throws json. An empty document, a broken value, or an unfinished turn is json.
Dialogue parse_dialogue(const std::string& json);

// Reads the file and parses it. A missing or empty file throws json.
Dialogue load_dialogue(const std::filesystem::path& path);

// dialogue.bytes. Throws text when that string is empty.
std::string dialogue_text(const Dialogue& dialogue);

}  // namespace ncm
