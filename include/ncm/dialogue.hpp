#pragma once

#include <cstddef>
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

// One ChatML turn. role is user, assistant, or system.
struct ChatMLTurn {
  std::string role;
  std::string content;
};

// text is the canonical document and ends with a newline.
struct ChatMLDocument {
  std::vector<ChatMLTurn> turns;
  std::string text;
};

// documents are the blank-line separated blocks. text joins them with a
// blank line. turns counts assistant roles. first_user is the first user
// content. Throws chatml when the text has no such document.
struct ChatMLCorpus {
  std::vector<ChatMLDocument> documents;
  std::string text;
  std::string first_user;
  std::size_t turns = 0;
};

// A document is <|im_start|>role, a newline, the text, and <|im_end|>.
// A blank line separates documents. Throws chatml.
ChatMLCorpus parse_chatml(const std::string& text);

// Reads the file and parses it. A missing or empty file throws chatml.
ChatMLCorpus load_chatml(const std::filesystem::path& path);

// <|im_start|>user\n + user + <|im_end|>\n<|im_start|>assistant\n
// An empty user throws chatml.
std::string chatml_prompt(const std::string& user);

}  // namespace ncm
