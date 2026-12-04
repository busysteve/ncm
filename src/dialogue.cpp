#include "ncm/dialogue.hpp"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace ncm {
namespace {

constexpr int kMaxDepth = 64;

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
  Type type = Type::Null;
  bool boolean = false;
  std::string text;
  std::vector<Value> array;
  std::vector<std::pair<std::string, Value>> object;
};

const Value* find(const Value& object, const char* key) {
  for (const std::pair<std::string, Value>& member : object.object) {
    if (member.first == key) return &member.second;
  }
  return nullptr;
}

struct Parser {
  const std::string& in;
  size_t pos = 0;

  [[noreturn]] void fail() const { throw std::invalid_argument("json"); }

  void skip() {
    while (pos < in.size()) {
      const unsigned char c = static_cast<unsigned char>(in[pos]);
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos;
      else break;
    }
  }

  char peek() {
    skip();
    if (pos >= in.size()) fail();
    return in[pos];
  }

  char get() {
    const char c = peek();
    ++pos;
    return c;
  }

  void expect(const char* word) {
    skip();
    for (const char* cursor = word; *cursor != '\0'; ++cursor) {
      if (pos >= in.size() || in[pos] != *cursor) fail();
      ++pos;
    }
  }

  uint32_t hex4() {
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      if (pos >= in.size()) fail();
      const unsigned char c = static_cast<unsigned char>(in[pos++]);
      value <<= 4;
      if (c >= '0' && c <= '9') value += static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value += static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value += static_cast<uint32_t>(c - 'A' + 10);
      else fail();
    }
    return value;
  }

  void append_utf8(std::string& out, uint32_t cp) {
    if (cp > 0x10FFFF) fail();
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  std::string parse_string() {
    if (get() != '"') fail();
    std::string out;
    while (pos < in.size()) {
      const unsigned char c = static_cast<unsigned char>(in[pos++]);
      if (c == '"') return out;
      if (c < 0x20) fail();
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (pos >= in.size()) fail();
      const char esc = in[pos++];
      switch (esc) {
        case '"':
        case '\\':
        case '/':
          out.push_back(esc);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xDC00 && cp <= 0xDFFF) fail();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (pos + 1 >= in.size() || in[pos] != '\\' || in[pos + 1] != 'u') fail();
            pos += 2;
            const uint32_t low = hex4();
            if (low < 0xDC00 || low > 0xDFFF) fail();
            cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail();
      }
    }
    fail();
  }

  void skip_number() {
    skip();
    const size_t start = pos;
    if (pos < in.size() && in[pos] == '-') ++pos;
    if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) fail();
    if (in[pos] == '0') {
      ++pos;
    } else {
      while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
    }
    if (pos < in.size() && in[pos] == '.') {
      ++pos;
      if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) fail();
      while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
    }
    if (pos < in.size() && (in[pos] == 'e' || in[pos] == 'E')) {
      ++pos;
      if (pos < in.size() && (in[pos] == '+' || in[pos] == '-')) ++pos;
      if (pos >= in.size() || !std::isdigit(static_cast<unsigned char>(in[pos]))) fail();
      while (pos < in.size() && std::isdigit(static_cast<unsigned char>(in[pos]))) ++pos;
    }
    if (pos == start) fail();
  }

  Value parse_value(int depth);

  Value parse_array(int depth) {
    if (get() != '[') fail();
    Value node;
    node.type = Type::Array;
    skip();
    if (pos < in.size() && in[pos] == ']') {
      ++pos;
      return node;
    }
    while (true) {
      node.array.push_back(parse_value(depth + 1));
      const char sep = get();
      if (sep == ']') break;
      if (sep != ',') fail();
    }
    return node;
  }

  Value parse_object(int depth) {
    if (get() != '{') fail();
    Value node;
    node.type = Type::Object;
    skip();
    if (pos < in.size() && in[pos] == '}') {
      ++pos;
      return node;
    }
    while (true) {
      std::string key = parse_string();
      if (get() != ':') fail();
      node.object.push_back({std::move(key), parse_value(depth + 1)});
      const char sep = get();
      if (sep == '}') break;
      if (sep != ',') fail();
    }
    return node;
  }
};

Value Parser::parse_value(int depth) {
  if (depth > kMaxDepth) fail();
  const char c = peek();
  if (c == '"') {
    Value node;
    node.type = Type::String;
    node.text = parse_string();
    return node;
  }
  if (c == '{') return parse_object(depth);
  if (c == '[') return parse_array(depth);
  if (c == 't') {
    expect("true");
    Value node;
    node.type = Type::Bool;
    node.boolean = true;
    return node;
  }
  if (c == 'f') {
    expect("false");
    Value node;
    node.type = Type::Bool;
    return node;
  }
  if (c == 'n') {
    expect("null");
    return Value{};
  }
  if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
    skip_number();
    Value node;
    node.type = Type::Number;
    return node;
  }
  fail();
}

std::string role_name(const Value& message) {
  const Value* role = find(message, "role");
  if (role == nullptr) role = find(message, "from");
  if (role == nullptr || role->type != Type::String) throw std::invalid_argument("json");
  if (role->text == "user" || role->text == "human") return "user";
  if (role->text == "assistant" || role->text == "gpt") return "assistant";
  if (role->text == "system") return "system";
  throw std::invalid_argument("json");
}

std::string content_text(const Value& message) {
  const Value* content = find(message, "content");
  if (content == nullptr) content = find(message, "value");
  if (content == nullptr || content->type != Type::String) throw std::invalid_argument("json");
  return content->text;
}

void append_turn(Dialogue& out, DialogueTurn turn) {
  out.bytes += "User: ";
  out.bytes += turn.user;
  out.bytes += "\nAssistant: ";
  out.bytes += turn.assistant;
  out.bytes += '\n';
  out.turns.push_back(std::move(turn));
}

void append_prose(Dialogue& out, const std::string& prose) {
  if (prose.empty()) return;
  if (!out.prose.empty() && out.prose.back() != '\n') out.prose.push_back('\n');
  out.prose += prose;
  out.bytes += prose;
  if (out.bytes.back() != '\n') out.bytes.push_back('\n');
}

void absorb_messages(const Value& messages, Dialogue& out) {
  if (messages.type != Type::Array || messages.array.empty()) throw std::invalid_argument("json");
  std::string user;
  std::string assistant;
  bool have_user = false;
  bool have_assistant = false;
  int written = 0;
  auto flush = [&]() {
    if (!have_user || !have_assistant || user.empty() || assistant.empty()) throw std::invalid_argument("json");
    append_turn(out, DialogueTurn{user, assistant});
    user.clear();
    assistant.clear();
    have_user = false;
    have_assistant = false;
    ++written;
  };
  for (const Value& message : messages.array) {
    if (message.type != Type::Object) throw std::invalid_argument("json");
    const std::string role = role_name(message);
    const std::string text = content_text(message);
    if (role == "system") continue;
    if (role == "user") {
      if (have_assistant) flush();
      if (have_user) user.push_back('\n');
      user += text;
      have_user = true;
    } else {
      if (!have_user) throw std::invalid_argument("json");
      if (have_assistant) assistant.push_back('\n');
      assistant += text;
      have_assistant = true;
    }
  }
  if (have_user || have_assistant) flush();
  if (written == 0) throw std::invalid_argument("json");
}

void absorb(const Value& node, Dialogue& out) {
  if (node.type == Type::Array) {
    if (node.array.empty()) throw std::invalid_argument("json");
    for (const Value& child : node.array) absorb(child, out);
    return;
  }
  if (node.type != Type::Object) throw std::invalid_argument("json");
  if (const Value* messages = find(node, "messages")) {
    absorb_messages(*messages, out);
    return;
  }
  if (const Value* conversations = find(node, "conversations")) {
    absorb_messages(*conversations, out);
    return;
  }
  const Value* user = find(node, "user");
  const Value* assistant = find(node, "assistant");
  if (user != nullptr || assistant != nullptr) {
    if (user == nullptr || assistant == nullptr || user->type != Type::String || assistant->type != Type::String ||
        user->text.empty() || assistant->text.empty()) {
      throw std::invalid_argument("json");
    }
    append_turn(out, DialogueTurn{user->text, assistant->text});
    return;
  }
  if (const Value* exchanges = find(node, "exchanges")) {
    absorb(*exchanges, out);
    return;
  }
  if (const Value* data = find(node, "data")) {
    absorb(*data, out);
    return;
  }
  if (const Value* text = find(node, "text")) {
    if (text->type != Type::String) throw std::invalid_argument("json");
    append_prose(out, text->text);
    return;
  }
  throw std::invalid_argument("json");
}

}  // namespace

Dialogue parse_dialogue(const std::string& json) {
  Parser parser{json, 0};
  if (parser.in.size() >= 3 && static_cast<unsigned char>(parser.in[0]) == 0xEF &&
      static_cast<unsigned char>(parser.in[1]) == 0xBB && static_cast<unsigned char>(parser.in[2]) == 0xBF) {
    parser.pos = 3;
  }
  parser.skip();
  if (parser.pos >= parser.in.size()) throw std::invalid_argument("json");
  Dialogue out;
  while (parser.pos < parser.in.size()) {
    absorb(parser.parse_value(0), out);
    parser.skip();
  }
  return out;
}

Dialogue load_dialogue(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::invalid_argument("json");
  const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (data.empty()) throw std::invalid_argument("json");
  return parse_dialogue(data);
}

std::string dialogue_text(const Dialogue& dialogue) {
  if (dialogue.bytes.empty()) throw std::invalid_argument("text");
  return dialogue.bytes;
}

namespace {

constexpr const char* kStart = "<|im_start|>";
constexpr const char* kEnd = "<|im_end|>";

[[noreturn]] void bad_chatml() { throw std::invalid_argument("chatml"); }

bool blank_span(const std::string& text, std::size_t begin, std::size_t end) {
  for (std::size_t k = begin; k < end; ++k) {
    const unsigned char c = static_cast<unsigned char>(text[k]);
    if (c != ' ' && c != '\t' && c != '\r') return false;
  }
  return true;
}

bool known_role(const std::string& role) {
  return role == "user" || role == "assistant" || role == "system";
}

// Skips blank lines starting at `i`, advancing `i` to the first non-blank line or end.
// Returns true if at least one blank line was skipped.
bool skip_blank_lines(const std::string& text, std::size_t& i) {
  bool skipped = false;
  while (i < text.size()) {
    const std::size_t nl = text.find('\n', i);
    const std::size_t line_end = nl == std::string::npos ? text.size() : nl;
    if (!blank_span(text, i, line_end)) break;
    skipped = true;
    if (nl == std::string::npos) {
      i = text.size();
      break;
    }
    i = nl + 1;
  }
  return skipped;
}

std::string render_turn(const ChatMLTurn& turn) {
  std::string out;
  out.reserve(turn.role.size() + turn.content.size() + 32);
  out += kStart;
  out += turn.role;
  out.push_back('\n');
  out += turn.content;
  out += kEnd;
  out.push_back('\n');
  return out;
}

}  // namespace

ChatMLCorpus parse_chatml(const std::string& text) {
  const std::string start = kStart;
  const std::string end = kEnd;
  std::size_t i = 0;
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
      static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
    i = 3;
  }
  skip_blank_lines(text, i);
  if (i >= text.size()) bad_chatml();

  ChatMLCorpus corpus;
  while (i < text.size()) {
    ChatMLDocument doc;
    while (i < text.size()) {
      if (text.compare(i, start.size(), start) != 0) bad_chatml();
      i += start.size();
      const std::size_t nl = text.find('\n', i);
      if (nl == std::string::npos) bad_chatml();
      std::string role = text.substr(i, nl - i);
      if (!role.empty() && role.back() == '\r') role.pop_back();
      if (!known_role(role)) bad_chatml();
      i = nl + 1;
      const std::size_t at = text.find(end, i);
      if (at == std::string::npos) bad_chatml();
      std::string content = text.substr(i, at - i);
      // Reject an unclosed turn that swallowed the next <|im_start|>.
      if (content.find(start) != std::string::npos) bad_chatml();
      if (!content.empty() && content.back() == '\n') content.pop_back();
      if (!content.empty() && content.back() == '\r') content.pop_back();
      if (content.empty()) bad_chatml();
      doc.turns.push_back(ChatMLTurn{std::move(role), std::move(content)});
      i = at + end.size();
      if (i < text.size() && text[i] == '\r') ++i;
      if (i < text.size() && text[i] == '\n') {
        ++i;
      } else if (i != text.size()) {
        bad_chatml();
      }
      // One or more blank lines outside a turn separate documents.
      if (skip_blank_lines(text, i)) break;
    }
    if (doc.turns.empty()) bad_chatml();
    for (const ChatMLTurn& turn : doc.turns) {
      doc.text += render_turn(turn);
      if (turn.role == "assistant") ++corpus.turns;
      if (corpus.first_user.empty() && turn.role == "user") corpus.first_user = turn.content;
    }
    corpus.documents.push_back(std::move(doc));
  }
  if (corpus.documents.empty() || corpus.first_user.empty()) bad_chatml();
  for (std::size_t idx = 0; idx < corpus.documents.size(); ++idx) {
    if (idx != 0) corpus.text.push_back('\n');
    corpus.text += corpus.documents[idx].text;
  }
  return corpus;
}

ChatMLCorpus load_chatml(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) bad_chatml();
  const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (data.empty()) bad_chatml();
  return parse_chatml(data);
}

std::string chatml_prompt(const std::string& user) {
  if (user.empty()) bad_chatml();
  std::string out;
  out.reserve(user.size() + 48);
  out += kStart;
  out += "user\n";
  out += user;
  out += kEnd;
  out += "\n";
  out += kStart;
  out += "assistant\n";
  return out;
}

}  // namespace ncm
