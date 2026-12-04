#include "cli.hpp"

#include "ncm/codec.hpp"
#include "ncm/dialogue.hpp"
#include "ncm/generate.hpp"
#include "ncm/model.hpp"

#include "nn/context.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::filesystem::path model;
  float temperature = 0.8f;
  int top_k = 16;
  int candidates = 16;
  uint32_t seed = 1;
  std::string once;
  bool has_once = false;
  bool plain = false;
  bool chatml = false;
};

enum class Style { Tags, Plain, ChatML };

Style style_of(const Options& opt) {
  if (opt.plain && opt.chatml) throw std::invalid_argument("chatml");
  if (opt.chatml) return Style::ChatML;
  if (opt.plain) return Style::Plain;
  return Style::Tags;
}

struct Turn {
  std::string user;
  std::string assistant;
};

void usage() {
  std::fputs(
      "usage: chat --model DIR [options]\n"
      "  --model DIR         directory with codec.bin and model.bin\n"
      "  --temperature FLOAT 0 is greedy (default 0.8)\n"
      "  --top-k N           0 keeps every code (default 16)\n"
      "  --candidates N      MBR samples. 1 is one draw (default 16)\n"
      "  --seed N            sampling rng (default 1)\n"
      "  --once TEXT         one reply, then exit\n"
      "  --plain             continue TEXT with no User / Assistant tags\n"
      "  --chatml            prompt is <|im_start|>user / <|im_start|>assistant\n"
      "                      the reply stops at <|im_end|> or <|im_start|>\n",
      stdout);
}

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      usage();
      std::exit(0);
    } else if (arg == "--model") {
      opt.model = ncm_example::need(argc, argv, i, "model");
    } else if (arg == "--temperature") {
      opt.temperature = ncm_example::parse_float(ncm_example::need(argc, argv, i, "temperature"), "temperature");
    } else if (arg == "--top-k") {
      opt.top_k = ncm_example::parse_int(ncm_example::need(argc, argv, i, "top_k"), "top_k", 0);
    } else if (arg == "--candidates") {
      opt.candidates = ncm_example::parse_int(ncm_example::need(argc, argv, i, "candidates"), "candidates", 1);
    } else if (arg == "--seed") {
      opt.seed = ncm_example::parse_seed(ncm_example::need(argc, argv, i, "seed"));
    } else if (arg == "--once") {
      opt.once = ncm_example::need(argc, argv, i, "prompt");
      opt.has_once = true;
    } else if (arg == "--plain") {
      opt.plain = true;
    } else if (arg == "--chatml") {
      opt.chatml = true;
    } else {
      throw std::invalid_argument(ncm_example::flag_name(arg));
    }
  }
  if (opt.model.empty()) throw std::invalid_argument("model");
  if (opt.plain && opt.chatml) throw std::invalid_argument("chatml");
  if (opt.has_once && opt.once.empty()) throw std::invalid_argument("prompt");
  return opt;
}

std::string build_prompt(const std::vector<Turn>& history, const std::string& line, Style style) {
  std::string prompt;
  for (const Turn& turn : history) {
    if (style == Style::Plain) {
      prompt += turn.user;
      prompt += turn.assistant;
      prompt += '\n';
    } else if (style == Style::ChatML) {
      prompt += "<|im_start|>user\n";
      prompt += turn.user;
      prompt += "<|im_end|>\n<|im_start|>assistant\n";
      prompt += turn.assistant;
      prompt += "<|im_end|>\n";
    } else {
      prompt += "User: ";
      prompt += turn.user;
      prompt += "\nAssistant: ";
      prompt += turn.assistant;
      prompt += '\n';
    }
  }
  if (style == Style::Plain) {
    prompt += line;
  } else if (style == Style::ChatML) {
    prompt += ncm::chatml_prompt(line);
  } else {
    prompt += "User: ";
    prompt += line;
    prompt += "\nAssistant:";
  }
  return prompt;
}

void print_reply(const std::string& reply, Style style) {
  const char* shown = reply.data();
  size_t count = reply.size();
  if (style == Style::Tags && count > 0 && reply.front() == ' ') {
    ++shown;
    --count;
  }
  std::fputs("model> ", stdout);
  std::fwrite(shown, 1, count, stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

void answer(ncm::ConceptModel& model, ncm::Codec& codec, std::vector<Turn>& history, const std::string& line,
            Style style, const ncm::SampleConfig& sample, int candidates, std::mt19937& rng, bool commit) {
  std::vector<Turn> kept = history;
  std::string prompt = build_prompt(kept, line, style);
  const int seq = model.config().seq_len;
  const size_t budget = static_cast<size_t>(seq - ncm::reply_room(seq));
  while (prompt.size() > budget && !kept.empty()) {
    kept.erase(kept.begin());
    prompt = build_prompt(kept, line, style);
  }
  if (prompt.empty() || prompt.size() > budget) throw std::invalid_argument("seq_len");
  const std::vector<int64_t> ids = ncm::mbr_complete(model, codec, prompt, sample, candidates,
                                                     style == Style::Plain, style == Style::ChatML, rng);
  const std::string window = ncm::bytes_from_ids(ids);
  const std::string reply = style == Style::ChatML ? ncm::chatml_continuation(window, prompt.size())
                                                   : ncm::continuation(window, prompt.size(), style == Style::Plain);
  print_reply(reply, style);
  if (commit) {
    std::string stored = reply;
    // build_prompt emits "\nAssistant: " with one space, so avoid doubling a leading space.
    if (style == Style::Tags && !stored.empty() && stored.front() == ' ') stored.erase(stored.begin());
    history = std::move(kept);
    history.push_back(Turn{line, std::move(stored)});
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    const std::filesystem::path codec_path = opt.model / "codec.bin";
    const std::filesystem::path model_path = opt.model / "model.bin";
    if (!std::filesystem::is_regular_file(codec_path) || !std::filesystem::is_regular_file(model_path)) {
      throw std::invalid_argument("model");
    }
    nn::Context ctx;
    ncm::Codec codec = ncm::Codec::load(ctx, codec_path);
    ncm::ConceptModel model = ncm::ConceptModel::load(ctx, model_path);
    ncm::require_pair(codec.config(), model.config());
    if (!(opt.temperature >= 0.f) || !std::isfinite(opt.temperature)) throw std::invalid_argument("temperature");
    if (opt.top_k < 0 || opt.top_k > model.config().codebook_size) throw std::invalid_argument("top_k");
    ncm::SampleConfig sample;
    sample.batch_size = 1;
    sample.temperature = opt.temperature;
    sample.top_k = opt.top_k;
    std::mt19937 rng(opt.seed);
    std::vector<Turn> history;
    if (opt.has_once) {
      answer(model, codec, history, opt.once, style_of(opt), sample, opt.candidates, rng, false);
      return 0;
    }
    std::string line;
    while (true) {
      std::fputs("you> ", stdout);
      std::fflush(stdout);
      if (!std::getline(std::cin, line)) return 0;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty()) continue;
      if (line == "/quit") return 0;
      if (line == "/reset") {
        history.clear();
        continue;
      }
      try {
        answer(model, codec, history, line, style_of(opt), sample, opt.candidates, rng, true);
      } catch (const std::exception& error) {
        std::fprintf(stderr, "chat: %s\n", error.what());
      }
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "chat: %s\n", error.what());
    return 1;
  }
}
