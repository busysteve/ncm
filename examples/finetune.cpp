#include "cli.hpp"
#include "fit.hpp"

#include "ncm/dialogue.hpp"
#include "ncm/generate.hpp"

#include "nn/context.hpp"

#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

struct Options {
  std::filesystem::path from;
  std::filesystem::path json;
  std::filesystem::path chatml;
  std::filesystem::path out;
  int batch = 4;
  int codec_steps = 0;
  int steps = 200;
  int accum = 1;
  int warmup = 0;
  int log_every = 10;
  int ckpt_every = 100;
  float lr = 1e-4f;
  float min_lr = 1e-5f;
  bool min_lr_set = false;
  float wd = 0.1f;
  float clip = 1.f;
  uint32_t seed = 1;
  std::string prompt;
  bool prompt_set = false;
  bool plain = false;
  float temperature = 0.8f;
  int top_k = 16;
};

void usage() {
  std::fputs(
      "usage: finetune --from DIR (--json FILE | --chatml FILE) --out DIR [options]\n"
      "  --from DIR          checkpoint directory, read only\n"
      "  --json FILE         new dialogue JSON or JSON lines\n"
      "  --chatml FILE       ChatML documents. A blank line separates them.\n"
      "  --out DIR           new directory, different from --from\n"
      "  --codec-steps N     codec updates, 0 freezes it (default 0)\n"
      "  --steps N           generator updates (default 200)\n"
      "  --batch N           windows per step (default 4)\n"
      "  --accum N           windows per update (default 1)\n"
      "  --warmup N          linear warmup steps (default 0)\n"
      "  --log-every N       print every Nth step (default 10)\n"
      "  --ckpt-every N      save every Nth step (default 100)\n"
      "  --lr FLOAT          peak learning rate (default 1e-4)\n"
      "  --min-lr FLOAT      cosine floor (default one tenth of --lr)\n"
      "  --wd FLOAT          AdamW decay for this run (default 0.1)\n"
      "  --clip FLOAT        gradient clip, 0 skips it (default 1)\n"
      "  --seed N            window order and sampling (default 1)\n"
      "  --prompt TEXT       line to continue after training\n"
      "  --plain             continue --prompt as raw bytes\n"
      "                      --chatml wraps the line as a user turn instead\n"
      "  --temperature FLOAT 0 is greedy (default 0.8)\n"
      "  --top-k N           0 keeps every code (default 16)\n",
      stdout);
}

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      usage();
      std::exit(0);
    } else if (arg == "--from") {
      opt.from = ncm_example::need(argc, argv, i, "from");
    } else if (arg == "--json") {
      opt.json = ncm_example::need(argc, argv, i, "json");
    } else if (arg == "--chatml") {
      opt.chatml = ncm_example::need(argc, argv, i, "chatml");
    } else if (arg == "--out") {
      opt.out = ncm_example::need(argc, argv, i, "out");
    } else if (arg == "--batch") {
      opt.batch = ncm_example::parse_int(ncm_example::need(argc, argv, i, "batch"), "batch", 1);
    } else if (arg == "--codec-steps") {
      opt.codec_steps = ncm_example::parse_int(ncm_example::need(argc, argv, i, "codec_steps"), "codec_steps", 0);
    } else if (arg == "--steps") {
      opt.steps = ncm_example::parse_int(ncm_example::need(argc, argv, i, "steps"), "steps", 0);
    } else if (arg == "--accum") {
      opt.accum = ncm_example::parse_int(ncm_example::need(argc, argv, i, "accum"), "grad_accum_steps", 1);
    } else if (arg == "--warmup") {
      opt.warmup = ncm_example::parse_int(ncm_example::need(argc, argv, i, "warmup"), "warmup", 0);
    } else if (arg == "--log-every") {
      opt.log_every = ncm_example::parse_int(ncm_example::need(argc, argv, i, "log_every"), "log_every", 0);
    } else if (arg == "--ckpt-every") {
      opt.ckpt_every = ncm_example::parse_int(ncm_example::need(argc, argv, i, "ckpt_every"), "ckpt_every", 0);
    } else if (arg == "--lr") {
      opt.lr = ncm_example::parse_float(ncm_example::need(argc, argv, i, "lr"), "learning_rate");
    } else if (arg == "--min-lr") {
      opt.min_lr = ncm_example::parse_float(ncm_example::need(argc, argv, i, "min_lr"), "min_lr");
      opt.min_lr_set = true;
    } else if (arg == "--wd") {
      opt.wd = ncm_example::parse_float(ncm_example::need(argc, argv, i, "wd"), "weight_decay");
    } else if (arg == "--clip") {
      opt.clip = ncm_example::parse_float(ncm_example::need(argc, argv, i, "clip"), "grad_clip_norm");
    } else if (arg == "--seed") {
      opt.seed = ncm_example::parse_seed(ncm_example::need(argc, argv, i, "seed"));
    } else if (arg == "--prompt") {
      opt.prompt = ncm_example::need(argc, argv, i, "prompt");
      opt.prompt_set = true;
    } else if (arg == "--plain") {
      opt.plain = true;
    } else if (arg == "--temperature") {
      opt.temperature = ncm_example::parse_float(ncm_example::need(argc, argv, i, "temperature"), "temperature");
    } else if (arg == "--top-k") {
      opt.top_k = ncm_example::parse_int(ncm_example::need(argc, argv, i, "top_k"), "top_k", 0);
    } else {
      throw std::invalid_argument(ncm_example::flag_name(arg));
    }
  }
  if (opt.from.empty()) throw std::invalid_argument("from");
  if (!opt.json.empty() && !opt.chatml.empty()) throw std::invalid_argument("chatml");
  if (opt.json.empty() && opt.chatml.empty()) throw std::invalid_argument("json");
  if (!opt.chatml.empty() && opt.plain) throw std::invalid_argument("chatml");
  if (opt.out.empty()) throw std::invalid_argument("out");
  if (opt.codec_steps < 1 && opt.steps < 1) throw std::invalid_argument("steps");
  if (!opt.min_lr_set) opt.min_lr = opt.lr / 10.f;
  if (opt.codec_steps > 0 && opt.warmup > opt.codec_steps) throw std::invalid_argument("warmup");
  if (opt.steps > 0 && opt.warmup > opt.steps) throw std::invalid_argument("warmup");
  if (opt.prompt_set && opt.prompt.empty()) throw std::invalid_argument("prompt");
  return opt;
}

std::filesystem::path resolved_path(const std::filesystem::path& path) {
  const std::filesystem::path absolute = std::filesystem::absolute(path);
  std::error_code error;
  const std::filesystem::path resolved = std::filesystem::weakly_canonical(absolute, error);
  return error ? absolute.lexically_normal() : resolved;
}

std::string opening_of(const std::string& prose) {
  size_t begin = 0;
  while (begin < prose.size() && (prose[begin] == ' ' || prose[begin] == '\t' || prose[begin] == '\n' ||
                                   prose[begin] == '\r')) {
    ++begin;
  }
  size_t end = begin;
  while (end < prose.size() && end - begin < 48 && prose[end] != '\n' && prose[end] != '\r') ++end;
  return prose.substr(begin, end - begin);
}

std::string reply_of(ncm::ConceptModel& model, ncm::Codec& codec, const std::string& line, bool plain,
                     bool chatml, const ncm::SampleConfig& sample, std::mt19937& rng) {
  const std::string prompt =
      chatml ? ncm::chatml_prompt(line) : (plain ? line : "User: " + line + "\nAssistant:");
  const std::vector<int64_t> ids = model.complete(codec, prompt, sample, rng);
  const std::string window = ncm::bytes_from_ids(ids);
  std::string reply =
      chatml ? ncm::chatml_continuation(window, prompt.size()) : ncm::continuation(window, prompt.size(), plain);
  if (!chatml && !plain && !reply.empty() && reply.front() == ' ') reply.erase(reply.begin());
  return reply;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    const std::filesystem::path codec_path = opt.from / "codec.bin";
    const std::filesystem::path model_path = opt.from / "model.bin";
    if (!std::filesystem::is_regular_file(codec_path) || !std::filesystem::is_regular_file(model_path)) {
      throw std::invalid_argument("from");
    }
    if (std::filesystem::exists(opt.out) && !std::filesystem::is_directory(opt.out)) {
      throw std::invalid_argument("out");
    }
    if (resolved_path(opt.from) == resolved_path(opt.out)) throw std::invalid_argument("out");
    const bool chatml = !opt.chatml.empty();
    ncm::Dialogue dialogue;
    std::string text;
    std::size_t turns = 0;
    std::string first_user;
    if (chatml) {
      if (!std::filesystem::is_regular_file(opt.chatml)) throw std::invalid_argument("chatml");
      const ncm::ChatMLCorpus corpus = ncm::load_chatml(opt.chatml);
      text = corpus.text;
      turns = corpus.turns;
      first_user = corpus.first_user;
    } else {
      if (!std::filesystem::is_regular_file(opt.json)) throw std::invalid_argument("json");
      dialogue = ncm::load_dialogue(opt.json);
      text = ncm::dialogue_text(dialogue);
      turns = dialogue.turns.size();
    }
    std::string prompt = opt.prompt;
    bool plain = opt.plain;
    if (!opt.prompt_set) {
      if (chatml) {
        prompt = first_user;
      } else if (!dialogue.turns.empty()) {
        prompt = dialogue.turns.front().user;
      } else {
        prompt = opening_of(dialogue.prose);
        plain = true;
      }
    }
    if (prompt.empty()) throw std::invalid_argument("prompt");

    nn::Context ctx;
    ncm::Codec codec = ncm::Codec::load(ctx, codec_path);
    ncm::ConceptModel model = ncm::ConceptModel::load(ctx, model_path);
    ncm::require_pair(codec.config(), model.config());
    if (!std::isfinite(opt.wd) || opt.wd < 0.f) throw std::invalid_argument("weight_decay");
    if (!(opt.temperature >= 0.f) || !std::isfinite(opt.temperature)) throw std::invalid_argument("temperature");
    if (opt.top_k < 0 || opt.top_k > model.config().codebook_size) throw std::invalid_argument("top_k");
    const std::string full_prompt =
        chatml ? ncm::chatml_prompt(prompt) : (plain ? prompt : "User: " + prompt + "\nAssistant:");
    const int seq = codec.config().seq_len;
    if (full_prompt.size() > static_cast<size_t>(seq - ncm::reply_room(seq))) throw std::invalid_argument("seq_len");

    ncm_example::FitRequest fit;
    fit.lr = opt.lr;
    fit.min_lr = opt.min_lr;
    fit.weight_decay = opt.wd;
    fit.batch_size = opt.batch;
    fit.codec_steps = opt.codec_steps;
    fit.model_steps = opt.steps;
    fit.grad_accum_steps = opt.accum;
    fit.warmup_steps = opt.warmup;
    fit.log_every = opt.log_every;
    fit.ckpt_every = opt.ckpt_every;
    fit.grad_clip_norm = opt.clip;
    fit.codec_path = opt.out / "codec.bin";
    fit.model_path = opt.out / "model.bin";
    fit.stop_flag = &g_stop;
    if (fit.codec_steps > 0) ncm::validate(ncm_example::make_config(fit, fit.codec_steps, fit.codec_path));
    if (fit.model_steps > 0) ncm::validate(ncm_example::make_config(fit, fit.model_steps, fit.model_path));

    std::filesystem::create_directories(opt.out);
    std::printf("turns %zu\n", turns);
    std::printf("bytes %zu\n", text.size());
    std::printf("seq_len %d\n", codec.config().seq_len);
    if (opt.codec_steps < 1) {
      std::printf("codec frozen\n");
    }
    std::fflush(stdout);

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    ncm::Corpus corpus(text);
    std::mt19937 rng(opt.seed);
    bool stopped = ncm_example::fit_codec(ctx, codec, corpus, fit, rng);
    if (fit.codec_steps < 1) codec.save(fit.codec_path);
    if (!stopped) {
      stopped = ncm_example::fit_model(ctx, model, codec, corpus, fit, rng);
      if (fit.model_steps < 1) model.save(fit.model_path);
    } else if (!std::filesystem::is_regular_file(fit.model_path)) {
      model.save(fit.model_path);
    }
    std::printf("wrote %s\n", fit.codec_path.string().c_str());
    std::printf("wrote %s\n", fit.model_path.string().c_str());
    std::fflush(stdout);
    if (stopped) return 0;

    ncm::SampleConfig sample;
    sample.batch_size = 1;
    sample.temperature = opt.temperature;
    sample.top_k = opt.top_k;
    const std::string reply = reply_of(model, codec, prompt, plain, chatml, sample, rng);
    std::printf("prompt: %s\n", prompt.c_str());
    std::printf("reply: %s\n", reply.c_str());
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "finetune: %s\n", error.what());
    return 1;
  }
}
