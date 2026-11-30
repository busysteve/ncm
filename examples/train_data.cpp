#include "cli.hpp"
#include "fit.hpp"

#include "ncm/dialogue.hpp"

#include "nn/context.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

namespace {

struct Options {
  std::filesystem::path json;
  std::filesystem::path chatml;
  std::filesystem::path out;
  std::string preset = "tiny";
  int batch = 4;
  int codec_steps = 200;
  int steps = 200;
  int accum = 1;
  int warmup = 0;
  int log_every = 10;
  int ckpt_every = 100;
  float lr = 3e-4f;
  float min_lr = 3e-5f;
  bool min_lr_set = false;
  float wd = 0.1f;
  float clip = 1.f;
  uint32_t seed = 1;
};

void usage() {
  std::fputs(
      "usage: train_data (--json FILE | --chatml FILE) --out DIR [options]\n"
      "  --json FILE         dialogue JSON or JSON lines\n"
      "  --chatml FILE       ChatML documents. A blank line separates them.\n"
      "  --out DIR           directory for codec.bin and model.bin\n"
      "  --preset NAME       tiny, small, or base (default tiny)\n"
      "  --batch N           windows per step (default 4)\n"
      "  --codec-steps N     codec updates (default 200)\n"
      "  --steps N           generator updates (default 200)\n"
      "  --accum N           windows per update (default 1)\n"
      "  --warmup N          linear warmup steps (default 0)\n"
      "  --log-every N       print every Nth step (default 10)\n"
      "  --ckpt-every N      save every Nth step (default 100)\n"
      "  --lr FLOAT          peak learning rate (default 3e-4)\n"
      "  --min-lr FLOAT      cosine floor (default one tenth of --lr)\n"
      "  --wd FLOAT          AdamW decay (default 0.1)\n"
      "  --clip FLOAT        gradient clip, 0 skips it (default 1)\n"
      "  --seed N            window order (default 1)\n",
      stdout);
}

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      usage();
      std::exit(0);
    } else if (arg == "--json") {
      opt.json = ncm_example::need(argc, argv, i, "json");
    } else if (arg == "--chatml") {
      opt.chatml = ncm_example::need(argc, argv, i, "chatml");
    } else if (arg == "--out") {
      opt.out = ncm_example::need(argc, argv, i, "out");
    } else if (arg == "--preset") {
      opt.preset = ncm_example::need(argc, argv, i, "preset");
    } else if (arg == "--batch") {
      opt.batch = ncm_example::parse_int(ncm_example::need(argc, argv, i, "batch"), "batch", 1);
    } else if (arg == "--codec-steps") {
      opt.codec_steps = ncm_example::parse_int(ncm_example::need(argc, argv, i, "codec_steps"), "codec_steps", 1);
    } else if (arg == "--steps") {
      opt.steps = ncm_example::parse_int(ncm_example::need(argc, argv, i, "steps"), "steps", 1);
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
    } else {
      throw std::invalid_argument(ncm_example::flag_name(arg));
    }
  }
  if (!opt.json.empty() && !opt.chatml.empty()) throw std::invalid_argument("chatml");
  if (opt.json.empty() && opt.chatml.empty()) throw std::invalid_argument("json");
  if (opt.out.empty()) throw std::invalid_argument("out");
  if (!opt.min_lr_set) opt.min_lr = opt.lr / 10.f;
  if (opt.warmup > opt.codec_steps || opt.warmup > opt.steps) throw std::invalid_argument("warmup");
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    if (std::filesystem::exists(opt.out) && !std::filesystem::is_directory(opt.out)) {
      throw std::invalid_argument("out");
    }
    std::string text;
    std::size_t turns = 0;
    if (!opt.chatml.empty()) {
      if (!std::filesystem::is_regular_file(opt.chatml)) throw std::invalid_argument("chatml");
      const ncm::ChatMLCorpus corpus = ncm::load_chatml(opt.chatml);
      text = corpus.text;
      turns = corpus.turns;
    } else {
      if (!std::filesystem::is_regular_file(opt.json)) throw std::invalid_argument("json");
      const ncm::Dialogue dialogue = ncm::load_dialogue(opt.json);
      text = ncm::dialogue_text(dialogue);
      turns = dialogue.turns.size();
    }
    const ncm::Spec spec = ncm::presets::named(opt.preset);
    std::filesystem::create_directories(opt.out);

    std::printf("turns %zu\n", turns);
    std::printf("bytes %zu\n", text.size());
    std::printf("preset %s\n", opt.preset.c_str());
    std::printf("seq_len %d\n", spec.codec.seq_len);
    std::fflush(stdout);

    nn::Context ctx;
    ncm::Codec codec(ctx, spec.codec, opt.seed);
    ncm::ConceptModel model(ctx, spec.model, opt.seed);
    ncm::Corpus corpus(text);
    std::mt19937 rng(opt.seed);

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
    ncm::validate(ncm_example::make_config(fit, fit.codec_steps, fit.codec_path));
    ncm::validate(ncm_example::make_config(fit, fit.model_steps, fit.model_path));

    ncm_example::fit_codec(ctx, codec, corpus, fit, rng);
    ncm_example::fit_model(ctx, model, codec, corpus, fit, rng);
    codec.save(fit.codec_path);
    model.save(fit.model_path);
    std::printf("wrote %s\n", fit.codec_path.string().c_str());
    std::printf("wrote %s\n", fit.model_path.string().c_str());
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "train_data: %s\n", error.what());
    return 1;
  }
}
