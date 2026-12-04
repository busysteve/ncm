#include "cli.hpp"
#include "fit.hpp"

#include "ncm/dialogue.hpp"

#include "nn/context.hpp"

#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

struct Options {
  std::filesystem::path json;
  std::filesystem::path chatml;
  std::filesystem::path out;
  std::string preset = "tiny";
  std::optional<int> layers;
  std::optional<int> d_model;
  std::optional<int> heads;
  std::optional<int> d_ff;
  bool resume_codec = false;
  bool resume_model = false;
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

// A frozen codec still has to be the checkpoint the model was trained with.
bool codec_from_checkpoint(const Options& opt) {
  return opt.resume_codec || (opt.resume_model && opt.codec_steps == 0);
}

bool same_codec(const ncm::CodecConfig& a, const ncm::CodecConfig& b) {
  return a.vocab_size == b.vocab_size && a.seq_len == b.seq_len && a.embed_dim == b.embed_dim &&
         a.codebook_size == b.codebook_size && a.levels == b.levels && a.enc_layers == b.enc_layers &&
         a.dec_layers == b.dec_layers && a.num_heads == b.num_heads && a.d_ff == b.d_ff && a.dropout == b.dropout &&
         a.commitment_cost == b.commitment_cost && a.nested_dropout == b.nested_dropout && a.rope == b.rope &&
         a.rope_theta == b.rope_theta && a.rms_eps == b.rms_eps;
}

bool size_set(const Options& opt) {
  return opt.layers.has_value() || opt.d_model.has_value() || opt.heads.has_value() || opt.d_ff.has_value();
}

void apply_model_size(ncm::Spec& spec, const Options& opt) {
  if (opt.layers) spec.model.num_layers = *opt.layers;
  if (opt.d_model) spec.model.d_model = *opt.d_model;
  if (opt.heads) spec.model.num_heads = *opt.heads;
  if (opt.d_ff) spec.model.d_ff = *opt.d_ff;
  ncm::validate(spec.model);
}

bool same_model(const ncm::ModelConfig& a, const ncm::ModelConfig& b) {
  return a.codebook_size == b.codebook_size && a.seq_len == b.seq_len && a.embed_dim == b.embed_dim &&
         a.levels == b.levels && a.d_model == b.d_model && a.num_layers == b.num_layers && a.num_heads == b.num_heads &&
         a.d_ff == b.d_ff && a.dropout == b.dropout && a.rope_theta == b.rope_theta && a.rms_eps == b.rms_eps &&
         a.corruption == b.corruption && a.alpha == b.alpha;
}

void usage() {
  std::fputs(
      "usage: train_data (--json FILE | --chatml FILE) --out DIR [options]\n"
      "  --json FILE         dialogue JSON or JSON lines\n"
      "  --chatml FILE       ChatML documents. A blank line separates them.\n"
      "  --out DIR           directory for codec.bin and model.bin\n"
      "  --preset NAME       tiny, small, medium, or base (default tiny)\n"
      "  --layers N          generator layers (default: the preset)\n"
      "  --d-model N         generator width (default: the preset)\n"
      "  --heads N           generator heads (default: the preset)\n"
      "  --d-ff N            generator feed-forward width (default: the preset)\n"
      "  --resume-codec      continue codec.bin already in --out\n"
      "  --resume-model      continue model.bin already in --out\n"
      "  --batch N           windows per step (default 4)\n"
      "  --codec-steps N     codec updates (default 200, 0 keeps a resumed codec)\n"
      "  --steps N           generator updates (default 200, 0 keeps a resumed model)\n"
      "  --accum N           windows per update (default 1)\n"
      "  --warmup N          linear warmup steps (default 0)\n"
      "  --log-every N       print every Nth step (default 10)\n"
      "  --ckpt-every N      save every Nth step (default 100)\n"
      "  --lr FLOAT          peak learning rate (default 3e-4)\n"
      "  --min-lr FLOAT      cosine floor (default one tenth of --lr)\n"
      "  --wd FLOAT          AdamW decay (default 0.1)\n"
      "  --clip FLOAT        gradient clip, 0 skips it (default 1)\n"
      "  --seed N            window order and new weights (default 1)\n",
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
    } else if (arg == "--layers") {
      opt.layers = ncm_example::parse_int(ncm_example::need(argc, argv, i, "layers"), "layers", 1);
    } else if (arg == "--d-model") {
      opt.d_model = ncm_example::parse_int(ncm_example::need(argc, argv, i, "d-model"), "d-model", 1);
    } else if (arg == "--heads") {
      opt.heads = ncm_example::parse_int(ncm_example::need(argc, argv, i, "heads"), "heads", 1);
    } else if (arg == "--d-ff") {
      opt.d_ff = ncm_example::parse_int(ncm_example::need(argc, argv, i, "d-ff"), "d-ff", 1);
    } else if (arg == "--resume-codec") {
      opt.resume_codec = true;
    } else if (arg == "--resume-model") {
      opt.resume_model = true;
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
    } else {
      throw std::invalid_argument(ncm_example::flag_name(arg));
    }
  }
  if (!opt.json.empty() && !opt.chatml.empty()) throw std::invalid_argument("chatml");
  if (opt.json.empty() && opt.chatml.empty()) throw std::invalid_argument("json");
  if (opt.out.empty()) throw std::invalid_argument("out");
  if (!opt.min_lr_set) opt.min_lr = opt.lr / 10.f;
  // A new codec would not match a model loaded from the last checkpoint.
  if (opt.resume_model && !opt.resume_codec && opt.codec_steps > 0) throw std::invalid_argument("resume-codec");
  if (opt.codec_steps < 1 && opt.steps < 1) throw std::invalid_argument("steps");
  if (opt.codec_steps < 1 && !codec_from_checkpoint(opt)) throw std::invalid_argument("codec-steps");
  if (opt.steps < 1 && !opt.resume_model) throw std::invalid_argument("steps");
  if (opt.codec_steps > 0 && opt.warmup > opt.codec_steps) throw std::invalid_argument("warmup");
  if (opt.steps > 0 && opt.warmup > opt.steps) throw std::invalid_argument("warmup");
  return opt;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    if (std::filesystem::exists(opt.out) && !std::filesystem::is_directory(opt.out)) {
      throw std::invalid_argument("out");
    }
    const std::filesystem::path codec_file = opt.out / "codec.bin";
    const std::filesystem::path model_file = opt.out / "model.bin";
    const bool load_codec = codec_from_checkpoint(opt);
    if (load_codec && !std::filesystem::is_regular_file(codec_file)) throw std::invalid_argument("resume-codec");
    if (opt.resume_model && !std::filesystem::is_regular_file(model_file)) throw std::invalid_argument("resume-model");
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
    ncm::Spec spec = ncm::presets::named(opt.preset);
    apply_model_size(spec, opt);
    std::filesystem::create_directories(opt.out);

    nn::Context ctx;
    std::optional<ncm::Codec> codec;
    if (load_codec) {
      codec.emplace(ncm::Codec::load(ctx, codec_file));
      if (!same_codec(codec->config(), spec.codec)) throw std::invalid_argument("preset");
    } else {
      codec.emplace(ctx, spec.codec, opt.seed);
    }
    std::optional<ncm::ConceptModel> model;
    if (opt.resume_model) {
      model.emplace(ncm::ConceptModel::load(ctx, model_file));
      if (!same_model(model->config(), spec.model)) throw std::invalid_argument("preset");
    } else {
      model.emplace(ctx, spec.model, opt.seed);
    }
    ncm::Corpus corpus(text);

    std::printf("turns %zu\n", turns);
    std::printf("bytes %zu\n", text.size());
    std::printf("preset %s\n", opt.preset.c_str());
    std::printf("seq_len %d\n", codec->config().seq_len);
    if (size_set(opt)) {
      std::printf("spec layers=%d d_model=%d heads=%d d_ff=%d\n", spec.model.num_layers, spec.model.d_model,
                  spec.model.num_heads, spec.model.d_ff);
    }
    if (load_codec) std::printf("codec resumed\n");
    if (opt.resume_model) std::printf("model resumed\n");
    if (opt.codec_steps < 1) std::printf("codec frozen\n");
    if (opt.steps < 1) std::printf("model frozen\n");
    std::fflush(stdout);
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
    fit.codec_path = codec_file;
    fit.model_path = model_file;
    fit.stop_flag = &g_stop;
    if (!std::isfinite(opt.wd) || opt.wd < 0.f) throw std::invalid_argument("weight_decay");
    if (fit.codec_steps > 0) ncm::validate(ncm_example::make_config(fit, fit.codec_steps, fit.codec_path));
    if (fit.model_steps > 0) ncm::validate(ncm_example::make_config(fit, fit.model_steps, fit.model_path));

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    const bool codec_stopped = ncm_example::fit_codec(ctx, *codec, corpus, fit, rng);
    if (!codec_stopped) {
      ncm_example::fit_model(ctx, *model, *codec, corpus, fit, rng);
    }
    if (fit.codec_steps > 0 || !std::filesystem::is_regular_file(fit.codec_path)) {
      std::printf("wrote %s\n", fit.codec_path.string().c_str());
    }
    if (!codec_stopped && (fit.model_steps > 0 || !std::filesystem::is_regular_file(fit.model_path))) {
      std::printf("wrote %s\n", fit.model_path.string().c_str());
    }
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "train_data: %s\n", error.what());
    return 1;
  }
}
