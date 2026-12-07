#include "cli.hpp"
#include "fit.hpp"

#include "ncm/dialogue.hpp"

#include "nn/context.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

volatile std::sig_atomic_t g_stop = 0;

void handle_signal(int) { g_stop = 1; }

struct Options {
  std::filesystem::path json;
  std::filesystem::path chatml_file;
  std::filesystem::path files;
  std::filesystem::path dir;
  bool chatml = false;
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
  bool codec_steps_set = false;
  std::optional<int> codec_epochs;
  int steps = 200;
  bool steps_set = false;
  std::optional<int> epochs;
  int accum = 1;
  int warmup = 0;
  int log_every = 10;
  int ckpt_every = 100;
  float lr = 3e-4f;
  float min_lr = 3e-5f;
  bool min_lr_set = false;
  bool lr_anneal = false;
  float wd = 0.1f;
  float clip = 1.f;
  uint32_t seed = 1;
};

// A frozen codec still has to be the checkpoint the model was trained with.
bool codec_from_checkpoint(const Options& opt) {
  return opt.resume_codec || (opt.resume_model && !opt.codec_epochs.has_value() && opt.codec_steps == 0);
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
      "usage: train_data (--json FILE | --chatml FILE | --files LIST | --dir DIR) --out DIR [options]\n"
      "  --json FILE         dialogue JSON or JSON lines\n"
      "  --chatml [FILE]     ChatML file, or with --files/--dir parse each file as ChatML\n"
      "  --files LIST        one path per line (# comments and blank lines ignored)\n"
      "  --dir DIR           recurse DIR and read every regular file in sorted order\n"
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
      "  --codec-epochs N    train codec for N epochs instead of --codec-steps\n"
      "  --steps N           generator updates (default 200, 0 keeps a resumed model)\n"
      "  --epochs N          train generator for N epochs instead of --steps\n"
      "  --accum N           windows per update (default 1)\n"
      "  --warmup N          linear warmup steps (default 0)\n"
      "  --log-every N       print every Nth step (default 10)\n"
      "  --ckpt-every N      save every Nth step (default 100)\n"
      "  --lr FLOAT          peak learning rate (default 3e-4)\n"
      "  --min-lr FLOAT      learning-rate floor (default one tenth of --lr)\n"
      "  --lr-anneal         hold --lr constant after warmup until the last epoch,\n"
      "                      then linearly anneal to --min-lr\n"
      "  --wd FLOAT          AdamW decay (default 0.1)\n"
      "  --clip FLOAT        gradient clip, 0 skips it (default 1)\n"
      "  --seed N            window order and new weights (default 1)\n",
      stdout);
}

std::string trim(std::string line) {
  while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
  std::size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
  return line.substr(i);
}

std::vector<std::filesystem::path> read_list(const std::filesystem::path& list_path) {
  std::ifstream in(list_path);
  if (!in) throw std::invalid_argument("files");
  const std::filesystem::path base = list_path.parent_path();
  std::vector<std::filesystem::path> paths;
  std::string line;
  while (std::getline(in, line)) {
    line = trim(std::move(line));
    if (line.empty() || line[0] == '#') continue;
    std::filesystem::path path(line);
    if (path.is_relative()) path = base / path;
    if (!std::filesystem::is_regular_file(path)) throw std::invalid_argument(path.string());
    paths.push_back(std::move(path));
  }
  if (paths.empty()) throw std::invalid_argument("files");
  return paths;
}

// Every regular file under root, in lexicographic path order. A symlink is
// skipped, and a directory symlink is not followed.
std::vector<std::filesystem::path> read_dir(const std::filesystem::path& root) {
  if (!std::filesystem::is_directory(root)) throw std::invalid_argument("dir");
  std::vector<std::filesystem::path> paths;
  const std::filesystem::recursive_directory_iterator end;
  for (std::filesystem::recursive_directory_iterator it(root); it != end; ++it) {
    if (it->is_symlink()) {
      it.disable_recursion_pending();
      continue;
    }
    if (!it->is_regular_file()) continue;
    paths.push_back(it->path());
  }
  if (paths.empty()) throw std::invalid_argument("dir");
  std::sort(paths.begin(), paths.end());
  return paths;
}

bool is_json_path(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".json" || ext == ".jsonl";
}

std::string read_raw_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::invalid_argument(path.string());
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  if (n <= 0) throw std::invalid_argument(path.string());
  in.seekg(0);
  std::string text(static_cast<std::size_t>(n), '\0');
  in.read(text.data(), n);
  if (!in) throw std::invalid_argument(path.string());
  return text;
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
      opt.chatml = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        opt.chatml_file = argv[++i];
      }
    } else if (arg == "--files") {
      opt.files = ncm_example::need(argc, argv, i, "files");
    } else if (arg == "--dir") {
      opt.dir = ncm_example::need(argc, argv, i, "dir");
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
      opt.codec_steps_set = true;
    } else if (arg == "--codec-epochs") {
      opt.codec_epochs = ncm_example::parse_int(ncm_example::need(argc, argv, i, "codec_epochs"), "codec_epochs", 1);
    } else if (arg == "--steps") {
      opt.steps = ncm_example::parse_int(ncm_example::need(argc, argv, i, "steps"), "steps", 0);
      opt.steps_set = true;
    } else if (arg == "--epochs") {
      opt.epochs = ncm_example::parse_int(ncm_example::need(argc, argv, i, "epochs"), "epochs", 1);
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
    } else if (arg == "--lr-anneal") {
      opt.lr_anneal = true;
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
  if (!opt.json.empty() && opt.chatml) throw std::invalid_argument("chatml");
  if (!opt.json.empty() && !opt.files.empty()) throw std::invalid_argument("files");
  if (!opt.json.empty() && !opt.dir.empty()) throw std::invalid_argument("dir");
  if (!opt.files.empty() && !opt.dir.empty()) throw std::invalid_argument("dir");
  if (!opt.chatml_file.empty() && (!opt.files.empty() || !opt.dir.empty())) throw std::invalid_argument("chatml");
  if (opt.chatml && opt.chatml_file.empty() && opt.files.empty() && opt.dir.empty()) {
    throw std::invalid_argument("chatml");
  }
  if (opt.json.empty() && !opt.chatml && opt.files.empty() && opt.dir.empty()) throw std::invalid_argument("json");
  if (opt.out.empty()) throw std::invalid_argument("out");
  if (opt.codec_epochs && opt.codec_steps_set) throw std::invalid_argument("codec_epochs");
  if (opt.epochs && opt.steps_set) throw std::invalid_argument("epochs");
  if (!opt.min_lr_set) opt.min_lr = opt.lr / 10.f;
  const bool codec_runs = opt.codec_epochs.has_value() || opt.codec_steps > 0;
  const bool model_runs = opt.epochs.has_value() || opt.steps > 0;
  // A new codec would not match a model loaded from the last checkpoint.
  if (opt.resume_model && !opt.resume_codec && codec_runs) throw std::invalid_argument("resume-codec");
  if (!codec_runs && !model_runs) throw std::invalid_argument("steps");
  if (!codec_runs && !codec_from_checkpoint(opt)) throw std::invalid_argument("codec-steps");
  if (!model_runs && !opt.resume_model) throw std::invalid_argument("steps");
  if (!opt.codec_epochs && opt.codec_steps > 0 && opt.warmup > opt.codec_steps) throw std::invalid_argument("warmup");
  if (!opt.epochs && opt.steps > 0 && opt.warmup > opt.steps) throw std::invalid_argument("warmup");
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
    std::vector<std::filesystem::path> paths;
    if (!opt.files.empty() || !opt.dir.empty()) {
      paths = !opt.dir.empty() ? read_dir(opt.dir) : read_list(opt.files);
      for (const std::filesystem::path& path : paths) {
        if (opt.chatml) {
          const ncm::ChatMLCorpus part = ncm::load_chatml(path);
          if (!text.empty()) text.push_back('\n');
          text += part.text;
          turns += part.turns;
        } else if (is_json_path(path)) {
          const ncm::Dialogue dialogue = ncm::load_dialogue(path);
          const std::string part = ncm::dialogue_text(dialogue);
          if (!text.empty() && text.back() != '\n') text.push_back('\n');
          text += part;
          turns += dialogue.turns.size();
        } else {
          const std::string part = read_raw_file(path);
          if (!text.empty() && text.back() != '\n') text.push_back('\n');
          text += part;
        }
      }
    } else if (!opt.chatml_file.empty()) {
      if (!std::filesystem::is_regular_file(opt.chatml_file)) throw std::invalid_argument("chatml");
      const ncm::ChatMLCorpus corpus = ncm::load_chatml(opt.chatml_file);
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
    ncm::Corpus corpus(text);

    const int spe = ncm::steps_per_epoch(static_cast<int64_t>(corpus.text().size()), opt.batch, opt.accum,
                                         spec.codec.seq_len);
    int codec_steps = opt.codec_steps;
    if (opt.codec_epochs) {
      const int64_t want = static_cast<int64_t>(*opt.codec_epochs) * static_cast<int64_t>(spe);
      if (want > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("codec_epochs");
      }
      codec_steps = static_cast<int>(want);
    }
    int model_steps = opt.steps;
    if (opt.epochs) {
      const int64_t want = static_cast<int64_t>(*opt.epochs) * static_cast<int64_t>(spe);
      if (want > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("epochs");
      }
      model_steps = static_cast<int>(want);
    }
    if (codec_steps > 0 && opt.warmup > codec_steps) throw std::invalid_argument("warmup");
    if (model_steps > 0 && opt.warmup > model_steps) throw std::invalid_argument("warmup");

    ncm_example::FitRequest fit;
    fit.lr = opt.lr;
    fit.min_lr = opt.min_lr;
    fit.lr_schedule = opt.lr_anneal ? ncm::LrSchedule::ConstantAnneal : ncm::LrSchedule::Cosine;
    fit.steps_per_epoch = spe;
    fit.weight_decay = opt.wd;
    fit.batch_size = opt.batch;
    fit.codec_steps = codec_steps;
    fit.model_steps = model_steps;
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

    if (!paths.empty()) std::printf("files %zu\n", paths.size());
    std::printf("turns %zu\n", turns);
    std::printf("bytes %zu\n", text.size());
    std::printf("preset %s\n", opt.preset.c_str());
    std::printf("seq_len %d\n", codec->config().seq_len);
    std::printf("steps_per_epoch %d\n", spe);
    if (opt.codec_epochs) std::printf("codec_epochs %d (%d steps)\n", *opt.codec_epochs, codec_steps);
    if (opt.epochs) std::printf("epochs %d (%d steps)\n", *opt.epochs, model_steps);
    if (size_set(opt)) {
      std::printf("spec layers=%d d_model=%d heads=%d d_ff=%d\n", spec.model.num_layers, spec.model.d_model,
                  spec.model.num_heads, spec.model.d_ff);
    }
    if (load_codec) std::printf("codec resumed\n");
    if (opt.resume_model) std::printf("model resumed\n");
    if (codec_steps < 1) std::printf("codec frozen\n");
    if (model_steps < 1) std::printf("model frozen\n");
    std::fflush(stdout);
    std::mt19937 rng(opt.seed);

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
