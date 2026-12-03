#include "ncm/generate.hpp"
#include "ncm/presets.hpp"
#include "ncm/train.hpp"

#include "nn/context.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSteps = 8;
constexpr float kLearningRate = 3e-3f;
constexpr float kWeightDecay = 0.1f;
constexpr char kText[] =
    "A next concept model reads bytes, then predicts codes from coarse to fine. "
    "The same bytes come back, so the next code is a little easier. ";

void print_counts(const char* name, const ncm::Spec& spec) {
  nn::Context ctx;
  ncm::Codec codec(ctx, spec.codec, 1);
  ncm::ConceptModel model(ctx, spec.model, 1);
  std::printf("%s codec_parameters %lld\n", name,
              static_cast<long long>(ncm::parameter_count(codec.parameters())));
  std::printf("%s model_parameters %lld\n", name,
              static_cast<long long>(ncm::parameter_count(model.parameters())));
  std::fflush(stdout);
}

ncm::TrainConfig train_config(const std::filesystem::path& checkpoint) {
  ncm::TrainConfig config;
  config.learning_rate = kLearningRate;
  config.min_lr = kLearningRate;
  config.batch_size = 4;
  config.max_steps = kSteps;
  config.grad_accum_steps = 1;
  config.warmup_steps = 0;
  config.log_every = 1;
  config.ckpt_every = 0;
  config.grad_clip_norm = 1.f;
  config.abort_on_non_finite = true;
  config.checkpoint_path = checkpoint;
  return config;
}

}  // namespace

int main() {
  try {
    print_counts("tiny", ncm::presets::tiny());
    print_counts("small", ncm::presets::small());
    print_counts("medium", ncm::presets::medium());
    print_counts("base", ncm::presets::base());

    const std::filesystem::path dir = "ncm-tiny";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::filesystem::path codec_path = dir / "codec.bin";
    const std::filesystem::path model_path = dir / "model.bin";

    nn::Context ctx;
    const ncm::Spec spec = ncm::presets::tiny();
    ncm::Codec codec(ctx, spec.codec, 1);
    ncm::ConceptModel model(ctx, spec.model, 1);
    ncm::Corpus corpus(kText);
    std::mt19937 rng(1);

    nn::AdamW codec_opt(ncm::adamw_groups(codec.parameters(), kWeightDecay), kLearningRate, 0.9f, 0.95f, 1e-8f);
    ncm::CodecTrainer codec_trainer(ctx, codec, codec_opt, corpus, train_config(codec_path));
    const int codec_done = codec_trainer.fit(rng);
    if (codec_done != kSteps || !std::isfinite(codec_trainer.last_loss())) {
      std::fprintf(stderr, "codec loss was not finite\n");
      return 1;
    }

    codec.eval();
    nn::AdamW model_opt(ncm::adamw_groups(model.parameters(), kWeightDecay), kLearningRate, 0.9f, 0.95f, 1e-8f);
    ncm::ConceptTrainer concept_trainer(ctx, model, codec, model_opt, corpus, train_config(model_path));
    const int model_done = concept_trainer.fit(rng);
    if (model_done != kSteps || !std::isfinite(concept_trainer.last_loss())) {
      std::fprintf(stderr, "model loss was not finite\n");
      return 1;
    }
    if (!std::filesystem::is_regular_file(codec_path) || !std::filesystem::is_regular_file(model_path)) {
      std::fprintf(stderr, "checkpoint missing\n");
      return 1;
    }

    ncm::SampleConfig sample;
    sample.batch_size = 1;
    sample.temperature = 0.8f;
    sample.top_k = 16;
    const std::vector<int64_t> ids = model.sample(codec, sample, rng);
    if (static_cast<int>(ids.size()) != spec.model.seq_len) {
      std::fprintf(stderr, "generated length %zu\n", ids.size());
      return 1;
    }
    const std::string text = ncm::bytes_from_ids(ids);
    std::printf("generated_bytes %zu\n", text.size());
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "train_tiny: %s\n", error.what());
    return 1;
  }
}
