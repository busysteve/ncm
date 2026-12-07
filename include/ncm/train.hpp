#pragma once

#include "ncm/codec.hpp"
#include "ncm/data.hpp"
#include "ncm/model.hpp"
#include "nn/optim.hpp"

#include <csignal>
#include <cstdint>
#include <filesystem>

namespace ncm {

enum class LrSchedule {
  Cosine,
  ConstantAnneal,
};

struct TrainConfig {
  float learning_rate = 3e-4f;
  float min_lr = 3e-5f;
  LrSchedule lr_schedule = LrSchedule::Cosine;
  // Steps in one pass over the corpus. 0 computes it from the corpus passed to
  // CodecTrainer or ConceptTrainer. Positive values are used for epoch display
  // and ConstantAnneal's final-epoch decay window.
  int steps_per_epoch = 0;
  int batch_size = 4;
  int max_steps = 100;
  // First step fit runs. 1-based, and at most max_steps.
  int start_step = 1;
  int grad_accum_steps = 1;
  int warmup_steps = 10;
  int log_every = 10;
  // 0 saves only at the end, and only when checkpoint_path is set.
  int ckpt_every = 0;
  float grad_clip_norm = 1.f;
  bool abort_on_non_finite = true;
  std::filesystem::path checkpoint_path;
  volatile std::sig_atomic_t* stop_flag = nullptr;
};

void validate(const TrainConfig& config);

// Steps in one pass over corpus_bytes at the given batch shape.
int steps_per_epoch(int64_t corpus_bytes, int batch_size, int grad_accum_steps, int seq_len);

// 1-based epoch for a 1-based step.
int epoch_at(int step, int steps_per_epoch);

// step is 1-based. This is the schedule fit uses.
float learning_rate_at(const TrainConfig& config, int step);

class CodecTrainer {
 public:
  CodecTrainer(nn::Context& ctx, Codec& codec, nn::AdamW& opt, const Corpus& corpus, TrainConfig config);
  int fit(std::mt19937& rng);
  float last_loss() const { return last_loss_; }

 private:
  nn::Context* ctx_ = nullptr;
  Codec* codec_ = nullptr;
  nn::AdamW* opt_ = nullptr;
  const Corpus* corpus_ = nullptr;
  TrainConfig config_;
  float last_loss_ = 0.f;
};

class ConceptTrainer {
 public:
  // fit calls codec.eval and does not step the codec.
  ConceptTrainer(nn::Context& ctx, ConceptModel& model, Codec& codec, nn::AdamW& opt, const Corpus& corpus,
                 TrainConfig config);
  int fit(std::mt19937& rng);
  float last_loss() const { return last_loss_; }

 private:
  nn::Context* ctx_ = nullptr;
  ConceptModel* model_ = nullptr;
  Codec* codec_ = nullptr;
  nn::AdamW* opt_ = nullptr;
  const Corpus* corpus_ = nullptr;
  TrainConfig config_;
  float last_loss_ = 0.f;
};

}  // namespace ncm
