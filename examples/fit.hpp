#pragma once

#include "ncm/presets.hpp"
#include "ncm/train.hpp"

#include <csignal>
#include <cstdio>
#include <filesystem>
#include <random>

namespace ncm_example {

struct FitRequest {
  float lr = 3e-4f;
  float min_lr = 3e-5f;
  ncm::LrSchedule lr_schedule = ncm::LrSchedule::Cosine;
  int steps_per_epoch = 0;
  float weight_decay = 0.1f;
  int batch_size = 4;
  int codec_steps = 0;
  int model_steps = 0;
  int grad_accum_steps = 1;
  int warmup_steps = 0;
  int log_every = 10;
  int ckpt_every = 100;
  float grad_clip_norm = 1.f;
  std::filesystem::path codec_path;
  std::filesystem::path model_path;
  volatile std::sig_atomic_t* stop_flag = nullptr;
};

inline ncm::TrainConfig make_config(const FitRequest& request, int steps, const std::filesystem::path& path) {
  ncm::TrainConfig config;
  config.learning_rate = request.lr;
  config.min_lr = request.min_lr;
  config.lr_schedule = request.lr_schedule;
  config.steps_per_epoch = request.steps_per_epoch;
  config.batch_size = request.batch_size;
  config.max_steps = steps;
  config.grad_accum_steps = request.grad_accum_steps;
  config.warmup_steps = request.warmup_steps;
  config.log_every = request.log_every;
  config.ckpt_every = request.ckpt_every;
  config.grad_clip_norm = request.grad_clip_norm;
  config.checkpoint_path = path;
  config.stop_flag = request.stop_flag;
  return config;
}

inline bool fit_codec(nn::Context& ctx, ncm::Codec& codec, const ncm::Corpus& corpus, const FitRequest& request,
                      std::mt19937& rng) {
  if (request.codec_steps < 1) return false;
  std::printf("codec\n");
  std::fflush(stdout);
  nn::AdamW opt(ncm::adamw_groups(codec.parameters(), request.weight_decay), request.lr, 0.9f, 0.95f, 1e-8f);
  ncm::CodecTrainer trainer(ctx, codec, opt, corpus, make_config(request, request.codec_steps, request.codec_path));
  trainer.fit(rng);
  return request.stop_flag != nullptr && *request.stop_flag != 0;
}

inline bool fit_model(nn::Context& ctx, ncm::ConceptModel& model, ncm::Codec& codec, const ncm::Corpus& corpus,
                      const FitRequest& request, std::mt19937& rng) {
  if (request.model_steps < 1) return false;
  std::printf("model\n");
  std::fflush(stdout);
  codec.eval();
  nn::AdamW opt(ncm::adamw_groups(model.parameters(), request.weight_decay), request.lr, 0.9f, 0.95f, 1e-8f);
  ncm::ConceptTrainer trainer(ctx, model, codec, opt, corpus,
                              make_config(request, request.model_steps, request.model_path));
  trainer.fit(rng);
  return request.stop_flag != nullptr && *request.stop_flag != 0;
}

}  // namespace ncm_example
