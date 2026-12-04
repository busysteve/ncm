#include "ncm/train.hpp"

#include <cstdarg>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#include <stdexcept>

namespace ncm {
namespace {

constexpr float kPi = 3.14159265358979323846f;

// Local time, then the training line. Format: YYYY-MM-DD hh:mm:ss.sss
void log_line(const char* fmt, ...) {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(now);
  const std::time_t seconds = static_cast<std::time_t>(millis.count() / 1000);
  int ms = static_cast<int>(millis.count() % 1000);
  if (ms < 0) ms += 1000;
  std::tm local{};
  if (localtime_r(&seconds, &local) == nullptr) {
    std::fprintf(stdout, "0000-00-00 00:00:00.000 ");
  } else {
    std::fprintf(stdout, "%04d-%02d-%02d %02d:%02d:%02d.%03d ", local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
                 local.tm_hour, local.tm_min, local.tm_sec, ms);
  }
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stdout, fmt, args);
  va_end(args);
  std::fflush(stdout);
}

float clip_or_norm(const std::vector<nn::NamedParam>& params, const TrainConfig& config) {
  if (config.grad_clip_norm > 0.f) return nn::clip_grad_norm(params, config.grad_clip_norm);
  if (!config.abort_on_non_finite) return 0.f;
  return nn::clip_grad_norm(params, std::numeric_limits<float>::max());
}

}  // namespace

void validate(const TrainConfig& config) {
  if (!std::isfinite(config.learning_rate) || config.learning_rate < 0.f) throw std::invalid_argument("learning_rate");
  if (!std::isfinite(config.min_lr) || config.min_lr < 0.f || config.min_lr > config.learning_rate) {
    throw std::invalid_argument("min_lr");
  }
  if (config.batch_size < 1) throw std::invalid_argument("batch_size");
  if (config.max_steps < 1) throw std::invalid_argument("max_steps");
  if (config.start_step < 1 || config.start_step > config.max_steps) throw std::invalid_argument("start_step");
  if (config.grad_accum_steps < 1) throw std::invalid_argument("grad_accum_steps");
  if (config.warmup_steps < 0 || config.warmup_steps > config.max_steps) throw std::invalid_argument("warmup_steps");
  if (config.log_every < 0) throw std::invalid_argument("log_every");
  if (config.ckpt_every < 0) throw std::invalid_argument("ckpt_every");
  if (!std::isfinite(config.grad_clip_norm) || config.grad_clip_norm < 0.f) throw std::invalid_argument("grad_clip_norm");
}

float learning_rate_at(const TrainConfig& config, int step) {
  if (step < 1) return config.warmup_steps > 0 ? 0.f : config.learning_rate;
  if (config.warmup_steps > 0 && step <= config.warmup_steps) {
    // Endpoints are exact. lr * n / n and cos(pi) do not round-trip in float.
    if (step == config.warmup_steps) return config.learning_rate;
    return config.learning_rate * static_cast<float>(step) / static_cast<float>(config.warmup_steps);
  }
  if (config.max_steps > config.warmup_steps) {
    if (config.warmup_steps == 0 && config.max_steps == 1) return config.learning_rate;
    if (step >= config.max_steps) return config.min_lr;
    const float progress = static_cast<float>(step - config.warmup_steps) /
                           static_cast<float>(config.max_steps - config.warmup_steps);
    const float cosine = std::cos(kPi * progress);
    return config.min_lr + 0.5f * (config.learning_rate - config.min_lr) * (1.f + cosine);
  }
  return config.learning_rate;
}

CodecTrainer::CodecTrainer(nn::Context& ctx, Codec& codec, nn::AdamW& opt, const Corpus& corpus, TrainConfig config)
    : ctx_(&ctx), codec_(&codec), opt_(&opt), corpus_(&corpus), config_(std::move(config)) {
  validate(config_);
  if (corpus_->text().empty()) throw std::invalid_argument("text");
}

int CodecTrainer::fit(std::mt19937& rng) {
  const float scale = 1.f / static_cast<float>(config_.grad_accum_steps);
  int step = config_.start_step;
  for (; step <= config_.max_steps; ++step) {
    const float lr = learning_rate_at(config_, step);
    opt_->set_learning_rate(lr);
    codec_->train();
    codec_->zero_grad();
    float loss_sum = 0.f;
    float recon_sum = 0.f;
    for (int micro = 0; micro < config_.grad_accum_steps; ++micro) {
      nn::IndexTensor ids = corpus_->batch(*ctx_, config_.batch_size, codec_->config().seq_len, rng);
      const CodecStep result = codec_->step(ids, rng, scale, true);
      if (config_.abort_on_non_finite && !std::isfinite(result.loss)) throw std::runtime_error("non-finite loss");
      loss_sum += result.loss;
      recon_sum += result.recon;
    }
    const float micro = static_cast<float>(config_.grad_accum_steps);
    last_loss_ = loss_sum / micro;
    const float recon = recon_sum / micro;
    const float grad_norm = clip_or_norm(codec_->parameters(), config_);
    if (config_.abort_on_non_finite && !std::isfinite(grad_norm)) throw std::runtime_error("non-finite grad");
    opt_->step();
    if (config_.log_every > 0 && step % config_.log_every == 0) {
      log_line("step %d loss %.6f recon %.6f lr %.8g grad_norm %.6f\n", step, last_loss_, recon, lr, grad_norm);
    }
    const bool periodic = config_.ckpt_every > 0 && step % config_.ckpt_every == 0;
    const bool stopped = config_.stop_flag != nullptr && *config_.stop_flag != 0;
    if ((periodic || stopped || step == config_.max_steps) && !config_.checkpoint_path.empty()) {
      codec_->save(config_.checkpoint_path);
    }
    if (stopped) {
      log_line("stop step %d\n", step);
      return step;
    }
  }
  return config_.max_steps;
}

ConceptTrainer::ConceptTrainer(nn::Context& ctx, ConceptModel& model, Codec& codec, nn::AdamW& opt,
                               const Corpus& corpus, TrainConfig config)
    : ctx_(&ctx), model_(&model), codec_(&codec), opt_(&opt), corpus_(&corpus), config_(std::move(config)) {
  validate(config_);
  require_pair(codec_->config(), model_->config());
}

int ConceptTrainer::fit(std::mt19937& rng) {
  codec_->eval();
  const float scale = 1.f / static_cast<float>(config_.grad_accum_steps);
  for (int step = config_.start_step; step <= config_.max_steps; ++step) {
    const float lr = learning_rate_at(config_, step);
    opt_->set_learning_rate(lr);
    model_->train();
    model_->zero_grad();
    float loss_sum = 0.f;
    for (int micro = 0; micro < config_.grad_accum_steps; ++micro) {
      nn::IndexTensor ids = corpus_->batch(*ctx_, config_.batch_size, model_->config().seq_len, rng);
      const ModelStep result = model_->step(ids, *codec_, rng, scale, true);
      if (config_.abort_on_non_finite && !std::isfinite(result.loss)) throw std::runtime_error("non-finite loss");
      loss_sum += result.loss;
    }
    last_loss_ = loss_sum / static_cast<float>(config_.grad_accum_steps);
    const float grad_norm = clip_or_norm(model_->parameters(), config_);
    if (config_.abort_on_non_finite && !std::isfinite(grad_norm)) throw std::runtime_error("non-finite grad");
    opt_->step();
    if (config_.log_every > 0 && step % config_.log_every == 0) {
      log_line("step %d loss %.6f lr %.8g grad_norm %.6f\n", step, last_loss_, lr, grad_norm);
    }
    const bool periodic = config_.ckpt_every > 0 && step % config_.ckpt_every == 0;
    const bool stopped = config_.stop_flag != nullptr && *config_.stop_flag != 0;
    if ((periodic || stopped || step == config_.max_steps) && !config_.checkpoint_path.empty()) {
      model_->save(config_.checkpoint_path);
    }
    if (stopped) {
      log_line("stop step %d\n", step);
      return step;
    }
  }
  return config_.max_steps;
}

}  // namespace ncm
