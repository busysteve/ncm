#include "ncm/model.hpp"

#include "checkpoint.hpp"
#include "device.hpp"
#include "ncm/codec.hpp"
#include "ncm/hierarchy.hpp"
#include "parallel.hpp"
#include "trunk.hpp"

#include "nn/error.hpp"
#include "nn/init.hpp"
#include "nn/layers/linear.hpp"
#include "nn/loss.hpp"

#include <algorithm>
#include <functional>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ncm {
namespace {

int draw_code(const float* line, int vocab, const SampleConfig& cfg, std::mt19937& rng) {
  int argmax = 0;
  float best = line[0];
  for (int id = 1; id < vocab; ++id) {
    if (line[id] > best) {
      best = line[id];
      argmax = id;
    }
  }
  if (!(cfg.temperature > 0.f)) return argmax;

  std::vector<float> score(static_cast<size_t>(vocab));
  float max_score = -std::numeric_limits<float>::infinity();
  for (int id = 0; id < vocab; ++id) {
    score[static_cast<size_t>(id)] = line[id] / cfg.temperature;
    max_score = std::max(max_score, score[static_cast<size_t>(id)]);
  }
  if (cfg.top_k > 0 && cfg.top_k < vocab) {
    std::vector<float> order = score;
    std::nth_element(order.begin(), order.begin() + (cfg.top_k - 1), order.end(), std::greater<float>());
    const float cutoff = order[static_cast<size_t>(cfg.top_k - 1)];
    for (float& value : score) {
      if (value < cutoff) value = -std::numeric_limits<float>::infinity();
    }
  }

  std::vector<double> prob(static_cast<size_t>(vocab));
  double sum = 0.0;
  for (int id = 0; id < vocab; ++id) {
    if (!std::isfinite(score[static_cast<size_t>(id)])) {
      prob[static_cast<size_t>(id)] = 0.0;
      continue;
    }
    const double value = std::exp(static_cast<double>(score[static_cast<size_t>(id)] - max_score));
    prob[static_cast<size_t>(id)] = value;
    sum += value;
  }
  if (!(sum > 0.0)) return argmax;
  std::uniform_real_distribution<double> pick(0.0, sum);
  double cursor = pick(rng);
  for (int id = 0; id < vocab; ++id) {
    cursor -= prob[static_cast<size_t>(id)];
    if (cursor <= 0.0) return id;
  }
  return vocab - 1;
}

void corrupt_codes(std::vector<std::vector<int64_t>>& codes, int vocab, float rate, std::mt19937& rng) {
  if (!(rate > 0.f) || vocab < 2) return;
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::uniform_int_distribution<int> other(0, vocab - 2);
  for (std::vector<int64_t>& level : codes) {
    for (int64_t& id : level) {
      if (unit(rng) >= rate) continue;
      int64_t replacement = other(rng);
      if (replacement >= id) ++replacement;
      id = replacement;
    }
  }
}

void check_sample(const SampleConfig& cfg, int codebook_size) {
  if (cfg.batch_size < 1) throw std::invalid_argument("batch");
  if (!(cfg.temperature >= 0.f) || !std::isfinite(cfg.temperature)) throw std::invalid_argument("temperature");
  if (cfg.top_k < 0 || cfg.top_k > codebook_size) throw std::invalid_argument("top_k");
}

}  // namespace

struct ConceptModel::Impl {
  explicit Impl(nn::Context& context, ModelConfig cfg, uint32_t seed)
      : ctx(&context), config(std::move(cfg)), query(*ctx, {static_cast<int>(config.levels.size()), config.d_model}),
        query_grad(*ctx, query.shape()) {
    validate(config);
    std::mt19937 rng(seed);
    nn::normal_(query, 0.f, 0.02f, rng);
    query_grad.zero();
    query_host.assign(static_cast<size_t>(query.numel()), 0.f);
    weights = level_weights(config.levels, config.alpha);
    if (config.embed_dim != config.d_model) {
      project = std::make_unique<nn::Linear>(*ctx, config.embed_dim, config.d_model, false, rng);
    }
    const nn::TransformerBlockSpec spec = block_spec(config.d_model, config.num_heads, config.d_ff, config.dropout,
                                                     true, config.rope_theta, config.rms_eps);
    trunk = std::make_unique<Trunk>(*ctx, config.num_layers, spec, config.codebook_size, rng);
  }

  std::vector<nn::NamedParam> parameters() const {
    std::vector<nn::NamedParam> out;
    out.push_back(nn::NamedParam{"query.weight", const_cast<nn::Tensor*>(&query), const_cast<nn::Tensor*>(&query_grad)});
    if (project) {
      for (nn::NamedParam param : project->parameters()) {
        param.name = "project." + param.name;
        out.push_back(std::move(param));
      }
    }
    const std::vector<nn::NamedParam> blocks = trunk->parameters("block.");
    out.insert(out.end(), blocks.begin(), blocks.end());
    return out;
  }

  void zero_grad() {
    query_grad.zero();
    std::fill(query_host.begin(), query_host.end(), 0.f);
    if (project) project->zero_grad();
    trunk->zero_grad();
  }

  void train(bool on) { trunk->train(on); }

  const nn::Tensor& forward_level(const std::vector<float>& z_hat, int batch, int level,
                                  const std::vector<float>& query_rows) {
    const int ell = config.levels[static_cast<size_t>(level)];
    const int embed = config.embed_dim;
    const int width = config.d_model;
    std::vector<float> down(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(embed));
    downsample(z_hat.data(), batch, config.seq_len, embed, ell, down.data());
    std::vector<float> hidden;
    if (project) {
      nn::Tensor& input = hold(project_in, *ctx, {batch, ell, embed});
      upload(input, down);
      hidden = project->forward(input).to_host();
    } else {
      hidden = std::move(down);
    }
    if (static_cast<int64_t>(hidden.size()) != static_cast<int64_t>(batch) * ell * width) throw nn::Error("project");
    const float* query_row = query_rows.data() + static_cast<int64_t>(level) * width;
    const int rows = batch * ell;
    parallel_for(rows, width, [&](int row) {
      float* dest = hidden.data() + static_cast<int64_t>(row) * width;
      for (int d = 0; d < width; ++d) dest[d] += query_row[d];
    });
    nn::Tensor& input = hold(trunk_in, *ctx, {batch, ell, width});
    upload(input, hidden);
    return trunk->forward(input);
  }

  void backward_level(const nn::Tensor& grad_logits, int level, int batch) {
    const int ell = config.levels[static_cast<size_t>(level)];
    const int width = config.d_model;
    const std::vector<float> grad_x = trunk->backward(grad_logits).to_host();
    if (static_cast<int64_t>(grad_x.size()) != static_cast<int64_t>(batch) * ell * width) throw nn::Error("project");
    const int positions = batch * ell;
    // Each feature sums positions from low to high. Features write distinct slots.
    parallel_for(width, positions, [&](int d) {
      float sum = 0.f;
      for (int row = 0; row < positions; ++row) sum += grad_x[static_cast<int64_t>(row) * width + d];
      query_host[static_cast<size_t>(level) * static_cast<size_t>(width) + static_cast<size_t>(d)] += sum;
    });
    if (project) {
      nn::Tensor grad(*ctx, {batch, ell, width});
      upload(grad, grad_x);
      project->backward(grad);
    }
  }

  ModelStep step(const nn::IndexTensor& tokens, Codec& codec, std::mt19937& rng, float grad_scale, bool backward) {
    require_pair(codec.config(), config);
    if (&tokens.context() != ctx) throw std::invalid_argument("context");
    if (tokens.shape().size() != 2 || tokens.shape()[1] != config.seq_len) throw std::invalid_argument("seq_len");
    if (backward && !std::isfinite(grad_scale)) throw std::invalid_argument("grad_scale");
    const int batch = tokens.shape()[0];
    checked_count(batch, config.seq_len, config.embed_dim);
    std::vector<std::vector<int64_t>> clean = codec.encode(tokens);
    std::vector<std::vector<int64_t>> cond = clean;
    corrupt_codes(cond, config.codebook_size, config.corruption, rng);
    std::vector<float> z_hat(static_cast<size_t>(checked_count(batch, config.seq_len, config.embed_dim)), 0.f);
    const std::vector<float> query_rows = query.to_host();
    float loss = 0.f;
    const int levels = static_cast<int>(config.levels.size());
    for (int level = 0; level < levels; ++level) {
      const int ell = config.levels[static_cast<size_t>(level)];
      const nn::Tensor& logits = forward_level(z_hat, batch, level, query_rows);
      nn::IndexTensor labels(*ctx, {batch, ell});
      upload_ids(labels, clean[static_cast<size_t>(level)]);
      nn::LossResult ce = nn::sequence_cross_entropy(*ctx, logits, labels, -100);
      const float factor = weights[static_cast<size_t>(level)] * static_cast<float>(ell);
      loss += factor * ce.loss;
      if (backward) {
        ce.grad_logits.scale(grad_scale * factor);
        backward_level(ce.grad_logits, level, batch);
      }
      codec.add_level(z_hat, level, cond[static_cast<size_t>(level)].data(), batch);
    }
    if (backward) upload(query_grad, query_host);
    ModelStep result;
    result.loss = loss;
    return result;
  }

  std::vector<int64_t> sample(Codec& codec, const SampleConfig& cfg, std::mt19937& rng) {
    require_pair(codec.config(), config);
    check_sample(cfg, config.codebook_size);
    const int batch = cfg.batch_size;
    std::vector<float> z_hat(static_cast<size_t>(checked_count(batch, config.seq_len, config.embed_dim)), 0.f);
    const std::vector<float> query_rows = query.to_host();
    const int vocab = config.codebook_size;
    for (int level = 0; level < static_cast<int>(config.levels.size()); ++level) {
      const int ell = config.levels[static_cast<size_t>(level)];
      const std::vector<float> logits = forward_level(z_hat, batch, level, query_rows).to_host();
      if (static_cast<int64_t>(logits.size()) != static_cast<int64_t>(batch) * ell * vocab) throw nn::Error("logits");
      std::vector<int64_t> ids(static_cast<size_t>(batch) * static_cast<size_t>(ell));
      for (int row = 0; row < batch * ell; ++row) {
        ids[static_cast<size_t>(row)] =
            draw_code(logits.data() + static_cast<int64_t>(row) * vocab, vocab, cfg, rng);
      }
      codec.add_level(z_hat, level, ids.data(), batch);
    }
    return codec.decode(z_hat, batch);
  }

  std::vector<int64_t> complete(Codec& codec, const std::string& prompt, const SampleConfig& cfg, std::mt19937& rng) {
    require_pair(codec.config(), config);
    check_sample(cfg, config.codebook_size);
    if (cfg.batch_size != 1) throw std::invalid_argument("batch");
    if (prompt.empty()) throw std::invalid_argument("text");
    const int seq = config.seq_len;
    if (prompt.size() >= static_cast<size_t>(seq)) throw std::invalid_argument("seq_len");
    const int vocab = codec.config().vocab_size;
    const int prompt_len = static_cast<int>(prompt.size());
    std::vector<int64_t> window(static_cast<size_t>(seq), 32 < vocab ? 32 : 0);
    for (int i = 0; i < prompt_len; ++i) {
      const int byte = static_cast<unsigned char>(prompt[static_cast<size_t>(i)]);
      if (byte >= vocab) throw std::invalid_argument("byte");
      window[static_cast<size_t>(i)] = byte;
    }
    nn::IndexTensor tokens(*ctx, {1, seq});
    upload_ids(tokens, window);
    const std::vector<std::vector<int64_t>> locked = codec.encode(tokens);
    const int levels = static_cast<int>(config.levels.size());
    if (static_cast<int>(locked.size()) != levels) throw nn::Error("code");

    std::vector<float> z_hat(static_cast<size_t>(checked_count(1, seq, config.embed_dim)), 0.f);
    const std::vector<float> query_rows = query.to_host();
    const int book = config.codebook_size;
    for (int level = 0; level < levels; ++level) {
      const int ell = config.levels[static_cast<size_t>(level)];
      if (static_cast<int>(locked[static_cast<size_t>(level)].size()) != ell) throw nn::Error("code");
      const std::vector<float> logits = forward_level(z_hat, 1, level, query_rows).to_host();
      if (static_cast<int64_t>(logits.size()) != static_cast<int64_t>(ell) * book) throw nn::Error("logits");
      std::vector<int64_t> ids(static_cast<size_t>(ell));
      for (int code = 0; code < ell; ++code) {
        int begin = 0;
        int end = 0;
        token_span(code, seq, ell, begin, end);
        if (end <= prompt_len) {
          ids[static_cast<size_t>(code)] = locked[static_cast<size_t>(level)][static_cast<size_t>(code)];
        } else {
          ids[static_cast<size_t>(code)] =
              draw_code(logits.data() + static_cast<int64_t>(code) * book, book, cfg, rng);
        }
      }
      codec.add_level(z_hat, level, ids.data(), 1);
    }
    return codec.decode(z_hat, 1);
  }

  nn::Context* ctx = nullptr;
  ModelConfig config;
  nn::Tensor query;
  nn::Tensor query_grad;
  std::vector<float> query_host;
  std::vector<float> weights;
  std::unique_ptr<nn::Linear> project;
  std::unique_ptr<Trunk> trunk;
  std::optional<nn::Tensor> project_in;
  std::optional<nn::Tensor> trunk_in;
};

ConceptModel::ConceptModel(nn::Context& ctx, const ModelConfig& config, uint32_t seed) {
  validate(config);
  impl_ = std::make_unique<Impl>(ctx, config, seed);
}

ConceptModel::~ConceptModel() = default;
ConceptModel::ConceptModel(ConceptModel&&) noexcept = default;
ConceptModel& ConceptModel::operator=(ConceptModel&&) noexcept = default;

const ModelConfig& ConceptModel::config() const { return impl_->config; }

std::vector<nn::NamedParam> ConceptModel::parameters() const { return impl_->parameters(); }

void ConceptModel::zero_grad() { impl_->zero_grad(); }

void ConceptModel::train() { impl_->train(true); }

void ConceptModel::eval() { impl_->train(false); }

ModelStep ConceptModel::step(const nn::IndexTensor& tokens, Codec& codec, std::mt19937& rng, float grad_scale,
                             bool backward) {
  return impl_->step(tokens, codec, rng, grad_scale, backward);
}

std::vector<int64_t> ConceptModel::sample(Codec& codec, const SampleConfig& cfg, std::mt19937& rng) {
  eval();
  codec.eval();
  return impl_->sample(codec, cfg, rng);
}

std::vector<int64_t> ConceptModel::complete(Codec& codec, const std::string& prompt, const SampleConfig& cfg,
                                           std::mt19937& rng) {
  eval();
  codec.eval();
  return impl_->complete(codec, prompt, cfg, rng);
}

void ConceptModel::save(const std::filesystem::path& path) const {
  CheckpointWriter writer(path, kKindModel);
  const ModelConfig& config = impl_->config;
  writer.i32(config.codebook_size);
  writer.i32(config.seq_len);
  writer.i32(config.embed_dim);
  writer.i32(config.d_model);
  writer.i32(config.num_layers);
  writer.i32(config.num_heads);
  writer.i32(config.d_ff);
  writer.f32(config.dropout);
  writer.f32(config.rope_theta);
  writer.f32(config.rms_eps);
  writer.f32(config.corruption);
  writer.f32(config.alpha);
  writer.levels(config.levels);
  writer.params(parameters());
}

ConceptModel ConceptModel::load(nn::Context& ctx, const std::filesystem::path& path) {
  CheckpointReader reader(path);
  if (reader.kind() != kKindModel) throw std::runtime_error("checkpoint");
  ModelConfig config;
  config.codebook_size = reader.i32();
  config.seq_len = reader.i32();
  config.embed_dim = reader.i32();
  config.d_model = reader.i32();
  config.num_layers = reader.i32();
  config.num_heads = reader.i32();
  config.d_ff = reader.i32();
  config.dropout = reader.f32();
  config.rope_theta = reader.f32();
  config.rms_eps = reader.f32();
  config.corruption = reader.f32();
  config.alpha = reader.f32();
  config.levels = reader.levels();
  ConceptModel model(ctx, config, 1);
  reader.into(model.parameters());
  reader.done();
  return model;
}

}  // namespace ncm
