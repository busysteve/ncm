#pragma once

#include "ncm/codec.hpp"
#include "nn/context.hpp"
#include "nn/index_tensor.hpp"
#include "nn/layer.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ncm {

struct ModelConfig {
  int codebook_size = 0;
  int seq_len = 0;
  int embed_dim = 0;
  std::vector<int> levels;
  int d_model = 0;
  int num_layers = 1;
  int num_heads = 4;
  int d_ff = 0;
  float dropout = 0.f;
  float rope_theta = 10000.f;
  float rms_eps = 1e-5f;
  // Fraction of conditioning codes replaced by a different code from that level.
  float corruption = 0.1f;
  // 0 weights every code equally. 1 weights every level equally.
  float alpha = 0.f;
};

void validate(const ModelConfig& config);
void require_pair(const CodecConfig& codec, const ModelConfig& model);

struct ModelStep {
  float loss = 0.f;
};

struct SampleConfig {
  int batch_size = 1;
  float temperature = 0.f;
  int top_k = 0;
};

// Predicts every code of one level in one forward, conditioned on the cumulative
// reconstruction of the earlier levels. The trunk is nn transformer blocks.
class ConceptModel {
 public:
  ConceptModel(nn::Context& ctx, const ModelConfig& config, uint32_t seed);
  ~ConceptModel();
  ConceptModel(ConceptModel&&) noexcept;
  ConceptModel& operator=(ConceptModel&&) noexcept;
  ConceptModel(const ConceptModel&) = delete;
  ConceptModel& operator=(const ConceptModel&) = delete;

  const ModelConfig& config() const;
  std::vector<nn::NamedParam> parameters() const;
  void zero_grad();
  void train();
  void eval();

  // codec is read and not updated. Leave it in eval so dropout stays off.
  // Caller zero_grad once per optimizer step. Returned loss is unscaled.
  ModelStep step(const nn::IndexTensor& tokens, Codec& codec, std::mt19937& rng, float grad_scale,
                 bool backward);

  // Row-major token ids, batch_size * seq_len. Leaves this model and codec in eval.
  std::vector<int64_t> sample(Codec& codec, const SampleConfig& cfg, std::mt19937& rng);

  // One window of seq_len token ids. prompt is a strict prefix of that window.
  // A code whose token span ends at or before the prompt re-quantizes the prompt
  // residual against the current reconstruction. A code crossing the boundary is sampled.
  // batch_size must be 1. Leaves this model and codec in eval.
  std::vector<int64_t> complete(Codec& codec, const std::string& prompt, const SampleConfig& cfg,
                                std::mt19937& rng);

  // Batched prompted completion. Returns row-major token ids of size batch_size * seq_len.
  // Encodes the prompt once and runs all batch_size draws together. Leaves both in eval.
  std::vector<int64_t> complete_batch(Codec& codec, const std::string& prompt, const SampleConfig& cfg,
                                      std::mt19937& rng);

  void save(const std::filesystem::path& path) const;
  static ConceptModel load(nn::Context& ctx, const std::filesystem::path& path);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ncm
