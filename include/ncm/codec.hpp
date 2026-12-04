#pragma once

#include "nn/context.hpp"
#include "nn/index_tensor.hpp"
#include "nn/layer.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <vector>

namespace ncm {

struct CodecConfig {
  int vocab_size = 0;
  int seq_len = 0;
  int embed_dim = 0;
  int codebook_size = 0;
  std::vector<int> levels;
  int enc_layers = 1;
  int dec_layers = 1;
  int num_heads = 4;
  int d_ff = 0;
  float dropout = 0.f;
  float commitment_cost = 0.25f;
  // Probability of training on a random strict prefix of the hierarchy.
  // 0 always uses every level. 1 always drops at least the finest level when two exist.
  float nested_dropout = 0.f;
  bool rope = true;
  float rope_theta = 10000.f;
  float rms_eps = 1e-5f;
};

void validate(const CodecConfig& config);

struct CodecStep {
  float loss = 0.f;
  float recon = 0.f;
  float vq = 0.f;
  int cutoff = 0;
};

// Multiscale residual VQ-VAE. The encoder, decoder, and codebooks are nn layers.
// Nearest-code search and the length resize run on the host. Gradients of the
// selected rows go through nn::Embedding.
class Codec {
 public:
  Codec(nn::Context& ctx, const CodecConfig& config, uint32_t seed);
  ~Codec();
  Codec(Codec&&) noexcept;
  Codec& operator=(Codec&&) noexcept;
  Codec(const Codec&) = delete;
  Codec& operator=(const Codec&) = delete;

  const CodecConfig& config() const;
  std::vector<nn::NamedParam> parameters() const;
  void zero_grad();
  void train();
  void eval();

  // Caller zero_grad once per optimizer step. backward accumulates.
  // grad_scale is 1/grad_accum_steps. The returned losses are unscaled.
  CodecStep step(const nn::IndexTensor& tokens, std::mt19937& rng, float grad_scale, bool backward);

  // One vector per level, row-major (batch, ell_k). Uses every level.
  std::vector<std::vector<int64_t>> encode(const nn::IndexTensor& tokens);

  // Host encoder latent z, row-major (batch, seq_len, embed_dim).
  std::vector<float> encode_latent(const nn::IndexTensor& tokens);

  // Nearest code index in `level`'s codebook for one vector of length embed_dim.
  int nearest_level_code(int level, const float* vec) const;

  // Argmax tokens, row-major (batch, seq_len), from a cumulative reconstruction.
  std::vector<int64_t> decode(const std::vector<float>& z_hat, int batch);

  // z_hat is batch * seq_len * embed_dim. Adds this level's upsampled codes.
  void add_level(std::vector<float>& z_hat, int level, const int64_t* ids, int batch) const;

  void save(const std::filesystem::path& path) const;
  static Codec load(nn::Context& ctx, const std::filesystem::path& path);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ncm
