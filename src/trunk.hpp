#pragma once

#include "nn/context.hpp"
#include "nn/layer.hpp"
#include "nn/layers/transformer_block.hpp"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ncm {

nn::TransformerBlockSpec block_spec(int d_model, int num_heads, int d_ff, float dropout, bool rope,
                                    float rope_theta, float rms_eps);

// Blocks, a final norm, and an optional linear head. One backward per forward.
class Trunk {
 public:
  Trunk(nn::Context& ctx, int layers, const nn::TransformerBlockSpec& spec, int head_out, std::mt19937& rng);
  ~Trunk();
  const nn::Tensor& forward(const nn::Tensor& input);
  const nn::Tensor& backward(const nn::Tensor& grad);
  std::vector<nn::NamedParam> parameters(const std::string& prefix) const;
  void zero_grad();
  void train(bool on);

 private:
  nn::Context* ctx_ = nullptr;
  int d_model_ = 0;
  std::vector<std::unique_ptr<nn::TransformerBlock>> blocks_;
  std::unique_ptr<nn::Layer> norm_;
  std::unique_ptr<nn::Linear> head_;
  bool forwarded_ = false;
};

}  // namespace ncm
