#include "trunk.hpp"

#include "nn/error.hpp"
#include "nn/layers/layer_norm.hpp"
#include "nn/layers/linear.hpp"
#include "nn/layers/rms_norm.hpp"

#include <stdexcept>
#include <utility>

namespace ncm {

nn::TransformerBlockSpec block_spec(int d_model, int num_heads, int d_ff, float dropout, bool rope,
                                    float rope_theta, float rms_eps) {
  nn::TransformerBlockSpec spec;
  spec.d_model = d_model;
  spec.num_heads = num_heads;
  spec.d_ff = d_ff;
  spec.dropout = dropout;
  spec.bias = false;
  spec.use_rope = rope;
  spec.activation = nn::TransformerActivation::SwiGLU;
  spec.causal = false;
  spec.rope_theta = rope_theta;
  spec.rms_eps = rms_eps;
  return spec;
}

namespace {

void prefix_params(std::vector<nn::NamedParam>& out, const nn::Layer& layer, const std::string& prefix) {
  for (nn::NamedParam param : layer.parameters()) {
    param.name = prefix + param.name;
    out.push_back(param);
  }
}

}  // namespace

Trunk::~Trunk() = default;

Trunk::Trunk(nn::Context& ctx, int layers, const nn::TransformerBlockSpec& spec, int head_out, std::mt19937& rng)
    : d_model_(spec.d_model) {
  if (layers < 0 || head_out < 0 || spec.d_model < 1) throw std::invalid_argument("layers");
  blocks_.reserve(static_cast<size_t>(layers));
  for (int i = 0; i < layers; ++i) {
    blocks_.push_back(std::make_unique<nn::TransformerBlock>(ctx, spec, rng));
  }
  if (spec.use_rope) {
    norm_ = std::make_unique<nn::RMSNorm>(ctx, spec.d_model, spec.rms_eps);
  } else {
    norm_ = std::make_unique<nn::LayerNorm>(ctx, spec.d_model);
  }
  if (head_out > 0) {
    head_ = std::make_unique<nn::Linear>(ctx, spec.d_model, head_out, false, rng);
  }
}

const nn::Tensor& Trunk::forward(const nn::Tensor& input) {
  if (input.rank() != 3 || input.shape()[2] != d_model_) throw nn::Error("trunk input");
  const nn::Tensor* y = &input;
  for (const std::unique_ptr<nn::TransformerBlock>& block : blocks_) y = &block->forward(*y);
  y = &norm_->forward(*y);
  if (head_) y = &head_->forward(*y);
  forwarded_ = true;
  return *y;
}

const nn::Tensor& Trunk::backward(const nn::Tensor& grad) {
  if (!forwarded_) throw nn::Error("trunk backward");
  forwarded_ = false;
  const nn::Tensor* g = &grad;
  if (head_) g = &head_->backward(*g);
  g = &norm_->backward(*g);
  for (int i = static_cast<int>(blocks_.size()) - 1; i >= 0; --i) g = &blocks_[static_cast<size_t>(i)]->backward(*g);
  return *g;
}

std::vector<nn::NamedParam> Trunk::parameters(const std::string& prefix) const {
  std::vector<nn::NamedParam> out;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    prefix_params(out, *blocks_[i], prefix + std::to_string(i) + ".");
  }
  prefix_params(out, *norm_, prefix + "norm.");
  if (head_) prefix_params(out, *head_, prefix + "head.");
  return out;
}

void Trunk::zero_grad() {
  for (const std::unique_ptr<nn::TransformerBlock>& block : blocks_) block->zero_grad();
  norm_->zero_grad();
  if (head_) head_->zero_grad();
}

void Trunk::train(bool on) {
  for (const std::unique_ptr<nn::TransformerBlock>& block : blocks_) block->set_training(on);
  norm_->set_training(on);
  if (head_) head_->set_training(on);
}

}  // namespace ncm
