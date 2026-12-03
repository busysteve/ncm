#pragma once

#include "ncm/codec.hpp"
#include "ncm/model.hpp"
#include "nn/optim.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ncm {

struct Spec {
  CodecConfig codec;
  ModelConfig model;
};

namespace presets {

Spec tiny(int vocab_size = 256);
Spec small(int vocab_size = 256);
Spec medium(int vocab_size = 256);
Spec base(int vocab_size = 256);
// tiny, small, medium, or base. Any other name throws preset.
Spec named(const std::string& name, int vocab_size = 256);

}  // namespace presets

int64_t parameter_count(const std::vector<nn::NamedParam>& params);

// Contiguous decay / no-decay runs. Concatenating group.params is parameters() order.
// Rank-2 tensors decay, except a name containing "norm" or "ln", or ending in ".bias".
std::vector<nn::AdamWGroup> adamw_groups(const std::vector<nn::NamedParam>& params, float weight_decay);

}  // namespace ncm
