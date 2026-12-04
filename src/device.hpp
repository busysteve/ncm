#pragma once

#include "nn/context.hpp"
#include "nn/index_tensor.hpp"
#include "nn/tensor.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ncm {

inline nn::Tensor& hold(std::optional<nn::Tensor>& slot, nn::Context& ctx, std::vector<int> shape) {
  if (!slot || slot->shape() != shape) slot.emplace(ctx, std::move(shape));
  return *slot;
}

inline nn::IndexTensor& hold_ids(std::optional<nn::IndexTensor>& slot, nn::Context& ctx, std::vector<int> shape) {
  if (!slot || slot->shape() != shape) slot.emplace(ctx, std::move(shape));
  return *slot;
}

inline void upload(nn::Tensor& dst, const std::vector<float>& src) {
  dst.copy_from_host(src.data(), static_cast<int64_t>(src.size()));
  dst.context().synchronize();
}

inline void upload_ids(nn::IndexTensor& dst, const std::vector<int64_t>& src) {
  dst.copy_from_host(src.data(), static_cast<int64_t>(src.size()));
  dst.context().synchronize();
}

inline void require_finite(const std::vector<float>& values, const char* what) {
  for (float value : values) {
    if (!std::isfinite(value)) throw std::runtime_error(what);
  }
}

inline int64_t checked_count(int batch, int seq, int dim) {
  if (batch < 1) throw std::invalid_argument("batch");
  const int64_t n = static_cast<int64_t>(batch) * seq * dim;
  if (n > 0x7fffffffLL) throw std::invalid_argument("batch");
  return n;
}

}  // namespace ncm
