#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ncm {

// Code index of one token when a level of length ell covers seq tokens.
// The same map is the upsample (repeat) and its adjoint (sum), so the
// residual reconstruction and the codebook gradient stay a pair.
inline int code_at(int token, int seq, int ell) {
  return static_cast<int>((static_cast<int64_t>(token) * ell) / seq);
}

inline void token_span(int code, int seq, int ell, int& begin, int& end) {
  begin = static_cast<int>((static_cast<int64_t>(code) * seq + ell - 1) / ell);
  end = static_cast<int>((static_cast<int64_t>(code + 1) * seq + ell - 1) / ell);
}

inline void validate_levels(const std::vector<int>& levels, int seq_len) {
  if (seq_len < 1) throw std::invalid_argument("seq_len");
  if (levels.empty()) throw std::invalid_argument("levels");
  int previous = 0;
  for (int ell : levels) {
    if (ell <= previous || ell > seq_len) throw std::invalid_argument("levels");
    previous = ell;
  }
  if (levels.back() != seq_len) throw std::invalid_argument("levels");
}

// w_k = ell_k^(-alpha) / sum_j ell_j^(1-alpha).
// alpha 0 gives every code an equal share. alpha 1 gives every level an equal share.
inline std::vector<float> level_weights(const std::vector<int>& levels, float alpha) {
  if (!std::isfinite(alpha)) throw std::invalid_argument("alpha");
  if (levels.empty()) throw std::invalid_argument("levels");
  double denom = 0.0;
  for (int ell : levels) {
    if (ell < 1) throw std::invalid_argument("levels");
    denom += std::pow(static_cast<double>(ell), 1.0 - static_cast<double>(alpha));
  }
  if (!(denom > 0.0) || !std::isfinite(denom)) throw std::invalid_argument("levels");
  std::vector<float> weights;
  weights.reserve(levels.size());
  for (int ell : levels) {
    const double value =
        std::pow(static_cast<double>(ell), -static_cast<double>(alpha)) / denom;
    weights.push_back(static_cast<float>(value));
  }
  return weights;
}

inline void downsample(const float* src, int batch, int seq, int dim, int ell, float* dst) {
  for (int b = 0; b < batch; ++b) {
    for (int code = 0; code < ell; ++code) {
      int begin = 0;
      int end = 0;
      token_span(code, seq, ell, begin, end);
      const int count = end - begin;
      float* out = dst + (static_cast<int64_t>(b) * ell + code) * dim;
      std::fill(out, out + dim, 0.f);
      for (int t = begin; t < end; ++t) {
        const float* row = src + (static_cast<int64_t>(b) * seq + t) * dim;
        for (int d = 0; d < dim; ++d) out[d] += row[d];
      }
      const float inv = 1.f / static_cast<float>(count);
      for (int d = 0; d < dim; ++d) out[d] *= inv;
    }
  }
}

inline void upsample(const float* src, int batch, int ell, int dim, int seq, float* dst) {
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < seq; ++t) {
      const int code = code_at(t, seq, ell);
      const float* from = src + (static_cast<int64_t>(b) * ell + code) * dim;
      float* to = dst + (static_cast<int64_t>(b) * seq + t) * dim;
      std::copy(from, from + dim, to);
    }
  }
}

inline void upsample_adjoint(const float* grad_seq, int batch, int seq, int dim, int ell,
                             float* grad_codes) {
  std::fill(grad_codes, grad_codes + static_cast<int64_t>(batch) * ell * dim, 0.f);
  for (int b = 0; b < batch; ++b) {
    for (int t = 0; t < seq; ++t) {
      const int code = code_at(t, seq, ell);
      const float* from = grad_seq + (static_cast<int64_t>(b) * seq + t) * dim;
      float* to = grad_codes + (static_cast<int64_t>(b) * ell + code) * dim;
      for (int d = 0; d < dim; ++d) to[d] += from[d];
    }
  }
}

inline void codebook_norm2(const float* table, int vocab, int dim, float* norm2) {
  for (int v = 0; v < vocab; ++v) {
    const float* row = table + static_cast<int64_t>(v) * dim;
    double sum = 0.0;
    for (int d = 0; d < dim; ++d) sum += static_cast<double>(row[d]) * row[d];
    norm2[v] = static_cast<float>(sum);
  }
}

// Smaller index wins a tie, so the same vector and table always pick the same code.
inline int nearest_code(const float* row, const float* table, const float* norm2, int vocab, int dim) {
  float row_norm = 0.f;
  for (int d = 0; d < dim; ++d) row_norm += row[d] * row[d];
  int best = 0;
  float best_dist = std::numeric_limits<float>::infinity();
  for (int v = 0; v < vocab; ++v) {
    const float* entry = table + static_cast<int64_t>(v) * dim;
    float dot = 0.f;
    for (int d = 0; d < dim; ++d) dot += row[d] * entry[d];
    const float dist = row_norm + norm2[v] - 2.f * dot;
    if (dist < best_dist) {
      best_dist = dist;
      best = v;
    }
  }
  return best;
}

inline void gather_rows(const float* table, const int64_t* ids, int rows, int vocab, int dim, float* dst) {
  for (int r = 0; r < rows; ++r) {
    const int64_t id = ids[r];
    if (id < 0 || id >= vocab) throw std::invalid_argument("code");
    const float* src = table + id * static_cast<int64_t>(dim);
    std::copy(src, src + dim, dst + static_cast<int64_t>(r) * dim);
  }
}

}  // namespace ncm
