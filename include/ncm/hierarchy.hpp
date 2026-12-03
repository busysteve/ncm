#pragma once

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

// Independent codes, tokens, and codebook rows run on the host thread pool when the
// arithmetic is large. A short call stays on the caller. Within one code the sum
// walks that code's token span from low index to high.
void downsample(const float* src, int batch, int seq, int dim, int ell, float* dst);
void upsample(const float* src, int batch, int ell, int dim, int seq, float* dst);
void upsample_adjoint(const float* grad_seq, int batch, int seq, int dim, int ell, float* grad_codes);
void codebook_norm2(const float* table, int vocab, int dim, float* norm2);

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

// One code per row of `rows`. A tie keeps the smaller index, including when the
// search itself is split across the vocabulary.
void nearest_codes(const float* rows, const float* table, const float* norm2, int nrows, int vocab, int dim,
                   int64_t* ids);

void gather_rows(const float* table, const int64_t* ids, int rows, int vocab, int dim, float* dst);

}  // namespace ncm
