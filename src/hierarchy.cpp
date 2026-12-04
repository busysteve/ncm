#include "ncm/hierarchy.hpp"

#include "parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ncm {
namespace {

int64_t span_work(int seq, int ell, int dim) {
  if (ell < 1 || dim < 1) return 1;
  const int64_t span = (static_cast<int64_t>(seq) + ell - 1) / ell;
  return std::max<int64_t>(span, 1) * dim;
}

// Split one row across vocabulary chunks. Merging chunk winners from low index
// to high keeps a tie on the smaller index, the same rule as a forward scan.
int nearest_row_split(const float* row, const float* table, const float* norm2, int vocab, int dim) {
  const int chunks = std::min(vocab, host_threads());
  if (chunks < 2) return nearest_code(row, table, norm2, vocab, dim);
  struct Best {
    int index;
    float dist;
  };
  std::vector<Best> best(static_cast<size_t>(chunks), Best{0, std::numeric_limits<float>::infinity()});
  const int64_t chunk_work = std::max<int64_t>((static_cast<int64_t>(vocab) / chunks) * dim, 1);
  parallel_for(chunks, chunk_work, [&](int c) {
    const int begin = static_cast<int>((static_cast<int64_t>(c) * vocab) / chunks);
    const int end = static_cast<int>((static_cast<int64_t>(c + 1) * vocab) / chunks);
    int pick = begin;
    float pick_dist = std::numeric_limits<float>::infinity();
    for (int v = begin; v < end; ++v) {
      const float* entry = table + static_cast<int64_t>(v) * dim;
      float dot = 0.f;
      for (int d = 0; d < dim; ++d) dot += row[d] * entry[d];
      const float dist = norm2[v] - 2.f * dot;
      if (dist < pick_dist) {
        pick_dist = dist;
        pick = v;
      }
    }
    best[static_cast<size_t>(c)] = Best{pick, pick_dist};
  });
  int pick = best[0].index;
  float pick_dist = best[0].dist;
  for (int c = 1; c < chunks; ++c) {
    if (best[static_cast<size_t>(c)].dist < pick_dist) {
      pick_dist = best[static_cast<size_t>(c)].dist;
      pick = best[static_cast<size_t>(c)].index;
    }
  }
  return pick;
}

// Tile up to 8 query rows against each codebook row to reuse table rows in L1/L2 cache.
// Computes the exact same per-element dot product and tie-breaking order as nearest_code.
void nearest_row_block(const float* rows, const float* table, const float* norm2, int row_begin, int row_end,
                       int vocab, int dim, int64_t* ids) {
  constexpr int kMaxBlock = 8;
  const int count = row_end - row_begin;
  int best[kMaxBlock];
  float best_dist[kMaxBlock];
  const float* row_ptrs[kMaxBlock];
  for (int i = 0; i < count; ++i) {
    best[i] = 0;
    best_dist[i] = std::numeric_limits<float>::infinity();
    row_ptrs[i] = rows + static_cast<int64_t>(row_begin + i) * dim;
  }
  for (int v = 0; v < vocab; ++v) {
    const float* entry = table + static_cast<int64_t>(v) * dim;
    const float nv = norm2[v];
    for (int i = 0; i < count; ++i) {
      const float* r = row_ptrs[i];
      float dot = 0.f;
      for (int d = 0; d < dim; ++d) dot += r[d] * entry[d];
      const float dist = nv - 2.f * dot;
      if (dist < best_dist[i]) {
        best_dist[i] = dist;
        best[i] = v;
      }
    }
  }
  for (int i = 0; i < count; ++i) ids[row_begin + i] = best[i];
}

}  // namespace

void downsample(const float* src, int batch, int seq, int dim, int ell, float* dst) {
  if (batch <= 0 || ell <= 0) return;
  const int rows = batch * ell;
  parallel_for(rows, span_work(seq, ell, dim), [&](int row) {
    const int b = row / ell;
    const int code = row - b * ell;
    int begin = 0;
    int end = 0;
    token_span(code, seq, ell, begin, end);
    const int count = end - begin;
    float* out = dst + (static_cast<int64_t>(b) * ell + code) * dim;
    std::fill(out, out + dim, 0.f);
    for (int t = begin; t < end; ++t) {
      const float* line = src + (static_cast<int64_t>(b) * seq + t) * dim;
      for (int d = 0; d < dim; ++d) out[d] += line[d];
    }
    const float inv = 1.f / static_cast<float>(count);
    for (int d = 0; d < dim; ++d) out[d] *= inv;
  });
}

void upsample(const float* src, int batch, int ell, int dim, int seq, float* dst) {
  if (batch <= 0 || seq <= 0) return;
  const int rows = batch * seq;
  parallel_for(rows, std::max(dim, 1), [&](int row) {
    const int b = row / seq;
    const int t = row - b * seq;
    const int code = code_at(t, seq, ell);
    const float* from = src + (static_cast<int64_t>(b) * ell + code) * dim;
    float* to = dst + static_cast<int64_t>(row) * dim;
    std::copy(from, from + dim, to);
  });
}

void upsample_adjoint(const float* grad_seq, int batch, int seq, int dim, int ell, float* grad_codes) {
  if (batch <= 0 || ell <= 0) return;
  // Each code sums its own span in token order and writes only that row.
  // That is the same sum as walking tokens and scattering, with no shared row.
  const int rows = batch * ell;
  parallel_for(rows, span_work(seq, ell, dim), [&](int row) {
    const int b = row / ell;
    const int code = row - b * ell;
    int begin = 0;
    int end = 0;
    token_span(code, seq, ell, begin, end);
    float* to = grad_codes + (static_cast<int64_t>(b) * ell + code) * dim;
    std::fill(to, to + dim, 0.f);
    for (int t = begin; t < end; ++t) {
      const float* from = grad_seq + (static_cast<int64_t>(b) * seq + t) * dim;
      for (int d = 0; d < dim; ++d) to[d] += from[d];
    }
  });
}

void codebook_norm2(const float* table, int vocab, int dim, float* norm2) {
  if (vocab <= 0) return;
  parallel_for(vocab, std::max(dim, 1), [&](int v) {
    const float* row = table + static_cast<int64_t>(v) * dim;
    double sum = 0.0;
    for (int d = 0; d < dim; ++d) sum += static_cast<double>(row[d]) * row[d];
    norm2[v] = static_cast<float>(sum);
  });
}

void nearest_codes(const float* rows, const float* table, const float* norm2, int nrows, int vocab, int dim,
                   int64_t* ids) {
  if (nrows <= 0) return;
  const int64_t row_work = static_cast<int64_t>(std::max(vocab, 0)) * std::max(dim, 0);
  // Few long rows leave cores idle if the split is only across rows.
  if (nrows < host_threads() && row_work >= kParallelMinWork && vocab > 1 && dim > 0) {
    for (int row = 0; row < nrows; ++row) {
      ids[row] = nearest_row_split(rows + static_cast<int64_t>(row) * dim, table, norm2, vocab, dim);
    }
    return;
  }
  constexpr int kBlock = 8;
  const int blocks = (nrows + kBlock - 1) / kBlock;
  const int64_t block_work = std::max<int64_t>(row_work * std::min(nrows, kBlock), 1);
  parallel_for(blocks, block_work, [&](int block) {
    const int begin = block * kBlock;
    const int end = std::min(nrows, begin + kBlock);
    nearest_row_block(rows, table, norm2, begin, end, vocab, dim, ids);
  });
}

void gather_rows(const float* table, const int64_t* ids, int rows, int vocab, int dim, float* dst) {
  for (int r = 0; r < rows; ++r) {
    const int64_t id = ids[r];
    if (id < 0 || id >= vocab) throw std::invalid_argument("code");
  }
  if (rows <= 0) return;
  parallel_for(rows, std::max(dim, 1), [&](int r) {
    const float* src = table + ids[r] * static_cast<int64_t>(dim);
    std::copy(src, src + dim, dst + static_cast<int64_t>(r) * dim);
  });
}

}  // namespace ncm
