#include "ncm/codec.hpp"

#include "checkpoint.hpp"
#include "device.hpp"
#include "ncm/hierarchy.hpp"
#include "parallel.hpp"
#include "trunk.hpp"

#include "nn/error.hpp"
#include "nn/init.hpp"
#include "nn/layers/embedding.hpp"
#include "nn/loss.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ncm {
namespace {

void append_named(std::vector<nn::NamedParam>& out, const nn::Layer& layer, const std::string& prefix) {
  for (nn::NamedParam param : layer.parameters()) {
    param.name = prefix + param.name;
    out.push_back(std::move(param));
  }
}

void check_tokens(const nn::IndexTensor& tokens, const CodecConfig& config, nn::Context& ctx) {
  if (&tokens.context() != &ctx) throw std::invalid_argument("context");
  if (tokens.shape().size() != 2 || tokens.shape()[1] != config.seq_len) throw std::invalid_argument("seq_len");
  checked_count(tokens.shape()[0], config.seq_len, config.embed_dim);
}

}  // namespace

struct Codec::Impl {
  explicit Impl(nn::Context& context, CodecConfig cfg, uint32_t seed) : ctx(&context), config(std::move(cfg)) {
    validate(config);
    std::mt19937 rng(seed);
    const int dim = config.embed_dim;
    tok = std::make_unique<nn::Embedding>(*ctx, config.vocab_size, dim, rng);
    pos = std::make_unique<nn::Embedding>(*ctx, config.seq_len, dim, rng);
    const nn::TransformerBlockSpec spec =
        block_spec(dim, config.num_heads, config.d_ff, config.dropout, false, config.rope_theta, config.rms_eps);
    enc = std::make_unique<Trunk>(*ctx, config.enc_layers, spec, 0, rng);
    dec_pos = std::make_unique<nn::Embedding>(*ctx, config.seq_len, dim, rng);
    nn::TransformerBlockSpec dec_spec = spec;
    dec_spec.use_rope = config.rope;
    dec = std::make_unique<Trunk>(*ctx, config.dec_layers, dec_spec, config.vocab_size, rng);
    const size_t nlevels = config.levels.size();
    books.reserve(nlevels);
    // Unit-norm-scaled codebook init (~1/sqrt(dim)) keeps initial ||e||^2 small and uniform,
    // so nearest-code search is driven by direction rather than random norm luck.
    const float book_std = 1.f / std::sqrt(static_cast<float>(dim));
    for (size_t level = 0; level < nlevels; ++level) {
      books.push_back(std::make_unique<nn::Embedding>(*ctx, config.codebook_size, dim, rng));
      nn::normal_(*books.back()->parameters()[0].value, 0.f, book_std, rng);
    }
    book_ids.resize(nlevels);
    book_grads.resize(nlevels);
    cached_tables.resize(nlevels);
    cached_norm2.resize(nlevels);
    cached_valid.assign(nlevels, false);
  }

  std::vector<nn::NamedParam> parameters() const {
    std::vector<nn::NamedParam> out;
    append_named(out, *tok, "tok_emb.");
    append_named(out, *pos, "pos_emb.");
    const std::vector<nn::NamedParam> enc_params = enc->parameters("enc.");
    out.insert(out.end(), enc_params.begin(), enc_params.end());
    for (size_t level = 0; level < books.size(); ++level) {
      append_named(out, *books[level], "codebook." + std::to_string(level) + ".");
    }
    append_named(out, *dec_pos, "dec_pos.");
    const std::vector<nn::NamedParam> dec_params = dec->parameters("dec.");
    out.insert(out.end(), dec_params.begin(), dec_params.end());
    return out;
  }

  void invalidate_cache() const { std::fill(cached_valid.begin(), cached_valid.end(), false); }

  void zero_grad() {
    tok->zero_grad();
    pos->zero_grad();
    enc->zero_grad();
    dec_pos->zero_grad();
    dec->zero_grad();
    for (const std::unique_ptr<nn::Embedding>& book : books) book->zero_grad();
  }

  void train(bool on) {
    if (on || training) invalidate_cache();
    training = on;
    enc->train(on);
    dec->train(on);
  }

  // In eval mode the codec is frozen, so host codebook copies and squared norms stay cached
  // across steps and MBR candidates instead of downloading from the device every call.
  const std::vector<float>& host_table(int level, std::vector<float>& scratch,
                                       const std::vector<float>** norm2_out) const {
    const size_t idx = static_cast<size_t>(level);
    if (!training) {
      if (!cached_valid[idx]) {
        cached_tables[idx] = books[idx]->parameters()[0].value->to_host();
        cached_norm2[idx].resize(static_cast<size_t>(config.codebook_size));
        codebook_norm2(cached_tables[idx].data(), config.codebook_size, config.embed_dim, cached_norm2[idx].data());
        cached_valid[idx] = true;
      }
      if (norm2_out != nullptr) *norm2_out = &cached_norm2[idx];
      return cached_tables[idx];
    }
    scratch = books[idx]->parameters()[0].value->to_host();
    if (norm2_out != nullptr) {
      cached_norm2[idx].resize(static_cast<size_t>(config.codebook_size));
      codebook_norm2(scratch.data(), config.codebook_size, config.embed_dim, cached_norm2[idx].data());
      *norm2_out = &cached_norm2[idx];
    }
    return scratch;
  }

  void ensure_positions(int batch) {
    if (pos_ids && pos_ids->shape().size() == 2 && pos_ids->shape()[0] == batch &&
        pos_ids->shape()[1] == config.seq_len) {
      return;
    }
    pos_ids.emplace(*ctx, std::vector<int>{batch, config.seq_len});
    std::vector<int64_t> host(static_cast<size_t>(batch) * static_cast<size_t>(config.seq_len));
    for (int row = 0; row < batch; ++row) {
      for (int col = 0; col < config.seq_len; ++col) {
        host[static_cast<size_t>(row) * static_cast<size_t>(config.seq_len) + static_cast<size_t>(col)] = col;
      }
    }
    upload_ids(*pos_ids, host);
  }

  std::vector<float> encode_z(const nn::IndexTensor& tokens) {
    check_tokens(tokens, config, *ctx);
    const int batch = tokens.shape()[0];
    ensure_positions(batch);
    const std::vector<float> tok_rows = tok->forward_indices(tokens).to_host();
    const std::vector<float> pos_rows = pos->forward_indices(*pos_ids).to_host();
    std::vector<float> sum = tok_rows;
    if (sum.size() != pos_rows.size()) throw nn::Error("latent");
    const int n = static_cast<int>(sum.size());
    parallel_for(n, 1, [&](int i) { sum[static_cast<size_t>(i)] += pos_rows[static_cast<size_t>(i)]; });
    nn::Tensor& input = hold(embedded, *ctx, {batch, config.seq_len, config.embed_dim});
    upload(input, sum);
    const std::vector<float> z = enc->forward(input).to_host();
    require_finite(z, "non-finite latent");
    return z;
  }

  // z_hat starts at 0. Each kept level quantizes the residual and adds its upsample.
  // When backward is true, each level's codebook receives only its per-level codebook MSE gradient
  // (stop-gradient on the decoder path), and commit_sum accumulates (z - z_hat_k) for the encoder.
  float quantize(const std::vector<float>& z, int batch, int cutoff, bool tape, float grad_scale,
                 std::vector<float>& z_hat, std::vector<std::vector<int64_t>>& codes,
                 std::vector<float>* commit_sum) {
    const int seq = config.seq_len;
    const int dim = config.embed_dim;
    const int vocab = config.codebook_size;
    z_hat.assign(z.size(), 0.f);
    codes.assign(static_cast<size_t>(cutoff), {});
    if (commit_sum != nullptr) commit_sum->assign(z.size(), 0.f);
    std::vector<float> residual = z;
    std::vector<float> scratch_table;
    std::vector<float> up(z.size());
    std::vector<float> grad_cb_seq;
    if (tape) grad_cb_seq.resize(z.size());
    const int n = static_cast<int>(z.size());
    const float cb_scale = tape ? (grad_scale * 2.f / (static_cast<float>(z.size()) * static_cast<float>(cutoff))) : 0.f;
    double mse_sum = 0.0;
    for (int level = 0; level < cutoff; ++level) {
      const size_t idx = static_cast<size_t>(level);
      const int ell = config.levels[idx];
      const std::vector<float>* norm2 = nullptr;
      const std::vector<float>& table = host_table(level, scratch_table, &norm2);
      std::vector<float> down(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
      downsample(residual.data(), batch, seq, dim, ell, down.data());
      std::vector<int64_t> ids(static_cast<size_t>(batch) * static_cast<size_t>(ell));
      nearest_codes(down.data(), table.data(), norm2->data(), batch * ell, vocab, dim, ids.data());
      if (tape) {
        nn::IndexTensor& index = hold_ids(book_ids[idx], *ctx, {batch, ell});
        upload_ids(index, ids);
        // Record cache_indices_ on the embedding so backward scatters into the chosen rows.
        (void)books[idx]->forward_indices(index);
      }
      // Always gather from the float32 codebook table so train and eval match regardless of activation dtype.
      std::vector<float> gathered(ids.size() * static_cast<size_t>(dim));
      gather_rows(table.data(), ids.data(), batch * ell, vocab, dim, gathered.data());
      upsample(gathered.data(), batch, ell, dim, seq, up.data());
      parallel_for(n, 1, [&](int i) {
        const size_t k = static_cast<size_t>(i);
        z_hat[k] += up[k];
        residual[k] = z[k] - z_hat[k];
        if (commit_sum != nullptr) (*commit_sum)[k] += residual[k];
        if (tape) grad_cb_seq[k] = -cb_scale * residual[k];
      });
      double sse = 0.0;
      for (size_t i = 0; i < z.size(); ++i) {
        const double r = static_cast<double>(residual[i]);
        sse += r * r;
      }
      mse_sum += sse / static_cast<double>(z.size());
      if (tape) {
        std::vector<float> rows(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
        upsample_adjoint(grad_cb_seq.data(), batch, seq, dim, ell, rows.data());
        nn::Tensor& slot = hold(book_grads[idx], *ctx, {batch, ell, dim});
        upload(slot, rows);
        books[idx]->backward(slot);
      }
      codes[idx] = std::move(ids);
    }
    return static_cast<float>(mse_sum / static_cast<double>(cutoff));
  }

  int sample_cutoff(std::mt19937& rng) const {
    const int levels = static_cast<int>(config.levels.size());
    if (!(config.nested_dropout > 0.f) || levels < 2) return levels;
    std::uniform_real_distribution<float> unit(0.f, 1.f);
    if (unit(rng) >= config.nested_dropout) return levels;
    std::uniform_int_distribution<int> pick(1, levels - 1);
    return pick(rng);
  }

  CodecStep step(const nn::IndexTensor& tokens, std::mt19937& rng, float grad_scale, bool backward) {
    if (backward && !std::isfinite(grad_scale)) throw std::invalid_argument("grad_scale");
    if (backward) invalidate_cache();
    const std::vector<float> z = encode_z(tokens);
    const int batch = tokens.shape()[0];
    const int cutoff = sample_cutoff(rng);
    std::vector<float> z_hat;
    std::vector<std::vector<int64_t>> codes;
    std::vector<float> commit_sum;
    const float mse = quantize(z, batch, cutoff, backward, grad_scale, z_hat, codes, backward ? &commit_sum : nullptr);

    const std::vector<float> dec_pos_rows = dec_pos->forward_indices(*pos_ids).to_host();
    if (dec_pos_rows.size() != z_hat.size()) throw nn::Error("latent");
    std::vector<float> dec_in = z_hat;
    const int n = static_cast<int>(dec_in.size());
    parallel_for(n, 1, [&](int i) { dec_in[static_cast<size_t>(i)] += dec_pos_rows[static_cast<size_t>(i)]; });
    nn::Tensor& input = hold(decoded, *ctx, {batch, config.seq_len, config.embed_dim});
    upload(input, dec_in);
    const nn::Tensor& logits = dec->forward(input);
    nn::LossResult loss = nn::sequence_cross_entropy(*ctx, logits, tokens, -100);
    CodecStep result;
    result.recon = loss.loss;
    result.cutoff = cutoff;
    result.vq = (config.commitment_cost + 1.f) * mse;
    result.loss = result.recon + result.vq;
    if (!backward) return result;

    loss.grad_logits.scale(grad_scale);
    const nn::Tensor& grad_hat_dev = dec->backward(loss.grad_logits);
    dec_pos->backward(grad_hat_dev);
    const std::vector<float> grad_hat = grad_hat_dev.to_host();
    if (grad_hat.size() != z.size()) throw nn::Error("latent");

    const float commit_scale =
        config.commitment_cost * grad_scale * 2.f / (static_cast<float>(z.size()) * static_cast<float>(cutoff));
    std::vector<float> grad_z(z.size());
    parallel_for(n, 1, [&](int i) {
      const size_t k = static_cast<size_t>(i);
      grad_z[k] = grad_hat[k] + commit_scale * commit_sum[k];
    });
    const int dim = config.embed_dim;
    nn::Tensor& grad_in = hold(enc_grad_in, *ctx, {batch, config.seq_len, dim});
    upload(grad_in, grad_z);
    const nn::Tensor& grad_emb_dev = enc->backward(grad_in);
    tok->backward(grad_emb_dev);
    pos->backward(grad_emb_dev);
    ctx->synchronize();
    return result;
  }

  std::vector<int64_t> decode(const std::vector<float>& z_hat, int batch) {
    const int64_t need = checked_count(batch, config.seq_len, config.embed_dim);
    if (static_cast<int64_t>(z_hat.size()) != need) throw std::invalid_argument("latent");
    ensure_positions(batch);
    const std::vector<float> dec_pos_rows = dec_pos->forward_indices(*pos_ids).to_host();
    if (dec_pos_rows.size() != z_hat.size()) throw nn::Error("latent");
    std::vector<float> dec_in = z_hat;
    const int n = static_cast<int>(dec_in.size());
    parallel_for(n, 1, [&](int i) { dec_in[static_cast<size_t>(i)] += dec_pos_rows[static_cast<size_t>(i)]; });
    nn::Tensor& input = hold(decoded, *ctx, {batch, config.seq_len, config.embed_dim});
    upload(input, dec_in);
    const std::vector<float> logits = dec->forward(input).to_host();
    const int vocab = config.vocab_size;
    const int64_t rows = static_cast<int64_t>(batch) * config.seq_len;
    if (static_cast<int64_t>(logits.size()) != rows * vocab) throw nn::Error("logits");
    std::vector<int64_t> ids(static_cast<size_t>(rows));
    for (int64_t row = 0; row < rows; ++row) {
      const float* line = logits.data() + row * vocab;
      int best = 0;
      float best_value = line[0];
      for (int id = 1; id < vocab; ++id) {
        if (line[id] > best_value) {
          best_value = line[id];
          best = id;
        }
      }
      ids[static_cast<size_t>(row)] = best;
    }
    return ids;
  }

  void add_level(std::vector<float>& z_hat, int level, const int64_t* ids, int batch) const {
    if (level < 0 || level >= static_cast<int>(config.levels.size())) throw std::invalid_argument("level");
    const int ell = config.levels[static_cast<size_t>(level)];
    const int dim = config.embed_dim;
    const int64_t need = checked_count(batch, config.seq_len, dim);
    if (static_cast<int64_t>(z_hat.size()) != need || ids == nullptr) throw std::invalid_argument("latent");
    std::vector<float> scratch_table;
    const std::vector<float>& table = host_table(level, scratch_table, nullptr);
    std::vector<float> gathered(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
    gather_rows(table.data(), ids, batch * ell, config.codebook_size, dim, gathered.data());
    std::vector<float> up(z_hat.size());
    upsample(gathered.data(), batch, ell, dim, config.seq_len, up.data());
    const int n = static_cast<int>(z_hat.size());
    parallel_for(n, 1, [&](int i) { z_hat[static_cast<size_t>(i)] += up[static_cast<size_t>(i)]; });
  }

  int nearest_level_code(int level, const float* vec) const {
    if (level < 0 || level >= static_cast<int>(config.levels.size())) throw std::invalid_argument("level");
    if (vec == nullptr) throw std::invalid_argument("latent");
    std::vector<float> scratch_table;
    const std::vector<float>* norm2 = nullptr;
    const std::vector<float>& table = host_table(level, scratch_table, &norm2);
    return nearest_code(vec, table.data(), norm2->data(), config.codebook_size, config.embed_dim);
  }

  nn::Context* ctx = nullptr;
  CodecConfig config;
  bool training = true;
  std::unique_ptr<nn::Embedding> tok;
  std::unique_ptr<nn::Embedding> pos;
  std::unique_ptr<Trunk> enc;
  std::unique_ptr<nn::Embedding> dec_pos;
  std::unique_ptr<Trunk> dec;
  std::vector<std::unique_ptr<nn::Embedding>> books;
  std::optional<nn::IndexTensor> pos_ids;
  std::optional<nn::Tensor> embedded;
  std::optional<nn::Tensor> decoded;
  std::optional<nn::Tensor> enc_grad_in;
  std::vector<std::optional<nn::IndexTensor>> book_ids;
  std::vector<std::optional<nn::Tensor>> book_grads;
  mutable std::vector<std::vector<float>> cached_tables;
  mutable std::vector<std::vector<float>> cached_norm2;
  mutable std::vector<bool> cached_valid;
};

Codec::Codec(nn::Context& ctx, const CodecConfig& config, uint32_t seed)
    : impl_(std::make_unique<Impl>(ctx, config, seed)) {}

Codec::~Codec() = default;
Codec::Codec(Codec&&) noexcept = default;
Codec& Codec::operator=(Codec&&) noexcept = default;

const CodecConfig& Codec::config() const { return impl_->config; }

std::vector<nn::NamedParam> Codec::parameters() const { return impl_->parameters(); }

void Codec::zero_grad() { impl_->zero_grad(); }

void Codec::train() { impl_->train(true); }

void Codec::eval() { impl_->train(false); }

CodecStep Codec::step(const nn::IndexTensor& tokens, std::mt19937& rng, float grad_scale, bool backward) {
  return impl_->step(tokens, rng, grad_scale, backward);
}

std::vector<std::vector<int64_t>> Codec::encode(const nn::IndexTensor& tokens) {
  const std::vector<float> z = impl_->encode_z(tokens);
  std::vector<float> z_hat;
  std::vector<std::vector<int64_t>> codes;
  impl_->quantize(z, tokens.shape()[0], static_cast<int>(impl_->config.levels.size()), false, 0.f, z_hat, codes,
                  nullptr);
  return codes;
}

std::vector<float> Codec::encode_latent(const nn::IndexTensor& tokens) { return impl_->encode_z(tokens); }

int Codec::nearest_level_code(int level, const float* vec) const { return impl_->nearest_level_code(level, vec); }

std::vector<int64_t> Codec::decode(const std::vector<float>& z_hat, int batch) { return impl_->decode(z_hat, batch); }

void Codec::add_level(std::vector<float>& z_hat, int level, const int64_t* ids, int batch) const {
  impl_->add_level(z_hat, level, ids, batch);
}

void Codec::save(const std::filesystem::path& path) const {
  CheckpointWriter writer(path, kKindCodec);
  const CodecConfig& config = impl_->config;
  writer.i32(config.vocab_size);
  writer.i32(config.seq_len);
  writer.i32(config.embed_dim);
  writer.i32(config.codebook_size);
  writer.i32(config.enc_layers);
  writer.i32(config.dec_layers);
  writer.i32(config.num_heads);
  writer.i32(config.d_ff);
  writer.f32(config.dropout);
  writer.f32(config.commitment_cost);
  writer.f32(config.nested_dropout);
  writer.i32(config.rope ? 1 : 0);
  writer.f32(config.rope_theta);
  writer.f32(config.rms_eps);
  writer.levels(config.levels);
  writer.params(parameters());
}

Codec Codec::load(nn::Context& ctx, const std::filesystem::path& path) {
  CheckpointReader reader(path);
  if (reader.kind() != kKindCodec) throw std::runtime_error("checkpoint");
  CodecConfig config;
  config.vocab_size = reader.i32();
  config.seq_len = reader.i32();
  config.embed_dim = reader.i32();
  config.codebook_size = reader.i32();
  config.enc_layers = reader.i32();
  config.dec_layers = reader.i32();
  config.num_heads = reader.i32();
  config.d_ff = reader.i32();
  config.dropout = reader.f32();
  config.commitment_cost = reader.f32();
  config.nested_dropout = reader.f32();
  const int rope = reader.i32();
  if (rope != 0 && rope != 1) throw std::runtime_error("checkpoint");
  config.rope = rope == 1;
  config.rope_theta = reader.f32();
  config.rms_eps = reader.f32();
  config.levels = reader.levels();
  Codec codec(ctx, config, 1);
  reader.into(codec.parameters());
  reader.done();
  codec.impl_->invalidate_cache();
  return codec;
}

}  // namespace ncm
