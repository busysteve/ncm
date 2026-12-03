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
    nn::TransformerBlockSpec dec_spec = spec;
    dec_spec.use_rope = config.rope;
    dec = std::make_unique<Trunk>(*ctx, config.dec_layers, dec_spec, config.vocab_size, rng);
    books.reserve(config.levels.size());
    for (size_t level = 0; level < config.levels.size(); ++level) {
      books.push_back(std::make_unique<nn::Embedding>(*ctx, config.codebook_size, dim, rng));
      nn::normal_(*books.back()->parameters()[0].value, 0.f, 1.f, rng);
      (void)level;
    }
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
    const std::vector<nn::NamedParam> dec_params = dec->parameters("dec.");
    out.insert(out.end(), dec_params.begin(), dec_params.end());
    return out;
  }

  void zero_grad() {
    tok->zero_grad();
    pos->zero_grad();
    enc->zero_grad();
    dec->zero_grad();
    for (const std::unique_ptr<nn::Embedding>& book : books) book->zero_grad();
  }

  void train(bool on) {
    enc->train(on);
    dec->train(on);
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
  // tape gathers through the embedding so backward has a forward to pair with.
  void quantize(const std::vector<float>& z, int batch, int cutoff, bool tape, std::vector<float>& z_hat,
                std::vector<std::vector<int64_t>>& codes) {
    const int seq = config.seq_len;
    const int dim = config.embed_dim;
    const int vocab = config.codebook_size;
    z_hat.assign(z.size(), 0.f);
    codes.assign(static_cast<size_t>(cutoff), {});
    std::vector<float> residual = z;
    for (int level = 0; level < cutoff; ++level) {
      const int ell = config.levels[static_cast<size_t>(level)];
      const std::vector<float> table = books[static_cast<size_t>(level)]->parameters()[0].value->to_host();
      std::vector<float> norm2(static_cast<size_t>(vocab));
      codebook_norm2(table.data(), vocab, dim, norm2.data());
      std::vector<float> down(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
      downsample(residual.data(), batch, seq, dim, ell, down.data());
      std::vector<int64_t> ids(static_cast<size_t>(batch) * static_cast<size_t>(ell));
      nearest_codes(down.data(), table.data(), norm2.data(), batch * ell, vocab, dim, ids.data());
      std::vector<float> gathered(ids.size() * static_cast<size_t>(dim));
      if (tape) {
        nn::IndexTensor index(*ctx, {batch, ell});
        upload_ids(index, ids);
        gathered = books[static_cast<size_t>(level)]->forward_indices(index).to_host();
      } else {
        gather_rows(table.data(), ids.data(), batch * ell, vocab, dim, gathered.data());
      }
      std::vector<float> up(z.size());
      upsample(gathered.data(), batch, ell, dim, seq, up.data());
      const int n = static_cast<int>(z_hat.size());
      parallel_for(n, 1, [&](int i) {
        const size_t k = static_cast<size_t>(i);
        z_hat[k] += up[k];
        residual[k] = z[k] - z_hat[k];
      });
      codes[static_cast<size_t>(level)] = std::move(ids);
    }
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
    const std::vector<float> z = encode_z(tokens);
    const int batch = tokens.shape()[0];
    const int cutoff = sample_cutoff(rng);
    std::vector<float> z_hat;
    std::vector<std::vector<int64_t>> codes;
    quantize(z, batch, cutoff, backward, z_hat, codes);
    nn::Tensor& input = hold(decoded, *ctx, {batch, config.seq_len, config.embed_dim});
    upload(input, z_hat);
    const nn::Tensor& logits = dec->forward(input);
    nn::LossResult loss = nn::sequence_cross_entropy(*ctx, logits, tokens, -100);
    CodecStep result;
    result.recon = loss.loss;
    result.cutoff = cutoff;
    double sse = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
      const double diff = static_cast<double>(z[i]) - z_hat[i];
      sse += diff * diff;
    }
    const float mse = static_cast<float>(sse / static_cast<double>(z.size()));
    result.vq = (config.commitment_cost + 1.f) * mse;
    result.loss = result.recon + result.vq;
    if (!backward) return result;

    loss.grad_logits.scale(grad_scale);
    const std::vector<float> grad_hat = dec->backward(loss.grad_logits).to_host();
    if (grad_hat.size() != z.size()) throw nn::Error("latent");
    const float inv2 = grad_scale * 2.f / static_cast<float>(z.size());
    std::vector<float> grad_z(z.size());
    std::vector<float> grad_code(z.size());
    const int n = static_cast<int>(z.size());
    const float commit = config.commitment_cost;
    parallel_for(n, 1, [&](int i) {
      const size_t k = static_cast<size_t>(i);
      const float diff = z[k] - z_hat[k];
      grad_z[k] = grad_hat[k] + commit * inv2 * diff;
      grad_code[k] = grad_hat[k] + inv2 * (z_hat[k] - z[k]);
    });
    const int dim = config.embed_dim;
    for (int level = cutoff - 1; level >= 0; --level) {
      const int ell = config.levels[static_cast<size_t>(level)];
      std::vector<float> rows(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
      upsample_adjoint(grad_code.data(), batch, config.seq_len, dim, ell, rows.data());
      nn::Tensor slot(*ctx, {batch, ell, dim});
      upload(slot, rows);
      books[static_cast<size_t>(level)]->backward(slot);
    }
    nn::Tensor grad_in(*ctx, {batch, config.seq_len, dim});
    upload(grad_in, grad_z);
    const std::vector<float> grad_sum = enc->backward(grad_in).to_host();
    nn::Tensor grad_emb(*ctx, {batch, config.seq_len, dim});
    upload(grad_emb, grad_sum);
    tok->backward(grad_emb);
    pos->backward(grad_emb);
    ctx->synchronize();
    return result;
  }

  std::vector<int64_t> decode(const std::vector<float>& z_hat, int batch) {
    const int64_t need = checked_count(batch, config.seq_len, config.embed_dim);
    if (static_cast<int64_t>(z_hat.size()) != need) throw std::invalid_argument("latent");
    nn::Tensor& input = hold(decoded, *ctx, {batch, config.seq_len, config.embed_dim});
    upload(input, z_hat);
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
    const std::vector<float> table = books[static_cast<size_t>(level)]->parameters()[0].value->to_host();
    std::vector<float> gathered(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
    gather_rows(table.data(), ids, batch * ell, config.codebook_size, dim, gathered.data());
    std::vector<float> up(z_hat.size());
    upsample(gathered.data(), batch, ell, dim, config.seq_len, up.data());
    const int n = static_cast<int>(z_hat.size());
    parallel_for(n, 1, [&](int i) { z_hat[static_cast<size_t>(i)] += up[static_cast<size_t>(i)]; });
  }

  nn::Context* ctx = nullptr;
  CodecConfig config;
  std::unique_ptr<nn::Embedding> tok;
  std::unique_ptr<nn::Embedding> pos;
  std::unique_ptr<Trunk> enc;
  std::unique_ptr<Trunk> dec;
  std::vector<std::unique_ptr<nn::Embedding>> books;
  std::optional<nn::IndexTensor> pos_ids;
  std::optional<nn::Tensor> embedded;
  std::optional<nn::Tensor> decoded;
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
  impl_->quantize(z, tokens.shape()[0], static_cast<int>(impl_->config.levels.size()), false, z_hat, codes);
  return codes;
}

std::vector<int64_t> Codec::decode(const std::vector<float>& z_hat, int batch) {
  return impl_->decode(z_hat, batch);
}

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
  return codec;
}

}  // namespace ncm
