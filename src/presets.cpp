#include "ncm/presets.hpp"

#include "ncm/hierarchy.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ncm {
namespace {

bool apply_decay(const nn::NamedParam& param) {
  if (param.value == nullptr || param.value->rank() != 2) return false;
  if (param.name.find("norm") != std::string::npos) return false;
  if (param.name.find("ln") != std::string::npos) return false;
  if (param.name.find("codebook") != std::string::npos) return false;
  if (param.name.find("tok_emb") != std::string::npos) return false;
  if (param.name.find("pos_emb") != std::string::npos) return false;
  if (param.name.find("dec_pos") != std::string::npos) return false;
  if (param.name.find("query") != std::string::npos) return false;
  if (param.name.size() >= 5 && param.name.compare(param.name.size() - 5, 5, ".bias") == 0) return false;
  return true;
}

void check_block(int width, int heads, int d_ff, float dropout, bool rope, float rope_theta, float rms_eps) {
  if (width < 1) throw std::invalid_argument("d_model");
  if (heads < 1 || width % heads != 0) throw std::invalid_argument("num_heads");
  if (rope && ((width / heads) % 2) != 0) throw std::invalid_argument("num_heads");
  if (d_ff < 1) throw std::invalid_argument("d_ff");
  if (!(dropout >= 0.f) || !(dropout < 1.f) || !std::isfinite(dropout)) throw std::invalid_argument("dropout");
  if (!(rope_theta > 0.f) || !std::isfinite(rope_theta)) throw std::invalid_argument("rope_theta");
  if (!(rms_eps > 0.f) || !std::isfinite(rms_eps)) throw std::invalid_argument("rms_eps");
}

Spec make_spec(int vocab_size, int seq_len, int embed_dim, int codebook_size, std::vector<int> levels,
               int enc_layers, int dec_layers, int codec_heads, int codec_ff, int model_layers, int model_width,
               int model_heads, int model_ff, float model_dropout, float rope_theta, float corruption,
               float nested_dropout) {
  Spec spec;
  spec.codec.vocab_size = vocab_size;
  spec.codec.seq_len = seq_len;
  spec.codec.embed_dim = embed_dim;
  spec.codec.codebook_size = codebook_size;
  spec.codec.levels = levels;
  spec.codec.enc_layers = enc_layers;
  spec.codec.dec_layers = dec_layers;
  spec.codec.num_heads = codec_heads;
  spec.codec.d_ff = codec_ff;
  spec.codec.nested_dropout = nested_dropout;
  spec.codec.rope = true;
  spec.codec.rope_theta = rope_theta;
  spec.model.codebook_size = codebook_size;
  spec.model.seq_len = seq_len;
  spec.model.embed_dim = embed_dim;
  spec.model.levels = std::move(levels);
  spec.model.d_model = model_width;
  spec.model.num_layers = model_layers;
  spec.model.num_heads = model_heads;
  spec.model.d_ff = model_ff;
  spec.model.dropout = model_dropout;
  spec.model.rope_theta = rope_theta;
  spec.model.corruption = corruption;
  spec.model.alpha = 0.f;
  validate(spec.codec);
  validate(spec.model);
  require_pair(spec.codec, spec.model);
  return spec;
}

}  // namespace

void validate(const CodecConfig& config) {
  if (config.vocab_size < 2) throw std::invalid_argument("vocab_size");
  if (config.codebook_size < 2) throw std::invalid_argument("codebook_size");
  if (config.embed_dim < 1) throw std::invalid_argument("embed_dim");
  if (config.enc_layers < 0 || config.dec_layers < 0) throw std::invalid_argument("layers");
  validate_levels(config.levels, config.seq_len);
  check_block(config.embed_dim, config.num_heads, config.d_ff, config.dropout, config.rope, config.rope_theta,
              config.rms_eps);
  if (!(config.commitment_cost >= 0.f) || !std::isfinite(config.commitment_cost)) {
    throw std::invalid_argument("commitment_cost");
  }
  if (!(config.nested_dropout >= 0.f) || !(config.nested_dropout <= 1.f) || !std::isfinite(config.nested_dropout)) {
    throw std::invalid_argument("nested_dropout");
  }
}

void validate(const ModelConfig& config) {
  if (config.codebook_size < 2) throw std::invalid_argument("codebook_size");
  if (config.embed_dim < 1) throw std::invalid_argument("embed_dim");
  if (config.num_layers < 0) throw std::invalid_argument("num_layers");
  validate_levels(config.levels, config.seq_len);
  check_block(config.d_model, config.num_heads, config.d_ff, config.dropout, true, config.rope_theta, config.rms_eps);
  if (!(config.corruption >= 0.f) || !(config.corruption <= 1.f) || !std::isfinite(config.corruption)) {
    throw std::invalid_argument("corruption");
  }
  if (!std::isfinite(config.alpha)) throw std::invalid_argument("alpha");
  level_weights(config.levels, config.alpha);
}

void require_pair(const CodecConfig& codec, const ModelConfig& model) {
  if (codec.seq_len != model.seq_len || codec.embed_dim != model.embed_dim ||
      codec.codebook_size != model.codebook_size || codec.levels != model.levels) {
    throw std::invalid_argument("codec");
  }
}

namespace presets {

Spec tiny(int vocab_size) {
  return make_spec(vocab_size, 32, 64, 64, {4, 8, 16, 32}, 1, 1, 4, 128, 2, 64, 4, 128, 0.f, 10000.f, 0.1f, 0.5f);
}

Spec small(int vocab_size) {
  return make_spec(vocab_size, 128, 256, 512, {8, 16, 32, 48, 64, 96, 128}, 2, 2, 8, 512, 6, 256, 8, 512, 0.1f,
                   10000.f, 0.1f, 0.3f);
}

Spec medium(int vocab_size) {
  return make_spec(vocab_size, 512, 512, 2048, {8, 16, 32, 64, 128, 192, 256, 384, 512}, 3, 2, 8, 1024, 8, 512, 8,
                   1024, 0.1f, 10000.f, 0.1f, 0.3f);
}

Spec base(int vocab_size) {
  return make_spec(vocab_size, 1024, 384, 4096, {8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024}, 4, 2, 6, 1024,
                   12, 768, 12, 2048, 0.1f, 100000.f, 0.05f, 0.3f);
}

Spec named(const std::string& name, int vocab_size) {
  if (name == "tiny") return tiny(vocab_size);
  if (name == "small") return small(vocab_size);
  if (name == "medium") return medium(vocab_size);
  if (name == "base") return base(vocab_size);
  throw std::invalid_argument("preset");
}

}  // namespace presets

int64_t parameter_count(const std::vector<nn::NamedParam>& params) {
  int64_t count = 0;
  for (const nn::NamedParam& param : params) {
    if (param.value != nullptr) count += param.value->numel();
  }
  return count;
}

std::vector<nn::AdamWGroup> adamw_groups(const std::vector<nn::NamedParam>& params, float weight_decay) {
  if (!std::isfinite(weight_decay) || weight_decay < 0.f) throw std::invalid_argument("weight_decay");
  std::vector<nn::AdamWGroup> groups;
  for (const nn::NamedParam& param : params) {
    const float decay = apply_decay(param) ? weight_decay : 0.f;
    if (groups.empty() || groups.back().weight_decay != decay) {
      nn::AdamWGroup group;
      group.weight_decay = decay;
      groups.push_back(std::move(group));
    }
    groups.back().params.push_back(param);
  }
  return groups;
}

}  // namespace ncm
