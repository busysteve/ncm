#include "ncm/data.hpp"
#include "ncm/dialogue.hpp"
#include "ncm/generate.hpp"
#include "ncm/hierarchy.hpp"
#include "ncm/presets.hpp"
#include "ncm/train.hpp"

#include "nn/context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)

template <typename F>
void check_invalid(F&& call, const char* message) {
  try {
    call();
  } catch (const std::invalid_argument& error) {
    CHECK(std::strcmp(error.what(), message) == 0);
    return;
  }
  CHECK(false);
}

template <typename F>
void check_runtime(F&& call, const char* message) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    CHECK(std::strcmp(error.what(), message) == 0);
    return;
  }
  CHECK(false);
}

bool same_bits(const std::vector<float>& left, const std::vector<float>& right) {
  if (left.size() != right.size()) return false;
  if (left.empty()) return true;
  return std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0;
}

std::vector<std::vector<float>> take_params(const std::vector<nn::NamedParam>& params) {
  std::vector<std::vector<float>> out;
  out.reserve(params.size());
  for (const nn::NamedParam& param : params) {
    CHECK(param.value != nullptr);
    out.push_back(param.value->to_host());
  }
  return out;
}

bool params_equal(const std::vector<std::vector<float>>& before, const std::vector<nn::NamedParam>& after) {
  if (before.size() != after.size()) return false;
  for (size_t i = 0; i < before.size(); ++i) {
    if (after[i].value == nullptr || !same_bits(before[i], after[i].value->to_host())) return false;
  }
  return true;
}

bool params_changed(const std::vector<std::vector<float>>& before, const std::vector<nn::NamedParam>& after) {
  return !params_equal(before, after);
}

ncm::CodecConfig valid_codec() {
  ncm::CodecConfig config;
  config.vocab_size = 32;
  config.seq_len = 8;
  config.embed_dim = 16;
  config.codebook_size = 8;
  config.levels = {2, 4, 8};
  config.enc_layers = 1;
  config.dec_layers = 1;
  config.num_heads = 2;
  config.d_ff = 32;
  config.nested_dropout = 0.f;
  return config;
}

ncm::ModelConfig valid_model() {
  ncm::ModelConfig config;
  config.codebook_size = 8;
  config.seq_len = 8;
  config.embed_dim = 16;
  config.levels = {2, 4, 8};
  config.d_model = 16;
  config.num_layers = 1;
  config.num_heads = 2;
  config.d_ff = 32;
  config.corruption = 0.f;
  config.alpha = 0.f;
  return config;
}

nn::IndexTensor make_tokens(nn::Context& ctx, int batch, int seq, int vocab) {
  nn::IndexTensor tokens(ctx, {batch, seq});
  std::vector<int64_t> host(static_cast<size_t>(batch) * static_cast<size_t>(seq));
  for (int i = 0; i < batch * seq; ++i) host[static_cast<size_t>(i)] = i % vocab;
  tokens.copy_from_host(host.data(), static_cast<int64_t>(host.size()));
  ctx.synchronize();
  return tokens;
}

void check_partition(int seq, int ell) {
  std::vector<int> seen(static_cast<size_t>(seq), -1);
  for (int code = 0; code < ell; ++code) {
    int begin = 0;
    int end = 0;
    ncm::token_span(code, seq, ell, begin, end);
    CHECK(end > begin);
    CHECK(begin >= 0 && end <= seq);
    for (int token = begin; token < end; ++token) {
      CHECK(seen[static_cast<size_t>(token)] == -1);
      CHECK(ncm::code_at(token, seq, ell) == code);
      seen[static_cast<size_t>(token)] = code;
    }
  }
  for (int token = 0; token < seq; ++token) CHECK(seen[static_cast<size_t>(token)] >= 0);
}

void check_adjoint(int batch, int seq, int ell, int dim) {
  std::mt19937 rng(1);
  std::uniform_int_distribution<int> bits(-3, 3);
  std::vector<float> codes(static_cast<size_t>(batch) * static_cast<size_t>(ell) * static_cast<size_t>(dim));
  std::vector<float> grad(static_cast<size_t>(batch) * static_cast<size_t>(seq) * static_cast<size_t>(dim));
  for (float& value : codes) value = static_cast<float>(bits(rng));
  for (float& value : grad) value = static_cast<float>(bits(rng));
  std::vector<float> up(grad.size());
  std::vector<float> adj(codes.size());
  ncm::upsample(codes.data(), batch, ell, dim, seq, up.data());
  ncm::upsample_adjoint(grad.data(), batch, seq, dim, ell, adj.data());
  double left = 0.0;
  double right = 0.0;
  for (size_t i = 0; i < up.size(); ++i) left += static_cast<double>(up[i]) * grad[i];
  for (size_t i = 0; i < codes.size(); ++i) right += static_cast<double>(codes[i]) * adj[i];
  CHECK(left == right);
  std::vector<float> back(codes.size());
  ncm::downsample(up.data(), batch, seq, dim, ell, back.data());
  CHECK(same_bits(back, codes));
}

void test_hierarchy() {
  check_partition(8, 1);
  check_partition(8, 3);
  check_partition(8, 8);
  check_partition(7, 5);
  check_partition(32, 4);
  check_partition(1024, 768);
  check_adjoint(1, 8, 3, 2);
  check_adjoint(2, 8, 4, 4);
  check_adjoint(2, 32, 8, 3);

  const std::vector<int> levels = {2, 4, 8};
  const std::vector<float> equal_code = ncm::level_weights(levels, 0.f);
  const std::vector<float> equal_level = ncm::level_weights(levels, 1.f);
  CHECK(equal_code.size() == 3 && equal_level.size() == 3);
  double code_mass = 0.0;
  double level_mass = 0.0;
  for (size_t i = 0; i < levels.size(); ++i) {
    CHECK(std::fabs(equal_code[i] - equal_code[0]) < 1e-6f);
    code_mass += static_cast<double>(equal_code[i]) * levels[i];
    level_mass += static_cast<double>(equal_level[i]) * levels[i];
    CHECK(std::fabs(equal_level[i] * static_cast<float>(levels[i]) - (1.f / 3.f)) < 1e-6f);
  }
  CHECK(std::fabs(code_mass - 1.0) < 1e-5);
  CHECK(std::fabs(level_mass - 1.0) < 1e-5);

  std::vector<float> row = {1.f, 0.f};
  check_invalid([&] { ncm::gather_rows(row.data(), std::vector<int64_t>{-1}.data(), 1, 1, 2, row.data()); }, "code");

  // Large enough that the host pool runs. Results match a forward scan.
  check_adjoint(4, 256, 64, 64);
  std::mt19937 values(1);
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  constexpr int kDim = 64;
  constexpr int kVocab = 2048;
  std::vector<float> table(static_cast<size_t>(kVocab) * kDim);
  for (float& value : table) value = unit(values);
  std::copy(table.begin(), table.begin() + kDim, table.begin() + static_cast<std::ptrdiff_t>(40) * kDim);
  std::vector<float> norm2(static_cast<size_t>(kVocab));
  ncm::codebook_norm2(table.data(), kVocab, kDim, norm2.data());
  for (int v = 0; v < kVocab; ++v) {
    double sum = 0.0;
    const float* line = table.data() + static_cast<int64_t>(v) * kDim;
    for (int d = 0; d < kDim; ++d) sum += static_cast<double>(line[d]) * line[d];
    CHECK(norm2[static_cast<size_t>(v)] == static_cast<float>(sum));
  }
  constexpr int kRows = 128;
  std::vector<float> queries(static_cast<size_t>(kRows) * kDim);
  for (float& value : queries) value = unit(values);
  std::vector<int64_t> ids(static_cast<size_t>(kRows));
  ncm::nearest_codes(queries.data(), table.data(), norm2.data(), kRows, kVocab, kDim, ids.data());
  for (int r = 0; r < kRows; ++r) {
    const int expect = ncm::nearest_code(queries.data() + static_cast<int64_t>(r) * kDim, table.data(), norm2.data(),
                                         kVocab, kDim);
    CHECK(ids[static_cast<size_t>(r)] == expect);
  }
  constexpr int kWide = 4096;
  std::vector<float> wide(static_cast<size_t>(kWide) * kDim);
  for (float& value : wide) value = unit(values);
  std::copy(wide.begin(), wide.begin() + kDim, wide.begin() + static_cast<std::ptrdiff_t>(1000) * kDim);
  std::vector<float> wide_norm(static_cast<size_t>(kWide));
  ncm::codebook_norm2(wide.data(), kWide, kDim, wide_norm.data());
  std::vector<float> few(static_cast<size_t>(2) * kDim);
  for (float& value : few) value = unit(values);
  std::vector<int64_t> few_ids(2);
  ncm::nearest_codes(few.data(), wide.data(), wide_norm.data(), 2, kWide, kDim, few_ids.data());
  for (int r = 0; r < 2; ++r) {
    const int expect =
        ncm::nearest_code(few.data() + static_cast<int64_t>(r) * kDim, wide.data(), wide_norm.data(), kWide, kDim);
    CHECK(few_ids[static_cast<size_t>(r)] == expect);
  }
  constexpr int kGather = 4096;
  std::vector<int64_t> gather_ids(static_cast<size_t>(kGather));
  for (int i = 0; i < kGather; ++i) gather_ids[static_cast<size_t>(i)] = (i * 17) % kVocab;
  std::vector<float> gathered(static_cast<size_t>(kGather) * kDim);
  ncm::gather_rows(table.data(), gather_ids.data(), kGather, kVocab, kDim, gathered.data());
  for (int i = 0; i < kGather; ++i) {
    const float* src = table.data() + gather_ids[static_cast<size_t>(i)] * kDim;
    CHECK(std::memcmp(gathered.data() + static_cast<int64_t>(i) * kDim, src, sizeof(float) * static_cast<size_t>(kDim)) ==
          0);
  }

  // Concurrent callers entering parallel_for simultaneously must not race or deadlock.
  std::vector<std::thread> callers;
  std::vector<std::vector<int64_t>> thread_ids(4, std::vector<int64_t>(static_cast<size_t>(kRows)));
  for (size_t t = 0; t < thread_ids.size(); ++t) {
    callers.emplace_back([&, t] {
      ncm::nearest_codes(queries.data(), table.data(), norm2.data(), kRows, kVocab, kDim, thread_ids[t].data());
    });
  }
  for (std::thread& th : callers) th.join();
  for (size_t t = 0; t < thread_ids.size(); ++t) {
    CHECK(thread_ids[t] == ids);
  }
}

void test_dialogue() {
  const ncm::Dialogue turns = ncm::parse_dialogue(
      R"([{"user":"What is the harbor bell for?","assistant":"It marks the hour."},{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Who rings it?"},{"role":"assistant","content":"The keeper."}]}])");
  CHECK(turns.turns.size() == 2);
  CHECK(turns.turns[0].user == "What is the harbor bell for?");
  CHECK(turns.turns[1].assistant == "The keeper.");
  CHECK(ncm::dialogue_text(turns) ==
        "User: What is the harbor bell for?\n"
        "Assistant: It marks the hour.\n"
        "User: Who rings it?\n"
        "Assistant: The keeper.\n");

  const ncm::Dialogue share = ncm::parse_dialogue(
      R"({"conversations":[{"from":"human","value":"Hi"},{"from":"gpt","value":"Hello"}]})");
  CHECK(share.turns.size() == 1 && share.turns[0].assistant == "Hello");

  const ncm::Dialogue mixed = ncm::parse_dialogue(
      "{\"text\":\"The morning after\"}\n{\"user\":\"A\",\"assistant\":\"B\"}");
  CHECK(mixed.prose == "The morning after");
  CHECK(mixed.turns.size() == 1);
  CHECK(ncm::dialogue_text(mixed) == "The morning after\nUser: A\nAssistant: B\n");

  const ncm::Dialogue wrapped = ncm::parse_dialogue(R"({"exchanges":[{"user":"A","assistant":"B"}]})");
  CHECK(wrapped.turns.size() == 1 && wrapped.turns[0].user == "A");
  const ncm::Dialogue data = ncm::parse_dialogue(R"({"data":[{"user":"A","assistant":"B"}]})");
  CHECK(data.turns.size() == 1);

  const ncm::Dialogue escaped = ncm::parse_dialogue(R"({"user":"caf\u00e9","assistant":"ok"})");
  CHECK(escaped.turns[0].user == "caf\xC3\xA9");
  const ncm::Dialogue newline = ncm::parse_dialogue(R"({"user":"a\nb","assistant":"c"})");
  CHECK(newline.turns[0].user == "a\nb");

  check_invalid([] { ncm::parse_dialogue(""); }, "json");
  check_invalid([] { ncm::parse_dialogue("{"); }, "json");
  check_invalid([] { ncm::parse_dialogue("[]"); }, "json");
  check_invalid([] { ncm::parse_dialogue(R"({"user":"A"})"); }, "json");
  check_invalid([] { ncm::parse_dialogue(R"({"messages":[{"role":"system","content":"x"}]})"); }, "json");
  check_invalid([] { ncm::dialogue_text(ncm::Dialogue{}); }, "text");

  const std::filesystem::path path = std::filesystem::temp_directory_path() / "ncm-dialogue.json";
  {
    std::ofstream out(path, std::ios::binary);
    CHECK(static_cast<bool>(out));
    out << R"({"user":"A","assistant":"B"})";
  }
  const ncm::Dialogue loaded = ncm::load_dialogue(path);
  CHECK(loaded.turns.size() == 1 && loaded.turns[0].assistant == "B");
  std::filesystem::remove(path);
  check_invalid([&] { ncm::load_dialogue(path); }, "json");

  CHECK(ncm::presets::named("tiny").codec.seq_len == 32);
  CHECK(ncm::presets::named("small").model.num_layers == 6);
  CHECK(ncm::presets::named("medium").codec.seq_len == 512);
  CHECK(ncm::presets::named("base").codec.seq_len == 1024);
  check_invalid([] { ncm::presets::named("chat"); }, "preset");

  CHECK(ncm::reply_room(32) == 8);
  CHECK(ncm::reply_room(128) == 32);
  CHECK(ncm::reply_room(512) == 128);
  CHECK(ncm::reply_room(1024) == 256);
  CHECK(ncm::reply_room(8) == 2);
  check_invalid([] { ncm::reply_room(1); }, "seq_len");
  CHECK(ncm::continuation("PROMPT hello\nUser: next", 6, false) == " hello");
  const std::string with_nul("ab\0cd", 5);
  CHECK(ncm::continuation(with_nul, 1, true) == "b");
  CHECK(ncm::continuation("ab\nUser: c", 1, true) == "b\nUser: c");
  CHECK(ncm::continuation("ab\n", 1, true) == "b");
  check_invalid([] { ncm::continuation("ab", 3, true); }, "seq_len");

  const std::string chatml =
      "<|im_start|>user\n"
      "Who rings the bell?<|im_end|>\n"
      "<|im_start|>assistant\n"
      "The keeper rings it.<|im_end|>\n"
      "\n"
      "<|im_start|>user\n"
      "Tell me about keeper.<|im_end|>\n"
      "<|im_start|>assistant\n"
      "The keeper rings it.<|im_end|>\n";
  const ncm::ChatMLCorpus corpus = ncm::parse_chatml(chatml);
  CHECK(corpus.documents.size() == 2);
  CHECK(corpus.turns == 2);
  CHECK(corpus.first_user == "Who rings the bell?");
  CHECK(corpus.text == chatml);
  CHECK(ncm::chatml_prompt("Who?") == "<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\n");
  CHECK(ncm::chatml_continuation("PROMPTThe keeper.<|im_end|>\n<|im_start|>user", 6) == "The keeper.");
  CHECK(ncm::chatml_continuation("PROMPThi\n<|im_start|>user", 6) == "hi");
  std::string with_chatml_nul("ab");
  with_chatml_nul.push_back('\0');
  with_chatml_nul += "<|im_end|>";
  CHECK(ncm::chatml_continuation(with_chatml_nul, 1) == "b");
  check_invalid([] { ncm::parse_chatml("hello"); }, "chatml");
  check_invalid([] { ncm::parse_chatml("<|im_start|>assistant\nHi.<|im_end|>\n"); }, "chatml");
  check_invalid([] { ncm::parse_chatml("<|im_start|>user\nHi\n<|im_start|>assistant\nBye<|im_end|>\n"); }, "chatml");
  const std::string multi_para =
      "\xEF\xBB\xBF<|im_start|>user\nQuestion?<|im_end|>\n"
      "<|im_start|>assistant\nFirst paragraph.\n\nSecond paragraph.<|im_end|>\n\n"
      "<|im_start|>user\nNext?<|im_end|>\n"
      "<|im_start|>assistant\nAnswer.<|im_end|>\n";
  const ncm::ChatMLCorpus mp = ncm::parse_chatml(multi_para);
  CHECK(mp.documents.size() == 2 && mp.turns == 2);
  CHECK(mp.documents[0].turns[1].content == "First paragraph.\n\nSecond paragraph.");
  check_invalid([] { ncm::chatml_prompt(""); }, "chatml");
  check_invalid([] { ncm::chatml_continuation("ab", 3); }, "seq_len");
  const std::filesystem::path chatml_path = std::filesystem::temp_directory_path() / "ncm-chatml.txt";
  {
    std::ofstream out(chatml_path, std::ios::binary);
    CHECK(static_cast<bool>(out));
    out << chatml;
  }
  const ncm::ChatMLCorpus loaded_chatml = ncm::load_chatml(chatml_path);
  CHECK(loaded_chatml.turns == 2 && loaded_chatml.first_user == "Who rings the bell?");
  std::filesystem::remove(chatml_path);
  check_invalid([&] { ncm::load_chatml(chatml_path); }, "chatml");
}

void test_mbr() {
  CHECK(ncm::chrf("", "") == 1.f);
  CHECK(ncm::chrf("", "a") == 0.f);
  CHECK(ncm::chrf("a", "") == 0.f);
  CHECK(std::fabs(ncm::chrf("abcdef", "abcdef") - 1.f) < 1e-6f);
  CHECK(std::fabs(ncm::chrf("aa", "aa") - 1.f) < 1e-6f);
  CHECK(ncm::chrf("abcdef", "uvwxyz") == 0.f);
  CHECK(std::fabs(ncm::chrf("abcdef", "abc") - (115.f / 304.f)) < 1e-5f);
  CHECK(std::fabs(ncm::chrf("abc", "abcdef") - (115.f / 526.f)) < 1e-5f);

  CHECK(ncm::mbr_select({"only"}) == 0);
  CHECK(ncm::mbr_select({"abcdef", "abcdef"}) == 0);
  CHECK(ncm::mbr_select({"zzzzzz", "abcdef", "abcdef"}) == 1);
  CHECK(ncm::mbr_select({"abcdef", "zzzzzz", "abcdef"}) == 0);
  CHECK(ncm::mbr_select({"abc", "abcdef", "abcdef"}) == 1);
  CHECK(ncm::mbr_select({"", "", "yes", "yes", "yes"}) == 2);
  check_invalid([] { ncm::mbr_select({}); }, "candidates");
}

void test_validate() {
  check_invalid([] { ncm::presets::tiny(1); }, "vocab_size");
  const ncm::Spec tiny = ncm::presets::tiny();
  CHECK(tiny.codec.seq_len == 32);
  CHECK(tiny.codec.embed_dim == 64);
  CHECK(tiny.codec.codebook_size == 64);
  CHECK(tiny.codec.levels == std::vector<int>({4, 8, 16, 32}));
  CHECK(tiny.codec.enc_layers == 1 && tiny.codec.dec_layers == 1);
  CHECK(tiny.codec.nested_dropout == 0.5f);
  CHECK(tiny.model.d_model == 64 && tiny.model.num_layers == 2 && tiny.model.corruption == 0.1f);
  const ncm::Spec small = ncm::presets::small();
  CHECK(small.codec.seq_len == 128 && small.model.num_layers == 6 && small.codec.nested_dropout == 0.3f);
  const ncm::Spec medium = ncm::presets::medium();
  CHECK(medium.codec.seq_len == 512 && medium.codec.embed_dim == 512 && medium.codec.codebook_size == 2048);
  CHECK(medium.codec.levels == std::vector<int>({8, 16, 32, 64, 128, 192, 256, 384, 512}));
  CHECK(medium.codec.enc_layers == 3 && medium.codec.dec_layers == 2 && medium.codec.num_heads == 8);
  CHECK(medium.codec.d_ff == 1024 && medium.codec.nested_dropout == 0.3f);
  CHECK(medium.model.d_model == 512 && medium.model.num_layers == 8 && medium.model.num_heads == 8);
  CHECK(medium.model.d_ff == 1024 && medium.model.dropout == 0.1f && medium.model.corruption == 0.1f);
  CHECK(medium.model.rope_theta == 10000.f);
  const ncm::Spec base = ncm::presets::base();
  CHECK(base.codec.seq_len == 1024 && base.codec.embed_dim == 384 && base.model.d_model == 768);
  CHECK(base.model.num_layers == 12 && base.model.corruption == 0.05f && base.model.rope_theta == 100000.f);

  ncm::CodecConfig codec = valid_codec();
  ncm::validate(codec);
  codec.vocab_size = 1;
  check_invalid([&] { ncm::validate(codec); }, "vocab_size");
  codec = valid_codec();
  codec.seq_len = 0;
  check_invalid([&] { ncm::validate(codec); }, "seq_len");
  codec = valid_codec();
  codec.embed_dim = 0;
  check_invalid([&] { ncm::validate(codec); }, "embed_dim");
  codec = valid_codec();
  codec.codebook_size = 1;
  check_invalid([&] { ncm::validate(codec); }, "codebook_size");
  codec = valid_codec();
  codec.levels = {2, 4};
  check_invalid([&] { ncm::validate(codec); }, "levels");
  codec = valid_codec();
  codec.num_heads = 16;
  check_invalid([&] { ncm::validate(codec); }, "num_heads");
  codec = valid_codec();
  codec.d_ff = 0;
  check_invalid([&] { ncm::validate(codec); }, "d_ff");
  codec = valid_codec();
  codec.dropout = 1.f;
  check_invalid([&] { ncm::validate(codec); }, "dropout");
  codec = valid_codec();
  codec.commitment_cost = -1.f;
  check_invalid([&] { ncm::validate(codec); }, "commitment_cost");
  codec = valid_codec();
  codec.nested_dropout = 1.1f;
  check_invalid([&] { ncm::validate(codec); }, "nested_dropout");
  codec = valid_codec();
  codec.rope_theta = 0.f;
  check_invalid([&] { ncm::validate(codec); }, "rope_theta");
  codec = valid_codec();
  codec.rms_eps = 0.f;
  check_invalid([&] { ncm::validate(codec); }, "rms_eps");
  codec = valid_codec();
  codec.enc_layers = -1;
  check_invalid([&] { ncm::validate(codec); }, "layers");

  ncm::ModelConfig model = valid_model();
  ncm::validate(model);
  ncm::require_pair(valid_codec(), model);
  model.d_model = 0;
  check_invalid([&] { ncm::validate(model); }, "d_model");
  model = valid_model();
  model.num_layers = -1;
  check_invalid([&] { ncm::validate(model); }, "num_layers");
  model = valid_model();
  model.corruption = 1.1f;
  check_invalid([&] { ncm::validate(model); }, "corruption");
  model = valid_model();
  model.alpha = std::numeric_limits<float>::infinity();
  check_invalid([&] { ncm::validate(model); }, "alpha");
  model = valid_model();
  model.seq_len = 4;
  check_invalid([&] { ncm::require_pair(valid_codec(), model); }, "codec");
  check_invalid([] { ncm::adamw_groups({}, -1.f); }, "weight_decay");

  ncm::TrainConfig train;
  train.learning_rate = 3e-4f;
  train.min_lr = 3e-5f;
  train.max_steps = 100;
  train.warmup_steps = 10;
  CHECK(ncm::learning_rate_at(train, 10) == train.learning_rate);
  CHECK(ncm::learning_rate_at(train, 100) == train.min_lr);
  CHECK(ncm::learning_rate_at(train, 0) == 0.f);
  CHECK(ncm::learning_rate_at(train, 200) == train.min_lr);
  ncm::TrainConfig one_step = train;
  one_step.warmup_steps = 0;
  one_step.max_steps = 1;
  CHECK(ncm::learning_rate_at(one_step, 1) == one_step.learning_rate);

  ncm::TrainConfig bad_train = train;
  bad_train.steps_per_epoch = -1;
  check_invalid([&] { ncm::validate(bad_train); }, "steps_per_epoch");

  CHECK(ncm::steps_per_epoch(128, 4, 1, 32) == 1);
  CHECK(ncm::steps_per_epoch(129, 4, 1, 32) == 2);
  CHECK(ncm::steps_per_epoch(1024, 4, 2, 32) == 4);
  CHECK(ncm::steps_per_epoch(1025, 4, 2, 32) == 5);
  check_invalid([] { ncm::steps_per_epoch(0, 4, 1, 32); }, "text");
  check_invalid([] { ncm::steps_per_epoch(128, 0, 1, 32); }, "batch_size");
  check_invalid([] { ncm::steps_per_epoch(128, 4, 0, 32); }, "grad_accum_steps");
  check_invalid([] { ncm::steps_per_epoch(128, 4, 1, 0); }, "seq_len");

  CHECK(ncm::epoch_at(0, 10) == 1);
  CHECK(ncm::epoch_at(1, 10) == 1);
  CHECK(ncm::epoch_at(10, 10) == 1);
  CHECK(ncm::epoch_at(11, 10) == 2);
  CHECK(ncm::epoch_at(20, 10) == 2);
  CHECK(ncm::epoch_at(21, 10) == 3);
  check_invalid([] { ncm::epoch_at(1, 0); }, "steps_per_epoch");

  // Constant after warmup through epochs 1..4 (steps 1..80), then linear anneal over epoch 5 (81..100).
  ncm::TrainConfig anneal;
  anneal.learning_rate = 1e-3f;
  anneal.min_lr = 1e-4f;
  anneal.lr_schedule = ncm::LrSchedule::ConstantAnneal;
  anneal.warmup_steps = 10;
  anneal.steps_per_epoch = 20;
  anneal.max_steps = 100;
  ncm::validate(anneal);
  CHECK(ncm::learning_rate_at(anneal, 0) == 0.f);
  CHECK(ncm::learning_rate_at(anneal, 5) == anneal.learning_rate * 0.5f);
  CHECK(ncm::learning_rate_at(anneal, 10) == anneal.learning_rate);
  CHECK(ncm::learning_rate_at(anneal, 40) == anneal.learning_rate);
  CHECK(ncm::learning_rate_at(anneal, 80) == anneal.learning_rate);
  CHECK(ncm::learning_rate_at(anneal, 81) < anneal.learning_rate);
  CHECK(ncm::learning_rate_at(anneal, 81) > anneal.min_lr);
  const float anneal_mid = ncm::learning_rate_at(anneal, 90);
  CHECK(std::fabs(anneal_mid - 0.5f * (anneal.learning_rate + anneal.min_lr)) < 1e-7f);
  CHECK(ncm::learning_rate_at(anneal, 100) == anneal.min_lr);
  CHECK(ncm::learning_rate_at(anneal, 120) == anneal.min_lr);

  // Single epoch with warmup: warmup 1..10, linear anneal 11..50.
  ncm::TrainConfig single_epoch = anneal;
  single_epoch.warmup_steps = 10;
  single_epoch.steps_per_epoch = 50;
  single_epoch.max_steps = 50;
  CHECK(ncm::learning_rate_at(single_epoch, 10) == single_epoch.learning_rate);
  const float single_mid = ncm::learning_rate_at(single_epoch, 30);
  CHECK(std::fabs(single_mid - 0.5f * (single_epoch.learning_rate + single_epoch.min_lr)) < 1e-7f);
  CHECK(ncm::learning_rate_at(single_epoch, 50) == single_epoch.min_lr);

  // Warmup extending into the last epoch: warmup 1..30, linear anneal 31..40.
  ncm::TrainConfig long_warmup = anneal;
  long_warmup.warmup_steps = 30;
  long_warmup.steps_per_epoch = 20;
  long_warmup.max_steps = 40;
  CHECK(ncm::learning_rate_at(long_warmup, 30) == long_warmup.learning_rate);
  const float long_mid = ncm::learning_rate_at(long_warmup, 35);
  CHECK(std::fabs(long_mid - 0.5f * (long_warmup.learning_rate + long_warmup.min_lr)) < 1e-7f);
  CHECK(ncm::learning_rate_at(long_warmup, 40) == long_warmup.min_lr);

  ncm::TrainConfig anneal_one = one_step;
  anneal_one.lr_schedule = ncm::LrSchedule::ConstantAnneal;
  anneal_one.steps_per_epoch = 1;
  CHECK(ncm::learning_rate_at(anneal_one, 1) == anneal_one.learning_rate);

  CHECK(ncm::bytes_from_ids({65, 66}) == "AB");
  check_invalid([] { ncm::bytes_from_ids({256}); }, "byte");
  check_invalid([] { ncm::bytes_from_ids({-1}); }, "byte");
  check_invalid([] { ncm::Corpus(""); }, "text");
}

void test_modules(nn::Context& ctx) {
  ncm::Corpus corpus("ab");
  std::mt19937 data_rng(1);
  nn::IndexTensor batch = corpus.batch(ctx, 2, 4, data_rng);
  CHECK(batch.shape().size() == 2 && batch.shape()[0] == 2 && batch.shape()[1] == 4);
  for (int64_t id : batch.to_host()) CHECK(id == 'a' || id == 'b');

  ncm::Codec first(ctx, valid_codec(), 7);
  ncm::Codec second(ctx, valid_codec(), 7);
  ncm::Codec other(ctx, valid_codec(), 8);
  const std::vector<std::vector<float>> first_params = take_params(first.parameters());
  CHECK(params_equal(first_params, second.parameters()));
  CHECK(params_changed(first_params, other.parameters()));

  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ncm-tests";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path codec_path = dir / "codec.bin";
  first.save(codec_path);
  ncm::Codec loaded = ncm::Codec::load(ctx, codec_path);
  CHECK(params_equal(first_params, loaded.parameters()));
  check_runtime([&] { ncm::ConceptModel::load(ctx, codec_path); }, "checkpoint");

  nn::IndexTensor tokens = make_tokens(ctx, 2, 8, 32);
  const std::vector<std::vector<int64_t>> codes = first.encode(tokens);
  CHECK(codes.size() == 3);
  CHECK(codes[0].size() == 4 && codes[1].size() == 8 && codes[2].size() == 16);
  for (const std::vector<int64_t>& level : codes) {
    for (int64_t id : level) CHECK(id >= 0 && id < 8);
  }

  std::mt19937 rng(3);
  first.zero_grad();
  const ncm::CodecStep step = first.step(tokens, rng, 1.f, true);
  CHECK(std::isfinite(step.loss) && std::isfinite(step.recon) && std::isfinite(step.vq));
  CHECK(step.loss == step.recon + step.vq);
  CHECK(step.cutoff == 3);
  nn::AdamW opt(ncm::adamw_groups(first.parameters(), 0.f), 0.1f, 0.9f, 0.95f, 1e-8f);
  opt.step();
  CHECK(params_changed(first_params, first.parameters()));

  ncm::ConceptModel model_a(ctx, valid_model(), 4);
  ncm::ConceptModel model_b(ctx, valid_model(), 4);
  const std::vector<std::vector<float>> model_params = take_params(model_a.parameters());
  CHECK(params_equal(model_params, model_b.parameters()));
  const std::filesystem::path model_path = dir / "model.bin";
  model_a.save(model_path);
  ncm::ConceptModel model_loaded = ncm::ConceptModel::load(ctx, model_path);
  CHECK(params_equal(model_params, model_loaded.parameters()));
  check_runtime([&] { ncm::Codec::load(ctx, model_path); }, "checkpoint");

  ncm::Codec codec(ctx, valid_codec(), 5);
  codec.eval();
  model_a.zero_grad();
  std::mt19937 model_rng(9);
  const ncm::ModelStep model_step = model_a.step(tokens, codec, model_rng, 1.f, true);
  CHECK(std::isfinite(model_step.loss));
  nn::AdamW model_opt(ncm::adamw_groups(model_a.parameters(), 0.f), 0.1f, 0.9f, 0.95f, 1e-8f);
  model_opt.step();
  CHECK(params_changed(model_params, model_a.parameters()));

  const std::vector<nn::AdamWGroup> codec_groups = ncm::adamw_groups(first.parameters(), 0.1f);
  for (const nn::AdamWGroup& group : codec_groups) {
    for (const nn::NamedParam& param : group.params) {
      if (param.name.find("codebook") != std::string::npos || param.name.find("tok_emb") != std::string::npos ||
          param.name.find("pos_emb") != std::string::npos || param.name.find("dec_pos") != std::string::npos) {
        CHECK(group.weight_decay == 0.f);
      }
    }
  }
  const std::vector<nn::AdamWGroup> model_groups = ncm::adamw_groups(model_a.parameters(), 0.1f);
  for (const nn::AdamWGroup& group : model_groups) {
    for (const nn::NamedParam& param : group.params) {
      if (param.name.find("query") != std::string::npos || param.name.find("pos_emb") != std::string::npos) {
        CHECK(group.weight_decay == 0.f);
      }
    }
  }

  ncm::SampleConfig sample;
  sample.batch_size = 2;
  sample.temperature = 0.f;
  std::mt19937 sample_rng(2);
  const std::vector<int64_t> ids = model_a.sample(codec, sample, sample_rng);
  CHECK(ids.size() == 16);
  for (int64_t id : ids) CHECK(id >= 0 && id < 32);
  // Position embeddings must break Level-0 symmetry so greedy sampling does not repeat one byte.
  bool any_diff = false;
  for (int i = 1; i < 8; ++i) {
    if (ids[static_cast<size_t>(i)] != ids[0]) any_diff = true;
  }
  CHECK(any_diff);
  sample.temperature = 1e-38f;
  sample.top_k = 1;
  const std::vector<int64_t> tiny_temp = model_a.sample(codec, sample, sample_rng);
  CHECK(tiny_temp == ids);
  sample.temperature = 0.7f;
  sample.top_k = 4;
  const std::vector<int64_t> sampled = model_a.sample(codec, sample, sample_rng);
  CHECK(sampled.size() == 16);
  for (int64_t id : sampled) CHECK(id >= 0 && id < 32);
  sample.top_k = -1;
  check_invalid([&] { model_a.sample(codec, sample, sample_rng); }, "top_k");

  ncm::SampleConfig prompted;
  prompted.batch_size = 1;
  prompted.temperature = 0.f;
  const std::string prompt("\x01\x02\x03", 3);
  std::mt19937 complete_rng(4);
  const std::vector<int64_t> completed = model_a.complete(codec, prompt, prompted, complete_rng);
  CHECK(completed.size() == 8);
  for (int64_t id : completed) CHECK(id >= 0 && id < 32);
  std::mt19937 complete_again(4);
  CHECK(model_a.complete(codec, prompt, prompted, complete_again) == completed);
  prompted.batch_size = 2;
  check_invalid([&] { model_a.complete(codec, prompt, prompted, complete_rng); }, "batch");
  prompted.batch_size = 1;
  check_invalid([&] { model_a.complete(codec, "", prompted, complete_rng); }, "text");
  check_invalid([&] { model_a.complete(codec, std::string(8, '\x01'), prompted, complete_rng); }, "seq_len");
  check_invalid([&] { model_a.complete(codec, std::string(1, static_cast<char>(32)), prompted, complete_rng); },
                "byte");
  const std::string window = ncm::bytes_from_ids(completed);
  CHECK(ncm::continuation(window, prompt.size(), true).size() == window.size() - prompt.size());

  check_invalid([&] { ncm::mbr_complete(model_a, codec, prompt, prompted, 0, false, false, complete_rng); },
                "candidates");
  check_invalid([&] { ncm::mbr_complete(model_a, codec, prompt, prompted, 2, true, true, complete_rng); }, "chatml");
  std::mt19937 mbr_once(4);
  CHECK(ncm::mbr_complete(model_a, codec, prompt, prompted, 1, true, false, mbr_once) == completed);
  prompted.temperature = 0.8f;
  prompted.top_k = 4;
  constexpr int kDraws = 4;
  std::mt19937 mbr_rng(11);
  std::mt19937 batch_rng(11);
  const std::vector<int64_t> picked =
      ncm::mbr_complete(model_a, codec, prompt, prompted, kDraws, false, false, mbr_rng);
  ncm::SampleConfig batch_cfg = prompted;
  batch_cfg.batch_size = kDraws;
  const std::vector<int64_t> flat = model_a.complete_batch(codec, prompt, batch_cfg, batch_rng);
  std::vector<std::string> replies;
  std::vector<std::vector<int64_t>> windows;
  for (int draw = 0; draw < kDraws; ++draw) {
    std::vector<int64_t> ids(flat.begin() + draw * 8, flat.begin() + (draw + 1) * 8);
    replies.push_back(ncm::continuation(ncm::bytes_from_ids(ids), prompt.size(), false));
    windows.push_back(std::move(ids));
  }
  CHECK(picked == windows[ncm::mbr_select(replies)]);
  prompted.temperature = 0.f;
  std::mt19937 greedy_mbr(4);
  CHECK(ncm::mbr_complete(model_a, codec, prompt, prompted, kDraws, true, false, greedy_mbr) == completed);

  std::filesystem::remove_all(dir);
  std::printf("codec_step %.6f model_step %.6f\n", step.loss, model_step.loss);
}

}  // namespace

int main() {
  try {
    test_hierarchy();
    test_dialogue();
    test_mbr();
    test_validate();
    nn::Context ctx;
#ifdef NCM_NN_ACTIVATION_DTYPE
    ctx.set_activation_dtype(nn::DType::Float32);
#endif
    test_modules(ctx);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ncm_tests: %s\n", error.what());
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
