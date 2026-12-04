#include "ncm/codec.hpp"
#include "ncm/generate.hpp"
#include "ncm/model.hpp"

#include "nn/context.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc > 2) {
      std::fprintf(stderr, "usage: generate [ncm-tiny]\n");
      return 1;
    }
    const std::filesystem::path dir = argc == 2 ? argv[1] : "ncm-tiny";
    nn::Context ctx;
    ncm::Codec codec = ncm::Codec::load(ctx, dir / "codec.bin");
    ncm::ConceptModel model = ncm::ConceptModel::load(ctx, dir / "model.bin");
    ncm::require_pair(codec.config(), model.config());
    ncm::SampleConfig sample;
    sample.batch_size = 1;
    sample.temperature = 0.8f;
    sample.top_k = 16;
    std::mt19937 rng(1);
    const std::vector<int64_t> ids = model.sample(codec, sample, rng);
    const std::string text = ncm::bytes_from_ids(ids);
    std::printf("generated_bytes %zu\n", text.size());
    std::fwrite(text.data(), 1, text.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "generate: %s\n", error.what());
    return 1;
  }
}
