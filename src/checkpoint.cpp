#include "checkpoint.hpp"

#include "device.hpp"

#include <atomic>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace ncm {
namespace {

constexpr char kMagic[4] = {'N', 'C', 'M', '1'};

std::filesystem::path make_temp_path(const std::filesystem::path& path) {
  static std::atomic<uint64_t> seq{0};
  const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
  std::filesystem::path tmp = path;
  tmp += ".tmp." + std::to_string(id);
  return tmp;
}

}  // namespace

CheckpointWriter::CheckpointWriter(const std::filesystem::path& path, uint32_t kind)
    : final_path_(path), temp_path_(make_temp_path(path)), out_(temp_path_, std::ios::binary) {
  if (!out_) throw std::runtime_error("checkpoint");
  bytes(kMagic, 4);
  const uint32_t version = kCheckpointVersion;
  bytes(&version, 4);
  bytes(&kind, 4);
}

CheckpointWriter::~CheckpointWriter() {
  if (!committed_) {
    out_.close();
    std::error_code ec;
    std::filesystem::remove(temp_path_, ec);
  }
}

void CheckpointWriter::bytes(const void* data, size_t n) {
  out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
  if (!out_) throw std::runtime_error("checkpoint");
}

void CheckpointWriter::i32(int value) {
  const int32_t stored = value;
  bytes(&stored, 4);
}

void CheckpointWriter::f32(float value) { bytes(&value, 4); }

void CheckpointWriter::levels(const std::vector<int>& values) {
  i32(static_cast<int>(values.size()));
  for (int value : values) i32(value);
}

void CheckpointWriter::commit() {
  out_.flush();
  out_.close();
  if (!out_) throw std::runtime_error("checkpoint");
  std::error_code ec;
  std::filesystem::rename(temp_path_, final_path_, ec);
  if (ec) throw std::runtime_error("checkpoint");
  committed_ = true;
}

void CheckpointWriter::params(const std::vector<nn::NamedParam>& params) {
  const uint32_t count = static_cast<uint32_t>(params.size());
  bytes(&count, 4);
  for (const nn::NamedParam& param : params) {
    if (param.value == nullptr || param.name.empty() || param.name.size() > 4096) {
      throw std::runtime_error("checkpoint");
    }
    const uint32_t name_len = static_cast<uint32_t>(param.name.size());
    bytes(&name_len, 4);
    bytes(param.name.data(), param.name.size());
    const int64_t numel = param.value->numel();
    bytes(&numel, 8);
    const std::vector<float> values = param.value->to_host();
    bytes(values.data(), values.size() * sizeof(float));
  }
  commit();
}

CheckpointReader::CheckpointReader(const std::filesystem::path& path) : in_(path, std::ios::binary) {
  if (!in_) throw std::runtime_error("checkpoint");
  char magic[4] = {};
  bytes(magic, 4);
  if (magic[0] != kMagic[0] || magic[1] != kMagic[1] || magic[2] != kMagic[2] || magic[3] != kMagic[3]) {
    throw std::runtime_error("checkpoint");
  }
  uint32_t version = 0;
  bytes(&version, 4);
  if (version != kCheckpointVersion) throw std::runtime_error("checkpoint");
  bytes(&kind_, 4);
}

void CheckpointReader::bytes(void* data, size_t n) {
  in_.read(static_cast<char*>(data), static_cast<std::streamsize>(n));
  if (!in_) throw std::runtime_error("checkpoint");
}

int CheckpointReader::i32() {
  int32_t value = 0;
  bytes(&value, 4);
  return value;
}

float CheckpointReader::f32() {
  float value = 0.f;
  bytes(&value, 4);
  return value;
}

std::vector<int> CheckpointReader::levels() {
  const int count = i32();
  if (count < 0 || count > 100000) throw std::runtime_error("checkpoint");
  std::vector<int> values(static_cast<size_t>(count));
  for (int& value : values) value = i32();
  return values;
}

void CheckpointReader::into(const std::vector<nn::NamedParam>& params) {
  std::unordered_map<std::string, nn::Tensor*> targets;
  targets.reserve(params.size());
  for (const nn::NamedParam& param : params) {
    if (param.value == nullptr) throw std::runtime_error("checkpoint");
    if (!targets.emplace(param.name, param.value).second) throw std::runtime_error("checkpoint");
  }
  uint32_t count = 0;
  bytes(&count, 4);
  if (count != targets.size()) throw std::runtime_error("checkpoint");
  std::vector<float> buf;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t name_len = 0;
    bytes(&name_len, 4);
    if (name_len == 0 || name_len > 4096) throw std::runtime_error("checkpoint");
    std::string name(name_len, '\0');
    bytes(name.data(), name_len);
    int64_t numel = 0;
    bytes(&numel, 8);
    if (numel < 1 || numel > 0x7fffffffLL) throw std::runtime_error("checkpoint");
    const auto found = targets.find(name);
    if (found == targets.end() || found->second->numel() != numel) throw std::runtime_error("checkpoint");
    buf.resize(static_cast<size_t>(numel));
    bytes(buf.data(), buf.size() * sizeof(float));
    require_finite(buf, "checkpoint");
    upload(*found->second, buf);
    targets.erase(found);
  }
  if (!targets.empty()) throw std::runtime_error("checkpoint");
}

void CheckpointReader::done() {
  if (in_.peek() != std::char_traits<char>::eof()) throw std::runtime_error("checkpoint");
}

}  // namespace ncm
