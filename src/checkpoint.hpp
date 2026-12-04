#pragma once

#include "nn/layer.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace ncm {

constexpr uint32_t kCheckpointVersion = 1;
constexpr uint32_t kKindCodec = 1;
constexpr uint32_t kKindModel = 2;

class CheckpointWriter {
 public:
  CheckpointWriter(const std::filesystem::path& path, uint32_t kind);
  ~CheckpointWriter();
  CheckpointWriter(const CheckpointWriter&) = delete;
  CheckpointWriter& operator=(const CheckpointWriter&) = delete;
  void i32(int value);
  void f32(float value);
  void levels(const std::vector<int>& values);
  void params(const std::vector<nn::NamedParam>& params);

 private:
  void bytes(const void* data, size_t n);
  void commit();
  std::filesystem::path final_path_;
  std::filesystem::path temp_path_;
  std::ofstream out_;
  bool committed_ = false;
};

class CheckpointReader {
 public:
  explicit CheckpointReader(const std::filesystem::path& path);
  uint32_t kind() const { return kind_; }
  int i32();
  float f32();
  std::vector<int> levels();
  void into(const std::vector<nn::NamedParam>& params);
  void done();

 private:
  void bytes(void* data, size_t n);
  std::ifstream in_;
  uint32_t kind_ = 0;
};

}  // namespace ncm
