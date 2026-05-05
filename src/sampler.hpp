#pragma once

#include "manifest.hpp"
#include "migraphx_runner.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace irodori {

struct InferenceOptions {
  std::string text;
  std::string caption;
  std::filesystem::path output_wav;
  std::optional<double> seconds;
  std::vector<double> requested_buckets;
  int num_steps = 20;
  uint64_t seed = 0;
  bool has_seed = false;
  float cfg_scale_text = 3.0f;
  float cfg_scale_caption = 3.0f;
  float cfg_min_t = 0.5f;
  float cfg_max_t = 1.0f;
  std::optional<float> truncation_factor;
  bool trim_tail = true;
  int tail_window_size = 20;
  float tail_std_threshold = 0.05f;
  float tail_mean_threshold = 0.1f;
};

struct InferenceResult {
  double bucket_seconds = 0.0;
  uint64_t seed = 0;
  double program_load_seconds = 0.0;
  double sample_seconds = 0.0;
  double decode_seconds = 0.0;
  std::vector<float> audio;
  int sample_rate = 48000;
};

class IrodoriEngine {
public:
  IrodoriEngine(Manifest manifest, std::vector<double> loaded_buckets);
  InferenceResult infer(InferenceOptions const &options, Tensor const &text_ids, Tensor const &text_mask,
                        Tensor const &caption_ids, Tensor const &caption_mask) const;

private:
  Tensor step_forward(MigraphxProgram const &step_graph, Tensor const &x_t, float t_value, Tensor const &text_state,
                      Tensor const &text_mask, Tensor const &caption_state, Tensor const &caption_mask,
                      int max_patched_steps) const;
  Tensor sample_rf(BucketInfo const &bucket, InferenceOptions const &options, Tensor const &text_ids,
                   Tensor const &text_mask, Tensor const &caption_ids, Tensor const &caption_mask,
                   uint64_t seed) const;
  std::vector<float> decode(BucketInfo const &bucket, Tensor const &latent, int target_samples) const;

  Manifest manifest_;
  std::unique_ptr<MigraphxProgram> context_;
  std::map<double, std::unique_ptr<MigraphxProgram>> steps_;
  std::map<double, std::unique_ptr<MigraphxProgram>> decoders_;
};

int find_flattening_point(Tensor const &latent, int window_size, float std_threshold, float mean_threshold);

} // namespace irodori
