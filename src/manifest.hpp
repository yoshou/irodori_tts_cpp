#pragma once

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace irodori {

struct BucketInfo {
  double seconds = 0.0;
  int latent_steps = 0;
  int patched_steps = 0;
  int samples = 0;
  int max_patched_steps = 0;
  std::filesystem::path rfdit_step_onnx;
  std::filesystem::path rfdit_step_mxr;
  std::filesystem::path dacvae_onnx;
  std::filesystem::path dacvae_mxr;
};

struct Manifest {
  std::filesystem::path root;
  std::filesystem::path manifest_path;
  std::filesystem::path context_onnx;
  std::filesystem::path context_mxr;
  int text_len = 256;
  int caption_len = 512;
  int ref_steps = 64;
  int ref_dim = 32;
  int max_patched_steps = 750;
  int latent_dim = 32;
  int latent_patch_size = 1;
  int patched_latent_dim = 32;
  int sample_rate = 48000;
  int hop_length = 1920;
  bool has_speaker = false;
  bool has_caption = true;
  bool text_add_bos = true;
  bool caption_add_bos = true;
  std::map<double, BucketInfo> buckets;

  std::vector<double> bucket_values() const;
  BucketInfo const &bucket(double seconds) const;
};

Manifest load_manifest(std::filesystem::path const &onnx_dir);
double estimate_seconds_from_text(std::string const &text);
std::vector<double> parse_buckets(std::string const &raw);
double round_seconds_to_bucket(double seconds, std::vector<double> const &buckets);
std::string bucket_key(double seconds);

} // namespace irodori
