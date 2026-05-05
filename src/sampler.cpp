#include "sampler.hpp"

#include "torch_rocm_rng.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace irodori {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

Tensor clone_zero_like(Tensor const &src) { return zeros(src.dtype, src.shape); }

bool any_bool(Tensor const &t) {
  for (uint8_t b : t.bytes) {
    if (b != 0) return true;
  }
  return false;
}

Tensor scalar_t(float value) {
  Tensor t = float_tensor({1});
  t.data_as<float>()[0] = value;
  return t;
}

Tensor slice_steps(Tensor const &x, size_t steps) {
  if (x.shape.size() != 3) throw std::runtime_error("expected rank-3 tensor");
  size_t dim = x.shape[2];
  Tensor out = zeros(x.dtype, {x.shape[0], steps, dim});
  size_t copy_steps = std::min(steps, x.shape[1]);
  size_t row_bytes = dim * dtype_size(x.dtype);
  std::memcpy(out.bytes.data(), x.bytes.data(), copy_steps * row_bytes);
  return out;
}

Tensor pad_or_trim_steps(Tensor const &x, size_t target_steps) {
  if (x.shape.size() != 3) throw std::runtime_error("expected rank-3 tensor");
  Tensor out = zeros(x.dtype, {x.shape[0], target_steps, x.shape[2]});
  size_t copy_steps = std::min(target_steps, x.shape[1]);
  size_t row_bytes = x.shape[2] * dtype_size(x.dtype);
  std::memcpy(out.bytes.data(), x.bytes.data(), copy_steps * row_bytes);
  return out;
}

} // namespace

IrodoriEngine::IrodoriEngine(Manifest manifest, std::vector<double> loaded_buckets) : manifest_(std::move(manifest)) {
  auto t0 = Clock::now();
  context_ = std::make_unique<MigraphxProgram>(manifest_.context_mxr);
  if (loaded_buckets.empty()) loaded_buckets = manifest_.bucket_values();
  for (double seconds : loaded_buckets) {
    BucketInfo const &b = manifest_.bucket(seconds);
    steps_[seconds] = std::make_unique<MigraphxProgram>(b.rfdit_step_mxr);
    decoders_[seconds] = std::make_unique<MigraphxProgram>(b.dacvae_mxr);
  }
  (void)t0;
}

Tensor IrodoriEngine::step_forward(MigraphxProgram const &step_graph, Tensor const &x_t, float t_value,
                                   Tensor const &text_state, Tensor const &text_mask, Tensor const &caption_state,
                                   Tensor const &caption_mask, int max_patched_steps) const {
  int original_steps = static_cast<int>(x_t.shape[1]);
  if (original_steps > max_patched_steps) throw std::runtime_error("x_t exceeds step graph shape");
  Tensor x_feed = pad_or_trim_steps(x_t, static_cast<size_t>(max_patched_steps));
  int speaker_dim = static_cast<int>(step_graph.shape_lens("speaker_state").at(2));

  std::map<std::string, Tensor> feed;
  feed["x_t"] = x_feed;
  feed["t"] = scalar_t(t_value);
  feed["text_state"] = text_state;
  feed["text_mask"] = text_mask;
  feed["speaker_state"] = zeros(DType::Float32, {1, 1, static_cast<size_t>(speaker_dim)});
  feed["speaker_mask"] = zeros(DType::Bool, {1, 1});
  feed["caption_state"] = caption_state;
  feed["caption_mask"] = caption_mask;
  auto outputs = step_graph.run(feed);
  return slice_steps(outputs.at(0), static_cast<size_t>(original_steps));
}

Tensor IrodoriEngine::sample_rf(BucketInfo const &bucket, InferenceOptions const &options, Tensor const &text_ids,
                                Tensor const &text_mask, Tensor const &caption_ids, Tensor const &caption_mask,
                                uint64_t seed) const {
  if (manifest_.has_speaker) throw std::runtime_error("speaker-conditioned checkpoints are not supported");
  Tensor x_t = torch_rocm_randn({1, static_cast<size_t>(bucket.patched_steps),
                                 static_cast<size_t>(manifest_.patched_latent_dim)},
                                seed);
  if (options.truncation_factor) {
    float *ptr = x_t.data_as<float>();
    for (size_t i = 0; i < x_t.elements(); ++i) ptr[i] *= *options.truncation_factor;
  }

  std::map<std::string, Tensor> ctx_feed;
  ctx_feed["text_input_ids"] = text_ids;
  ctx_feed["text_mask_orig"] = text_mask;
  ctx_feed["ref_latent"] = zeros(DType::Float32, {1, static_cast<size_t>(manifest_.ref_steps), static_cast<size_t>(manifest_.ref_dim)});
  ctx_feed["ref_mask"] = zeros(DType::Bool, {1, static_cast<size_t>(manifest_.ref_steps)});
  ctx_feed["caption_input_ids"] = caption_ids;
  ctx_feed["caption_mask_orig"] = caption_mask;
  auto ctx = context_->run(ctx_feed);
  Tensor const &text_state = ctx.at(0);
  Tensor const &text_mask_out = ctx.at(1);
  Tensor const &caption_state = ctx.at(4);
  Tensor const &caption_mask_out = ctx.at(5);

  bool do_text_cfg = options.cfg_scale_text > 0.0f;
  bool do_caption_cfg = options.cfg_scale_caption > 0.0f && any_bool(caption_mask_out);
  Tensor text_state_zero = clone_zero_like(text_state);
  Tensor text_mask_zero = clone_zero_like(text_mask_out);
  Tensor caption_state_zero = clone_zero_like(caption_state);
  Tensor caption_mask_zero = clone_zero_like(caption_mask_out);

  MigraphxProgram const &step_graph = *steps_.at(bucket.seconds);
  std::vector<float> schedule(static_cast<size_t>(options.num_steps) + 1);
  for (int i = 0; i <= options.num_steps; ++i) {
    float frac = 1.0f - static_cast<float>(i) / static_cast<float>(options.num_steps);
    schedule[static_cast<size_t>(i)] = frac * 0.999f;
  }

  for (int i = 0; i < options.num_steps; ++i) {
    float t = schedule[static_cast<size_t>(i)];
    float t_next = schedule[static_cast<size_t>(i + 1)];
    bool use_cfg = (do_text_cfg || do_caption_cfg) && options.cfg_min_t <= t && t <= options.cfg_max_t;
    Tensor v_cond = step_forward(step_graph, x_t, t, text_state, text_mask_out, caption_state, caption_mask_out,
                                 bucket.max_patched_steps);
    Tensor v = v_cond;
    float *v_ptr = v.data_as<float>();
    float const *cond_ptr = v_cond.data_as<float>();
    if (use_cfg && do_text_cfg) {
      Tensor v_text = step_forward(step_graph, x_t, t, text_state_zero, text_mask_zero, caption_state, caption_mask_out,
                                   bucket.max_patched_steps);
      float const *u = v_text.data_as<float>();
      for (size_t k = 0; k < v.elements(); ++k) v_ptr[k] += options.cfg_scale_text * (cond_ptr[k] - u[k]);
    }
    if (use_cfg && do_caption_cfg) {
      Tensor v_cap = step_forward(step_graph, x_t, t, text_state, text_mask_out, caption_state_zero, caption_mask_zero,
                                  bucket.max_patched_steps);
      float const *u = v_cap.data_as<float>();
      for (size_t k = 0; k < v.elements(); ++k) v_ptr[k] += options.cfg_scale_caption * (cond_ptr[k] - u[k]);
    }
    float dt = t_next - t;
    float *x = x_t.data_as<float>();
    for (size_t k = 0; k < x_t.elements(); ++k) x[k] += v_ptr[k] * dt;
  }
  return x_t;
}

std::vector<float> IrodoriEngine::decode(BucketInfo const &bucket, Tensor const &latent, int target_samples) const {
  Tensor latent_feed = pad_or_trim_steps(latent, static_cast<size_t>(bucket.latent_steps));
  auto outputs = decoders_.at(bucket.seconds)->run({{"latent", latent_feed}});
  Tensor const &audio = outputs.at(0);
  std::vector<float> out(static_cast<size_t>(target_samples));
  std::memcpy(out.data(), audio.bytes.data(), out.size() * sizeof(float));
  return out;
}

InferenceResult IrodoriEngine::infer(InferenceOptions const &options, Tensor const &text_ids, Tensor const &text_mask,
                                     Tensor const &caption_ids, Tensor const &caption_mask) const {
  std::vector<double> buckets = options.requested_buckets.empty() ? manifest_.bucket_values() : options.requested_buckets;
  double estimated = options.seconds ? *options.seconds : estimate_seconds_from_text(options.text);
  double selected = round_seconds_to_bucket(estimated, buckets);
  BucketInfo const &bucket = manifest_.bucket(selected);
  if (steps_.find(selected) == steps_.end() || decoders_.find(selected) == decoders_.end()) {
    throw std::runtime_error("selected bucket was not loaded: " + bucket_key(selected));
  }
  uint64_t seed = options.has_seed ? options.seed : std::random_device{}();

  InferenceResult result;
  result.bucket_seconds = selected;
  result.seed = seed;
  result.sample_rate = manifest_.sample_rate;

  auto sample_t0 = Clock::now();
  Tensor z = sample_rf(bucket, options, text_ids, text_mask, caption_ids, caption_mask, seed);
  result.sample_seconds = elapsed(sample_t0);

  Tensor latent = slice_steps(z, static_cast<size_t>(bucket.latent_steps));
  int target_samples = static_cast<int>(selected * manifest_.sample_rate);
  if (options.trim_tail) {
    int flatten = find_flattening_point(latent, std::max(1, options.tail_window_size), options.tail_std_threshold,
                                        options.tail_mean_threshold);
    int samples = flatten * manifest_.hop_length;
    if (samples > 0) target_samples = std::min(target_samples, samples);
  }

  auto decode_t0 = Clock::now();
  result.audio = decode(bucket, latent, target_samples);
  result.decode_seconds = elapsed(decode_t0);
  return result;
}

int find_flattening_point(Tensor const &latent, int window_size, float std_threshold, float mean_threshold) {
  if (latent.shape.size() != 3 || latent.shape[0] != 1) throw std::runtime_error("expected latent [1,T,D]");
  int steps = static_cast<int>(latent.shape[1]);
  int dim = static_cast<int>(latent.shape[2]);
  if (steps <= 0 || window_size <= 0) return steps;
  float const *x = latent.data_as<float>();
  for (int i = 0; i < steps; ++i) {
    double sum = 0.0;
    double sum2 = 0.0;
    int count = window_size * dim;
    for (int w = 0; w < window_size; ++w) {
      int frame = i + w;
      for (int d = 0; d < dim; ++d) {
        float v = frame < steps ? x[static_cast<size_t>(frame * dim + d)] : 0.0f;
        sum += v;
        sum2 += static_cast<double>(v) * v;
      }
    }
    double mean = sum / count;
    double var = std::max(0.0, sum2 / count - mean * mean);
    if (std::sqrt(var) < std_threshold && std::abs(mean) < mean_threshold) return i;
  }
  return steps;
}

} // namespace irodori
