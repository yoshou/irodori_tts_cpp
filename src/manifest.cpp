#include "manifest.hpp"

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace irodori {

namespace {

size_t utf8_codepoint_count(std::string const &text) {
  size_t count = 0;
  for (size_t i = 0; i < text.size();) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    size_t step = 1;
    if ((c & 0x80) == 0) step = 1;
    else if ((c & 0xe0) == 0xc0) step = 2;
    else if ((c & 0xf0) == 0xe0) step = 3;
    else if ((c & 0xf8) == 0xf0) step = 4;
    if (i + step > text.size()) step = 1;
    i += step;
    ++count;
  }
  return count;
}

std::string trim_ascii_ws(std::string const &text) {
  size_t start = text.find_first_not_of(" \t\r\n");
  if (start == std::string::npos) return "";
  size_t end = text.find_last_not_of(" \t\r\n");
  return text.substr(start, end - start + 1);
}

} // namespace

std::string bucket_key(double seconds) {
  int as_int = static_cast<int>(std::round(seconds));
  if (std::abs(seconds - static_cast<double>(as_int)) < 1e-6) return std::to_string(as_int);
  std::ostringstream ss;
  ss << seconds;
  return ss.str();
}

std::vector<double> Manifest::bucket_values() const {
  std::vector<double> out;
  for (auto const &[seconds, _] : buckets) out.push_back(seconds);
  return out;
}

BucketInfo const &Manifest::bucket(double seconds) const {
  auto it = buckets.find(seconds);
  if (it == buckets.end()) throw std::runtime_error("unsupported bucket: " + bucket_key(seconds));
  return it->second;
}

double estimate_seconds_from_text(std::string const &text) {
  size_t n = utf8_codepoint_count(trim_ascii_ws(text));
  if (n == 0) return 1.0;
  return std::max(1.0, std::min(30.0, 0.6 + static_cast<double>(n) / 8.0));
}

std::vector<double> parse_buckets(std::string const &raw) {
  std::vector<double> values;
  std::stringstream ss(raw);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    double v = std::stod(part);
    if (!std::isfinite(v) || v <= 0.0) throw std::runtime_error("invalid bucket: " + part);
    values.push_back(v);
  }
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  if (values.empty()) throw std::runtime_error("bucket list is empty");
  return values;
}

double round_seconds_to_bucket(double seconds, std::vector<double> const &buckets) {
  if (!std::isfinite(seconds) || seconds <= 0.0) {
    throw std::runtime_error("seconds must be finite and positive");
  }
  for (double b : buckets) {
    if (seconds <= b) return b;
  }
  return buckets.back();
}

Manifest load_manifest(std::filesystem::path const &onnx_dir) {
  Manifest m;
  m.root = onnx_dir;
  m.manifest_path = onnx_dir / "manifest.json";
  Json j = load_json(m.manifest_path);

  auto const &model = j.at("model");
  m.latent_dim = model.at("latent_dim").as_int();
  m.latent_patch_size = model.at("latent_patch_size").as_int();
  m.patched_latent_dim = model.at("patched_latent_dim").as_int();

  auto const &tok = j.at("tokenizers");
  m.text_add_bos = tok.at("text_add_bos").as_bool();
  m.caption_add_bos = tok.at("caption_add_bos").as_bool();

  auto const &rfdit = j.at("rfdit");
  m.context_onnx = onnx_dir / rfdit.at("context_path").as_string();
  m.context_mxr = onnx_dir / rfdit.at("context_migraphx_path").as_string();
  m.text_len = rfdit.at("text_len").as_int();
  m.caption_len = rfdit.at("caption_len").as_int();
  m.ref_steps = rfdit.at("ref_steps").as_int();
  m.ref_dim = rfdit.at("ref_dim").as_int();
  m.max_patched_steps = rfdit.at("max_patched_steps").as_int();
  m.has_speaker = rfdit.at("has_speaker").as_bool();
  m.has_caption = rfdit.at("has_caption").as_bool();

  auto const &dacvae = j.at("dacvae");
  m.sample_rate = dacvae.at("sample_rate").as_int();
  m.hop_length = dacvae.at("hop_length").as_int();

  auto const &step_buckets = rfdit.at("step_buckets").as_object();
  auto const &decode_buckets = dacvae.at("buckets").as_object();
  for (auto const &[key, decode_json] : decode_buckets) {
    double seconds = std::stod(key);
    auto step_it = step_buckets.find(key);
    if (step_it == step_buckets.end()) throw std::runtime_error("missing step bucket " + key);
    BucketInfo info;
    info.seconds = seconds;
    info.latent_steps = decode_json.at("latent_steps").as_int();
    info.patched_steps = decode_json.at("patched_steps").as_int();
    info.samples = decode_json.at("samples").as_int();
    info.dacvae_onnx = onnx_dir / decode_json.at("path").as_string();
    info.dacvae_mxr = onnx_dir / decode_json.at("migraphx_path").as_string();

    Json const &step_json = step_it->second;
    info.max_patched_steps = step_json.at("max_patched_steps").as_int();
    info.rfdit_step_onnx = onnx_dir / step_json.at("step_path").as_string();
    info.rfdit_step_mxr = onnx_dir / step_json.at("step_migraphx_path").as_string();
    m.buckets.emplace(seconds, std::move(info));
  }
  return m;
}

} // namespace irodori
