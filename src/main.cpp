#include "manifest.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"
#include "wav_writer.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace irodori;

namespace {

struct Cli {
  std::filesystem::path onnx_dir = "artifacts/irodori-500m-v2-voicedesign-test";
  std::filesystem::path text_tokenizer_json;
  std::filesystem::path caption_tokenizer_json;
  InferenceOptions options;
  std::optional<std::string> buckets_raw;
};

[[noreturn]] void usage() {
  std::cerr
      << "Usage: irodori_tts --text TEXT [options]\n"
      << "  --onnx-dir DIR\n"
      << "  --caption TEXT\n"
      << "  --output-wav PATH\n"
      << "  --seconds N\n"
      << "  --buckets 1,2,4,8,12,16,24,30\n"
      << "  --num-steps N\n"
      << "  --seed N\n"
      << "  --cfg-scale-text X --cfg-scale-caption X\n"
      << "  --cfg-min-t X --cfg-max-t X\n"
      << "  --truncation-factor X\n"
      << "  --text-tokenizer-json PATH --caption-tokenizer-json PATH\n"
      << "  --trim-tail / --no-trim-tail\n";
  std::exit(2);
}

std::string require_value(int &i, int argc, char **argv) {
  if (i + 1 >= argc) usage();
  return argv[++i];
}

Cli parse_cli(int argc, char **argv) {
  Cli cli;
  cli.options.output_wav = "outputs/irodori_migraphx_cpp.wav";
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") usage();
    else if (arg == "--onnx-dir") cli.onnx_dir = require_value(i, argc, argv);
    else if (arg == "--text") cli.options.text = require_value(i, argc, argv);
    else if (arg == "--caption") cli.options.caption = require_value(i, argc, argv);
    else if (arg == "--output-wav") cli.options.output_wav = require_value(i, argc, argv);
    else if (arg == "--seconds") cli.options.seconds = std::stod(require_value(i, argc, argv));
    else if (arg == "--buckets") cli.buckets_raw = require_value(i, argc, argv);
    else if (arg == "--num-steps") cli.options.num_steps = std::stoi(require_value(i, argc, argv));
    else if (arg == "--seed") {
      cli.options.seed = static_cast<uint64_t>(std::stoull(require_value(i, argc, argv)));
      cli.options.has_seed = true;
    } else if (arg == "--cfg-scale-text") cli.options.cfg_scale_text = std::stof(require_value(i, argc, argv));
    else if (arg == "--cfg-scale-caption") cli.options.cfg_scale_caption = std::stof(require_value(i, argc, argv));
    else if (arg == "--cfg-min-t") cli.options.cfg_min_t = std::stof(require_value(i, argc, argv));
    else if (arg == "--cfg-max-t") cli.options.cfg_max_t = std::stof(require_value(i, argc, argv));
    else if (arg == "--truncation-factor") cli.options.truncation_factor = std::stof(require_value(i, argc, argv));
    else if (arg == "--text-tokenizer-json") cli.text_tokenizer_json = require_value(i, argc, argv);
    else if (arg == "--caption-tokenizer-json") cli.caption_tokenizer_json = require_value(i, argc, argv);
    else if (arg == "--trim-tail") cli.options.trim_tail = true;
    else if (arg == "--no-trim-tail") cli.options.trim_tail = false;
    else usage();
  }
  if (cli.options.text.empty()) throw std::runtime_error("--text is required");
  return cli;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char **argv) {
  try {
    Cli cli = parse_cli(argc, argv);
    Manifest manifest = load_manifest(cli.onnx_dir);
    if (cli.buckets_raw) cli.options.requested_buckets = parse_buckets(*cli.buckets_raw);
    else cli.options.requested_buckets = manifest.bucket_values();

    if (cli.text_tokenizer_json.empty()) {
      cli.text_tokenizer_json = cli.onnx_dir / "tokenizer/llm-jp-3-150m/tokenizer.json";
    }
    if (cli.caption_tokenizer_json.empty()) cli.caption_tokenizer_json = cli.text_tokenizer_json;

    Tokenizer text_tok = Tokenizer::from_file(cli.text_tokenizer_json, manifest.text_add_bos);
    Tokenizer cap_tok = Tokenizer::from_file(cli.caption_tokenizer_json, manifest.caption_add_bos);
    Encoded text = text_tok.encode_fixed(cli.options.text, manifest.text_len);
    Encoded cap = cap_tok.encode_fixed(cli.options.caption, manifest.caption_len);
    if (cli.options.caption.find_first_not_of(" \t\r\n") == std::string::npos) {
      std::fill(cap.mask.bytes.begin(), cap.mask.bytes.end(), uint8_t{0});
    }

    double estimated = cli.options.seconds ? *cli.options.seconds : estimate_seconds_from_text(cli.options.text);
    double selected = round_seconds_to_bucket(estimated, cli.options.requested_buckets);
    auto load_t0 = std::chrono::steady_clock::now();
    IrodoriEngine engine(std::move(manifest), {selected});
    double load_sec = seconds_since(load_t0);

    InferenceResult result = engine.infer(cli.options, text.ids, text.mask, cap.ids, cap.mask);
    result.program_load_seconds = load_sec;
    write_pcm16_wav(cli.options.output_wav, result.audio, result.sample_rate);

    double total = result.sample_seconds + result.decode_seconds;
    std::cout << "[seed] used_seed: " << result.seed << "\n";
    std::cout << "Saved: " << cli.options.output_wav << "\n";
    std::cout << "[timing] ---- native MIGraphX C++ e2e, post-program-load ----\n";
    std::cout << "[timing] program_load: " << result.program_load_seconds * 1000.0 << " ms\n";
    std::cout << "[timing] sample_rf_migraphx: " << result.sample_seconds * 1000.0 << " ms\n";
    std::cout << "[timing] decode_dacvae_migraphx: " << result.decode_seconds * 1000.0 << " ms\n";
    std::cout << "[timing] total_to_decode: " << total << " s\n";
    std::cout << "[timing] bucket: " << bucket_key(result.bucket_seconds) << "s rtf="
              << (total / result.bucket_seconds) << "\n";
    std::cout << "[runtime] forbidden_imports={torch:false, onnxruntime:false, huggingface_hub:false, transformers:false}\n";
    return 0;
  } catch (std::exception const &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
