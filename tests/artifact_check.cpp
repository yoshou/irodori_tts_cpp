#include "manifest.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace irodori;

namespace {

void require_file(std::filesystem::path const &p) {
  if (!std::filesystem::is_regular_file(p)) throw std::runtime_error("missing file: " + p.string());
}

void forbid_file(std::filesystem::path const &p) {
  if (std::filesystem::exists(p)) throw std::runtime_error("unexpected file: " + p.string());
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::filesystem::path root = argc > 1 ? argv[1] : "artifacts/irodori-500m-v2-voicedesign-test";
    Manifest manifest = load_manifest(root);
    require_file(root / "manifest.json");
    require_file(root / "tokenizer/llm-jp-3-150m/tokenizer.json");
    require_file(manifest.context_onnx);
    require_file(manifest.context_onnx.string() + ".data");
    require_file(manifest.context_mxr);
    for (auto const &[_, b] : manifest.buckets) {
      require_file(b.rfdit_step_onnx);
      require_file(b.rfdit_step_onnx.string() + ".data");
      require_file(b.rfdit_step_mxr);
      require_file(b.dacvae_onnx);
      require_file(b.dacvae_onnx.string() + ".data");
      require_file(b.dacvae_mxr);
    }
    forbid_file(root / "rfdit_context.onnx");
    forbid_file(root / "rfdit_context.onnx.data");
    forbid_file(root / "rfdit_step.onnx");
    forbid_file(root / "rfdit_step.onnx.data");
    forbid_file(root / "migraphx/rfdit_context.mxr");
    forbid_file(root / "migraphx/rfdit_step.mxr");
    std::cout << "artifact check passed\n";
    return 0;
  } catch (std::exception const &e) {
    std::cerr << "artifact check failed: " << e.what() << "\n";
    return 1;
  }
}
