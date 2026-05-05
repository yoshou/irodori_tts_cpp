#include "manifest.hpp"
#include "tokenizer.hpp"
#include "wav_writer.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace irodori;

int main(int argc, char **argv) {
  std::filesystem::path root = argc > 1 ? argv[1] : "artifacts/irodori-500m-v2-voicedesign-test";
  Manifest manifest = load_manifest(root);
  assert(manifest.sample_rate == 48000);
  assert(manifest.bucket(1.0).samples == 48000);
  assert(manifest.bucket(30.0).samples == 1440000);

  Tokenizer tok = Tokenizer::from_file(root / "tokenizer/llm-jp-3-150m/tokenizer.json", true);
  Encoded text = tok.encode_fixed("テストです。", manifest.text_len);
  auto const *ids = text.ids.data_as<int64_t>();
  auto const *mask = text.mask.data_as<uint8_t>();
  assert(ids[0] == 1);
  assert(ids[1] == 43417);
  assert(ids[2] == 78439);
  assert(ids[3] == 4);
  assert(mask[0] == 1 && mask[1] == 1 && mask[2] == 1 && mask[3] == 0);

  Encoded cap = tok.encode_fixed("落ち着いた女性の声", manifest.caption_len);
  auto const *cap_ids = cap.ids.data_as<int64_t>();
  assert(cap_ids[0] == 1);
  assert(cap_ids[1] == 52927);
  assert(cap_ids[2] == 30168);
  assert(cap_ids[3] == 55116);
  assert(cap_ids[4] == 68780);
  assert(cap_ids[5] == 99159);

  std::filesystem::path wav = std::filesystem::temp_directory_path() / "irodori_tts_cpp_test.wav";
  write_pcm16_wav(wav, std::vector<float>(480, 0.0f), 48000);
  std::ifstream in(wav, std::ios::binary);
  assert(in.good());
  std::cout << "irodori_tts_tests passed\n";
  return 0;
}
