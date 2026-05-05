#include "wav_writer.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace irodori {

namespace {

void write_u16(std::ofstream &out, uint16_t v) {
  char b[2] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
  out.write(b, 2);
}

void write_u32(std::ofstream &out, uint32_t v) {
  char b[4] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff),
               static_cast<char>((v >> 16) & 0xff), static_cast<char>((v >> 24) & 0xff)};
  out.write(b, 4);
}

} // namespace

void write_pcm16_wav(std::filesystem::path const &path, std::vector<float> const &audio, int sample_rate) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("failed to write WAV: " + path.string());
  uint32_t data_bytes = static_cast<uint32_t>(audio.size() * sizeof(int16_t));
  uint32_t riff_size = 36 + data_bytes;
  out.write("RIFF", 4);
  write_u32(out, riff_size);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  write_u32(out, 16);
  write_u16(out, 1);
  write_u16(out, 1);
  write_u32(out, static_cast<uint32_t>(sample_rate));
  write_u32(out, static_cast<uint32_t>(sample_rate * 2));
  write_u16(out, 2);
  write_u16(out, 16);
  out.write("data", 4);
  write_u32(out, data_bytes);
  for (float v : audio) {
    float clamped = std::clamp(v, -1.0f, 1.0f);
    int sample = static_cast<int>(clamped * 32767.0f);
    if (clamped <= -1.0f) sample = -32768;
    int16_t s = static_cast<int16_t>(sample);
    write_u16(out, static_cast<uint16_t>(s));
  }
}

} // namespace irodori
