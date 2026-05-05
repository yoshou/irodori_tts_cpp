#pragma once

#include <filesystem>
#include <vector>

namespace irodori {

void write_pcm16_wav(std::filesystem::path const &path, std::vector<float> const &audio, int sample_rate);

} // namespace irodori
