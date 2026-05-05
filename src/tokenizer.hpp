#pragma once

#include "tensor.hpp"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace irodori {

struct Encoded {
  Tensor ids;
  Tensor mask;
};

class Tokenizer {
public:
  static Tokenizer from_file(std::filesystem::path const &path, bool add_bos);
  Encoded encode_fixed(std::string const &text, int max_length) const;

  int bos_id() const { return bos_id_; }
  int pad_id() const { return pad_id_; }

private:
  struct Piece {
    int id = 0;
    float score = 0.0f;
  };

  std::vector<int> encode(std::string const &text) const;
  std::string normalize(std::string const &text) const;
  std::vector<int> byte_fallback(unsigned char byte) const;

  std::unordered_map<std::string, Piece> vocab_;
  std::unordered_map<std::string, int> token_to_id_;
  std::unordered_map<unsigned int, int> byte_token_to_id_;
  size_t max_piece_bytes_ = 0;
  int unk_id_ = 0;
  int bos_id_ = 1;
  int pad_id_ = 4;
  bool add_bos_ = true;
  bool byte_fallback_ = true;
};

} // namespace irodori
