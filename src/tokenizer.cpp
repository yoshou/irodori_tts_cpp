#include "tokenizer.hpp"

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace irodori {

namespace {

std::vector<size_t> utf8_boundaries(std::string const &s) {
  std::vector<size_t> pos;
  pos.push_back(0);
  for (size_t i = 0; i < s.size();) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t step = 1;
    if ((c & 0x80) == 0) step = 1;
    else if ((c & 0xe0) == 0xc0) step = 2;
    else if ((c & 0xf0) == 0xe0) step = 3;
    else if ((c & 0xf8) == 0xf0) step = 4;
    if (i + step > s.size()) step = 1;
    i += step;
    pos.push_back(i);
  }
  return pos;
}

std::string byte_token_name(unsigned int byte) {
  constexpr char hex[] = "0123456789ABCDEF";
  std::string s = "<0x00>";
  s[3] = hex[(byte >> 4) & 0xf];
  s[4] = hex[byte & 0xf];
  return s;
}

bool starts_with(std::string const &s, std::string const &prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

} // namespace

Tokenizer Tokenizer::from_file(std::filesystem::path const &path, bool add_bos) {
  Json root = load_json(path);
  Tokenizer tok;
  tok.add_bos_ = add_bos;
  auto const &model = root.at("model");
  if (model.at("type").as_string() != "Unigram") {
    throw std::runtime_error("only Unigram tokenizer.json is supported");
  }
  if (auto const *unk = model.find("unk_id"); unk != nullptr && !unk->is_null()) {
    tok.unk_id_ = unk->as_int();
  }
  if (auto const *bf = model.find("byte_fallback"); bf != nullptr && bf->is_bool()) {
    tok.byte_fallback_ = bf->as_bool();
  }

  int id = 0;
  for (Json const &item : model.at("vocab").as_array()) {
    auto const &arr = item.as_array();
    std::string piece = arr.at(0).as_string();
    float score = static_cast<float>(arr.at(1).as_number());
    tok.vocab_.emplace(piece, Piece{id, score});
    tok.token_to_id_[piece] = id;
    tok.max_piece_bytes_ = std::max(tok.max_piece_bytes_, piece.size());
    ++id;
  }

  if (auto const *added = root.find("added_tokens"); added != nullptr && added->is_array()) {
    for (Json const &item : added->as_array()) {
      auto const &obj = item.as_object();
      auto c_it = obj.find("content");
      auto id_it = obj.find("id");
      if (c_it != obj.end() && id_it != obj.end()) {
        tok.token_to_id_[c_it->second.as_string()] = id_it->second.as_int();
      }
    }
  }

  for (unsigned int b = 0; b < 256; ++b) {
    auto it = tok.token_to_id_.find(byte_token_name(b));
    if (it != tok.token_to_id_.end()) tok.byte_token_to_id_[b] = it->second;
  }

  if (auto it = tok.token_to_id_.find("<s>"); it != tok.token_to_id_.end()) tok.bos_id_ = it->second;
  if (auto it = tok.token_to_id_.find("<PAD|LLM-jp>"); it != tok.token_to_id_.end()) {
    tok.pad_id_ = it->second;
  }
  if (tok.add_bos_ && tok.bos_id_ < 0) throw std::runtime_error("tokenizer has no BOS id");
  if (tok.pad_id_ < 0) throw std::runtime_error("tokenizer has no PAD id");
  return tok;
}

std::string Tokenizer::normalize(std::string const &text) const {
  std::string out = "\xE2\x96\x81";
  for (char c : text) {
    if (c == ' ') {
      out += "\xE2\x96\x81";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::vector<int> Tokenizer::byte_fallback(unsigned char byte) const {
  auto it = byte_token_to_id_.find(byte);
  if (it != byte_token_to_id_.end()) return {it->second};
  return {unk_id_};
}

std::vector<int> Tokenizer::encode(std::string const &text) const {
  std::string norm = normalize(text);
  auto boundaries = utf8_boundaries(norm);
  size_t n = boundaries.size() - 1;
  constexpr float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> best(n + 1, neg_inf);
  std::vector<size_t> prev(n + 1, 0);
  std::vector<int> prev_id(n + 1, unk_id_);
  std::vector<bool> prev_byte(n + 1, false);
  best[0] = 0.0f;

  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(best[i])) continue;
    size_t start = boundaries[i];
    for (size_t j = i + 1; j <= n; ++j) {
      size_t end = boundaries[j];
      if (end - start > max_piece_bytes_) break;
      std::string piece = norm.substr(start, end - start);
      auto it = vocab_.find(piece);
      if (it == vocab_.end()) continue;
      float score = best[i] + it->second.score;
      if (score > best[j]) {
        best[j] = score;
        prev[j] = i;
        prev_id[j] = it->second.id;
        prev_byte[j] = false;
      }
    }
    if (!byte_fallback_) continue;
    size_t byte_end = boundaries[i + 1];
    for (size_t b = start; b < byte_end; ++b) {
      unsigned int u = static_cast<unsigned char>(norm[b]);
      auto it = byte_token_to_id_.find(u);
      int fallback_id = it == byte_token_to_id_.end() ? unk_id_ : it->second;
      float score = best[i] - 100.0f - static_cast<float>(b - start) * 0.001f;
      if (score > best[i + 1]) {
        best[i + 1] = score;
        prev[i + 1] = i;
        prev_id[i + 1] = fallback_id;
        prev_byte[i + 1] = true;
      }
    }
  }

  if (!std::isfinite(best[n])) {
    return {unk_id_};
  }

  std::vector<int> ids;
  for (size_t cur = n; cur > 0; cur = prev[cur]) {
    ids.push_back(prev_id[cur]);
    if (prev[cur] == cur) break;
    (void)prev_byte[cur];
  }
  std::reverse(ids.begin(), ids.end());
  return ids;
}

Encoded Tokenizer::encode_fixed(std::string const &text, int max_length) const {
  std::vector<int> ids = encode(text);
  if (add_bos_) ids.insert(ids.begin(), bos_id_);
  if (static_cast<int>(ids.size()) > max_length) ids.resize(static_cast<size_t>(max_length));

  Encoded out;
  out.ids = int64_tensor({1, static_cast<size_t>(max_length)});
  out.mask = bool_tensor({1, static_cast<size_t>(max_length)});
  int64_t *id_ptr = out.ids.data_as<int64_t>();
  uint8_t *mask_ptr = out.mask.data_as<uint8_t>();
  std::fill(id_ptr, id_ptr + max_length, static_cast<int64_t>(pad_id_));
  std::fill(mask_ptr, mask_ptr + max_length, uint8_t{0});
  for (size_t i = 0; i < ids.size(); ++i) {
    id_ptr[i] = static_cast<int64_t>(ids[i]);
    mask_ptr[i] = 1;
  }
  return out;
}

} // namespace irodori
