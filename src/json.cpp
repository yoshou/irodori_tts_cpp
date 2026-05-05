#include "json.hpp"

#include <charconv>
#include <fstream>
#include <sstream>

namespace irodori {

namespace {

class Parser {
public:
  explicit Parser(std::string_view text) : text_(text) {}

  Json parse() {
    skip_ws();
    Json value = parse_value();
    skip_ws();
    if (pos_ != text_.size()) {
      fail("trailing JSON input");
    }
    return value;
  }

private:
  [[noreturn]] void fail(std::string const &message) const {
    throw std::runtime_error("JSON parse error at byte " + std::to_string(pos_) + ": " + message);
  }

  char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
  char get() {
    if (pos_ >= text_.size()) fail("unexpected end of input");
    return text_[pos_++];
  }
  void expect(char c) {
    if (get() != c) fail(std::string("expected '") + c + "'");
  }
  void skip_ws() {
    while (pos_ < text_.size()) {
      char c = text_[pos_];
      if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
      ++pos_;
    }
  }

  Json parse_value() {
    skip_ws();
    switch (peek()) {
    case 'n': return parse_literal("null", Json(nullptr));
    case 't': return parse_literal("true", Json(true));
    case 'f': return parse_literal("false", Json(false));
    case '"': return Json(parse_string());
    case '[': return Json(parse_array());
    case '{': return Json(parse_object());
    default: return Json(parse_number());
    }
  }

  Json parse_literal(std::string_view lit, Json value) {
    if (text_.substr(pos_, lit.size()) != lit) fail("invalid literal");
    pos_ += lit.size();
    return value;
  }

  static void append_utf8(std::string &out, uint32_t cp) {
    if (cp <= 0x7f) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
      out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
      out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }

  uint32_t parse_hex4() {
    uint32_t cp = 0;
    for (int i = 0; i < 4; ++i) {
      char c = get();
      cp <<= 4;
      if (c >= '0' && c <= '9') cp += static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') cp += static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') cp += static_cast<uint32_t>(c - 'A' + 10);
      else fail("invalid unicode escape");
    }
    return cp;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      char c = get();
      if (c == '"') break;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      char esc = get();
      switch (esc) {
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      case 'u': {
        uint32_t cp = parse_hex4();
        if (cp >= 0xd800 && cp <= 0xdbff && text_.substr(pos_, 2) == "\\u") {
          pos_ += 2;
          uint32_t lo = parse_hex4();
          if (lo >= 0xdc00 && lo <= 0xdfff) {
            cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
          }
        }
        append_utf8(out, cp);
        break;
      }
      default: fail("invalid string escape");
      }
    }
    return out;
  }

  Json::array parse_array() {
    expect('[');
    Json::array values;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      return values;
    }
    while (true) {
      values.push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']') break;
      if (c != ',') fail("expected ',' or ']'");
    }
    return values;
  }

  Json::object parse_object() {
    expect('{');
    Json::object obj;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return obj;
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      obj.emplace(std::move(key), parse_value());
      skip_ws();
      char c = get();
      if (c == '}') break;
      if (c != ',') fail("expected ',' or '}'");
    }
    return obj;
  }

  double parse_number() {
    size_t start = pos_;
    if (peek() == '-') ++pos_;
    while (peek() >= '0' && peek() <= '9') ++pos_;
    if (peek() == '.') {
      ++pos_;
      while (peek() >= '0' && peek() <= '9') ++pos_;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++pos_;
      if (peek() == '+' || peek() == '-') ++pos_;
      while (peek() >= '0' && peek() <= '9') ++pos_;
    }
    double value = 0.0;
    auto first = text_.data() + start;
    auto last = text_.data() + pos_;
    auto [ptr, ec] = std::from_chars(first, last, value);
    if (ec != std::errc() || ptr != last) fail("invalid number");
    return value;
  }

  std::string_view text_;
  size_t pos_ = 0;
};

} // namespace

bool Json::as_bool() const {
  if (!is_bool()) throw std::runtime_error("JSON value is not a bool");
  return std::get<bool>(value_);
}

double Json::as_number() const {
  if (!is_number()) throw std::runtime_error("JSON value is not a number");
  return std::get<double>(value_);
}

int Json::as_int() const { return static_cast<int>(as_number()); }

std::string const &Json::as_string() const {
  if (!is_string()) throw std::runtime_error("JSON value is not a string");
  return std::get<std::string>(value_);
}

Json::array const &Json::as_array() const {
  if (!is_array()) throw std::runtime_error("JSON value is not an array");
  return std::get<array>(value_);
}

Json::object const &Json::as_object() const {
  if (!is_object()) throw std::runtime_error("JSON value is not an object");
  return std::get<object>(value_);
}

Json const &Json::at(std::string const &key) const {
  auto const *ptr = find(key);
  if (ptr == nullptr) throw std::runtime_error("missing JSON key: " + key);
  return *ptr;
}

Json const *Json::find(std::string const &key) const {
  auto const &obj = as_object();
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

Json parse_json(std::string_view text) { return Parser(text).parse(); }

std::string read_text_file(std::filesystem::path const &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("failed to open " + path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

Json load_json(std::filesystem::path const &path) { return parse_json(read_text_file(path)); }

} // namespace irodori
