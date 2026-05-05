#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace irodori {

class Json {
public:
  using array = std::vector<Json>;
  using object = std::map<std::string, Json>;

  Json() = default;
  Json(std::nullptr_t) : value_(nullptr) {}
  Json(bool v) : value_(v) {}
  Json(double v) : value_(v) {}
  Json(std::string v) : value_(std::move(v)) {}
  Json(array v) : value_(std::move(v)) {}
  Json(object v) : value_(std::move(v)) {}

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
  bool is_bool() const { return std::holds_alternative<bool>(value_); }
  bool is_number() const { return std::holds_alternative<double>(value_); }
  bool is_string() const { return std::holds_alternative<std::string>(value_); }
  bool is_array() const { return std::holds_alternative<array>(value_); }
  bool is_object() const { return std::holds_alternative<object>(value_); }

  bool as_bool() const;
  double as_number() const;
  int as_int() const;
  std::string const &as_string() const;
  array const &as_array() const;
  object const &as_object() const;

  Json const &at(std::string const &key) const;
  Json const *find(std::string const &key) const;
  bool contains(std::string const &key) const { return find(key) != nullptr; }

private:
  std::variant<std::nullptr_t, bool, double, std::string, array, object> value_{nullptr};
};

Json parse_json(std::string_view text);
Json load_json(std::filesystem::path const &path);
std::string read_text_file(std::filesystem::path const &path);

} // namespace irodori
