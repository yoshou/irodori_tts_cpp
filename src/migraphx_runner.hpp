#pragma once

#include "tensor.hpp"

#include <filesystem>
#include <map>
#include <migraphx/migraphx.hpp>
#include <string>
#include <vector>

namespace irodori {

class MigraphxProgram {
public:
  explicit MigraphxProgram(std::filesystem::path const &path);

  std::vector<std::string> parameter_names() const;
  std::vector<size_t> shape_lens(std::string const &name) const;
  DType shape_dtype(std::string const &name) const;
  std::vector<Tensor> run(std::map<std::string, Tensor> const &feed) const;
  void validate_has(std::string const &name, DType dtype, std::vector<size_t> const &shape) const;

private:
  migraphx::shape parameter_shape(std::string const &name) const;
  static DType dtype_from_shape(migraphx::shape const &shape);

  std::filesystem::path path_;
  migraphx::program program_;
  migraphx::program_parameter_shapes params_;
  std::vector<std::string> names_;
  std::vector<std::string> output_param_names_;
};

void hip_check(int status, char const *what);

} // namespace irodori
