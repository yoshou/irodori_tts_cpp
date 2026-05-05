#include "migraphx_runner.hpp"

#include <algorithm>
#include <cstring>
#include <hip/hip_runtime.h>
#include <memory>
#include <stdexcept>

namespace irodori {

void hip_check(int status, char const *what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(static_cast<hipError_t>(status)));
  }
}

namespace {

struct DeviceBuffer {
  void *ptr = nullptr;
  size_t bytes = 0;
  explicit DeviceBuffer(size_t nbytes) : bytes(nbytes) {
    hip_check(hipMalloc(&ptr, bytes), "hipMalloc");
  }
  DeviceBuffer(DeviceBuffer const &) = delete;
  DeviceBuffer &operator=(DeviceBuffer const &) = delete;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
};

bool starts_with(std::string const &s, std::string const &prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

std::string dtype_name(DType dtype) {
  switch (dtype) {
  case DType::Float32: return "float32";
  case DType::Int64: return "int64";
  case DType::Bool: return "bool";
  }
  return "unknown";
}

} // namespace

MigraphxProgram::MigraphxProgram(std::filesystem::path const &path)
    : path_(path), program_(migraphx::load(path.string().c_str())), params_(program_.get_parameter_shapes()) {
  for (auto const *name : params_.names()) {
    names_.emplace_back(name);
  }
  std::sort(names_.begin(), names_.end());
  for (auto const &name : names_) {
    if (starts_with(name, "main:#output_")) output_param_names_.push_back(name);
  }
}

std::vector<std::string> MigraphxProgram::parameter_names() const { return names_; }

migraphx::shape MigraphxProgram::parameter_shape(std::string const &name) const {
  if (std::find(names_.begin(), names_.end(), name) == names_.end()) {
    throw std::runtime_error(path_.string() + " has no parameter " + name);
  }
  return params_[name.c_str()];
}

DType MigraphxProgram::dtype_from_shape(migraphx::shape const &shape) {
  switch (shape.type()) {
  case migraphx_shape_float_type: return DType::Float32;
  case migraphx_shape_int64_type: return DType::Int64;
  case migraphx_shape_bool_type: return DType::Bool;
  default: throw std::runtime_error("unsupported MIGraphX dtype");
  }
}

std::vector<size_t> MigraphxProgram::shape_lens(std::string const &name) const {
  return parameter_shape(name).lengths();
}

DType MigraphxProgram::shape_dtype(std::string const &name) const {
  return dtype_from_shape(parameter_shape(name));
}

void MigraphxProgram::validate_has(std::string const &name, DType dtype, std::vector<size_t> const &shape) const {
  DType got_dtype = shape_dtype(name);
  auto got_shape = shape_lens(name);
  if (got_dtype != dtype || got_shape != shape) {
    throw std::runtime_error(path_.string() + " parameter " + name + " expected " +
                             dtype_name(dtype) + " shape mismatch");
  }
}

std::vector<Tensor> MigraphxProgram::run(std::map<std::string, Tensor> const &feed) const {
  migraphx::program_parameters run_params;
  std::vector<std::unique_ptr<DeviceBuffer>> buffers;
  buffers.reserve(names_.size());

  for (auto const &[name, tensor] : feed) {
    auto shape = parameter_shape(name);
    DType expected = dtype_from_shape(shape);
    if (expected != tensor.dtype) throw std::runtime_error("dtype mismatch for " + name);
    if (shape.lengths() != tensor.shape) throw std::runtime_error("shape mismatch for " + name);
    auto buf = std::make_unique<DeviceBuffer>(shape.bytes());
    hip_check(hipMemcpy(buf->ptr, tensor.bytes.data(), tensor.bytes.size(), hipMemcpyHostToDevice), "hipMemcpy H2D");
    run_params.add(name.c_str(), migraphx::argument(shape, buf->ptr));
    buffers.push_back(std::move(buf));
  }

  for (auto const &name : output_param_names_) {
    if (feed.find(name) != feed.end()) continue;
    auto shape = parameter_shape(name);
    auto buf = std::make_unique<DeviceBuffer>(shape.bytes());
    hip_check(hipMemset(buf->ptr, 0, shape.bytes()), "hipMemset output");
    run_params.add(name.c_str(), migraphx::argument(shape, buf->ptr));
    buffers.push_back(std::move(buf));
  }

  for (auto const &name : names_) {
    bool present = feed.find(name) != feed.end() ||
                   std::find(output_param_names_.begin(), output_param_names_.end(), name) != output_param_names_.end();
    if (!present) throw std::runtime_error("missing MIGraphX input " + name + " for " + path_.string());
  }

  migraphx::arguments outputs = program_.eval(run_params);
  hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");

  std::vector<Tensor> host;
  host.reserve(outputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    migraphx::argument arg = outputs[i];
    migraphx::shape shape = arg.get_shape();
    Tensor t;
    t.dtype = dtype_from_shape(shape);
    t.shape = shape.lengths();
    t.bytes.resize(shape.bytes());
    hip_check(hipMemcpy(t.bytes.data(), arg.data(), shape.bytes(), hipMemcpyDeviceToHost), "hipMemcpy D2H");
    host.push_back(std::move(t));
  }
  return host;
}

} // namespace irodori
