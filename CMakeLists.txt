cmake_minimum_required(VERSION 3.22)

set(ROCM_ROOT "/opt/rocm-7.2.2" CACHE PATH "ROCm installation root")
set(CMAKE_HIP_COMPILER "${ROCM_ROOT}/lib/llvm/bin/clang++" CACHE FILEPATH "HIP compiler")
set(CMAKE_HIP_PLATFORM amd CACHE STRING "HIP platform")

project(irodori_tts_cpp LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

add_library(irodori_core
  src/json.cpp
  src/tensor.cpp
  src/manifest.cpp
  src/tokenizer.cpp
  src/migraphx_runner.cpp
  src/torch_rocm_rng.hip
  src/sampler.cpp
  src/wav_writer.cpp
)

target_include_directories(irodori_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${ROCM_ROOT}/include
)

target_link_directories(irodori_core PUBLIC
  ${ROCM_ROOT}/lib
  ${ROCM_ROOT}/lib/migraphx/lib
)

target_link_libraries(irodori_core PUBLIC
  ${ROCM_ROOT}/lib/libmigraphx_c.so
  ${ROCM_ROOT}/lib/libamdhip64.so
  ${ROCM_ROOT}/lib/libhiprand.so
)

target_compile_options(irodori_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall -Wextra>
)
target_compile_definitions(irodori_core PUBLIC __HIP_PLATFORM_AMD__=1)

add_executable(irodori_tts src/main.cpp)
target_link_libraries(irodori_tts PRIVATE irodori_core)

add_executable(irodori_tts_tests tests/test_main.cpp)
target_link_libraries(irodori_tts_tests PRIVATE irodori_core)

add_executable(irodori_artifact_check tests/artifact_check.cpp)
target_link_libraries(irodori_artifact_check PRIVATE irodori_core)

add_executable(irodori_rng_check tests/rng_check.cpp)
target_link_libraries(irodori_rng_check PRIVATE irodori_core)
