cmake_minimum_required(VERSION 3.20)
project(gecko_cpp VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
  enable_language(OBJCXX)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
endif()

option(GECKO_ENABLE_METAL "Enable Apple Metal backend on macOS" ON)
option(GECKO_ENABLE_ACCELERATE "Enable Apple Accelerate BLAS on macOS" ON)
option(GECKO_ENABLE_AVX2 "Enable x86_64 AVX2/FMA/F16C optimizations" ON)
option(GECKO_BUILD_TESTS "Build Gecko unit and integration tests" ON)
option(GECKO_BUILD_CLI "Build Gecko CLI executable" ON)
option(GECKO_BUILD_SERVER "Build Gecko HTTP inference server" ON)
option(GECKO_BUILD_BENCHMARKS "Build Gecko benchmark suite" ON)
option(GECKO_BUILD_NODE_ADDON "Build Node-API native addon if node_api.h is found" ON)

find_package(Threads REQUIRED)
find_package(SQLite3 QUIET)

# Milestone 1-7 full engine sources
set(GECKO_SOURCES
  src/core/core.cpp
  src/memory/memory.cpp
  src/tensor/tensor.cpp
  src/tensor/ops_cpu.cpp
  src/quantization/quantization.cpp
  src/formats/gguf/gguf.cpp
  src/formats/safetensors/safetensors.cpp
  src/tokenizer/tokenizer.cpp
  src/cache/kv_cache.cpp
  src/attention/attention.cpp
  src/sampling/sampling.cpp
  src/models/qwen2.cpp
  src/models/registry.cpp
  src/transformer/transformer.cpp
  src/hardware/backend.cpp
  src/hardware/cpu/cpu_backend.cpp
  src/hardware/cuda/cuda_backend.cpp
  src/hardware/vulkan/vulkan_backend.cpp
  src/telemetry/telemetry.cpp
  src/scheduler/scheduler.cpp
  src/generation/generation.cpp
  src/sql/sql_engine.cpp
  src/api/c_api.cpp
  src/api/model_manager.cpp
)

if(APPLE AND GECKO_ENABLE_METAL)
  list(APPEND GECKO_SOURCES src/hardware/metal/metal_backend.mm)
endif()

add_library(gecko SHARED ${GECKO_SOURCES})
add_library(gecko_static STATIC ${GECKO_SOURCES})
set_target_properties(gecko_static PROPERTIES POSITION_INDEPENDENT_CODE ON)

foreach(tgt gecko gecko_static)
  target_include_directories(${tgt}
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>
  )
  target_link_libraries(${tgt} PUBLIC Threads::Threads)

  if(WIN32)
    target_link_libraries(${tgt} PRIVATE ws2_32)
    target_compile_definitions(${tgt} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()

  if(SQLite3_FOUND)
    target_link_libraries(${tgt} PRIVATE SQLite3::SQLite3)
    target_compile_definitions(${tgt} PRIVATE GECKO_HAS_SQLITE3=1)
  else()
    target_compile_definitions(${tgt} PRIVATE GECKO_HAS_SQLITE3=0)
  endif()

  if(APPLE)
    if(GECKO_ENABLE_METAL)
      find_library(METAL_FRAMEWORK Metal)
      find_library(FOUNDATION_FRAMEWORK Foundation)
      if(METAL_FRAMEWORK AND FOUNDATION_FRAMEWORK)
        target_link_libraries(${tgt} PRIVATE ${METAL_FRAMEWORK} ${FOUNDATION_FRAMEWORK})
        target_compile_definitions(${tgt} PUBLIC GECKO_HAS_METAL=1)
      endif()
    endif()
    if(GECKO_ENABLE_ACCELERATE)
      find_library(ACCELERATE_FRAMEWORK Accelerate)
      if(ACCELERATE_FRAMEWORK)
        target_link_libraries(${tgt} PRIVATE ${ACCELERATE_FRAMEWORK})
        target_compile_definitions(${tgt} PRIVATE GECKO_HAS_ACCELERATE=1)
      endif()
    endif()
  endif()

  set(GECKO_TARGET_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
  if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
      set(GECKO_TARGET_ARCH "arm64")
    elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
      set(GECKO_TARGET_ARCH "x86_64")
    elseif(CMAKE_OSX_ARCHITECTURES MATCHES ";")
      set(GECKO_TARGET_ARCH "universal")
    endif()
  endif()

  if(GECKO_TARGET_ARCH MATCHES "x86_64|AMD64|amd64" AND GECKO_ENABLE_AVX2)
    if(MSVC)
      target_compile_options(${tgt} PRIVATE /arch:AVX2)
    else()
      target_compile_options(${tgt} PRIVATE -mavx2 -mfma -mf16c)
    endif()
    target_compile_definitions(${tgt} PUBLIC GECKO_ARCH_X86_64=1 GECKO_COMPILE_AVX2=1)
  elseif(GECKO_TARGET_ARCH MATCHES "arm64|aarch64|ARM64")
    target_compile_definitions(${tgt} PUBLIC GECKO_ARCH_ARM64=1)
  endif()

  if(NOT MSVC)
    target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic)
  else()
    target_compile_options(${tgt} PRIVATE /W4)
  endif()
endforeach()

set_target_properties(gecko PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0)
target_compile_definitions(gecko PRIVATE GECKO_BUILD_SHARED=1)
target_compile_definitions(gecko_static PUBLIC GECKO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(gecko PUBLIC GECKO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

if(GECKO_BUILD_SERVER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/server/server.cpp")
  add_library(gecko_http STATIC server/server.cpp)
  target_include_directories(gecko_http PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/server)
  target_link_libraries(gecko_http PUBLIC gecko_static Threads::Threads)
  if(WIN32)
    target_link_libraries(gecko_http PRIVATE ws2_32)
    target_compile_definitions(gecko_http PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
endif()

if(GECKO_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cli/main.cpp")
  add_executable(gecko-cli cli/main.cpp)
  set_target_properties(gecko-cli PROPERTIES OUTPUT_NAME "gecko")
  target_link_libraries(gecko-cli PRIVATE gecko_static)
  if(TARGET gecko_http)
    target_link_libraries(gecko-cli PRIVATE gecko_http)
  endif()
endif()

if(GECKO_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench.cpp")
  add_executable(gecko-bench benchmarks/bench.cpp)
  set_target_properties(gecko-bench PROPERTIES OUTPUT_NAME "gecko-bench")
  target_link_libraries(gecko-bench PRIVATE gecko_static)
endif()

if(GECKO_BUILD_NODE_ADDON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bindings/node/gecko_napi.cpp")
  find_path(NODE_API_INCLUDE_DIR node_api.h
    PATHS /usr/local/include/node /opt/homebrew/include/node /usr/include/node
  )
  if(NODE_API_INCLUDE_DIR)
    add_library(gecko_node SHARED bindings/node/gecko_napi.cpp)
    target_include_directories(gecko_node PRIVATE ${NODE_API_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(gecko_node PRIVATE gecko_static)
    set_target_properties(gecko_node PROPERTIES
      PREFIX ""
      SUFFIX ".node"
      OUTPUT_NAME "gecko_node"
    )
    if(APPLE)
      target_link_options(gecko_node PRIVATE -undefined dynamic_lookup)
    endif()
  endif()
endif()

if(GECKO_BUILD_TESTS)
  enable_testing()
  file(GLOB GECKO_TEST_FILES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
  foreach(test_file ${GECKO_TEST_FILES})
    get_filename_component(test_name ${test_file} NAME_WE)
    add_executable(${test_name} ${test_file})
    # The integration tests use assert() for checks with side effects. Keep
    # those checks active when CI builds the Release configuration.
    if(MSVC)
      target_compile_options(${test_name} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${test_name} PRIVATE -UNDEBUG)
    endif()
    target_link_libraries(${test_name} PRIVATE gecko_static)
    if(TARGET gecko_http)
      target_link_libraries(${test_name} PRIVATE gecko_http)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endif()
