cmake_minimum_required(VERSION 3.16)
project(infer_router_csrc VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -DDEBUG")

include(FetchContent)

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
    DOWNLOAD_NO_EXTRACT TRUE
    DOWNLOAD_DIR ${CMAKE_CURRENT_BINARY_DIR}/third_party/nlohmann_json
)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
    DOWNLOAD_DIR ${CMAKE_CURRENT_BINARY_DIR}/third_party/googletest
)

FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.1
)

FetchContent_GetProperties(nlohmann_json)
if(NOT nlohmann_json_POPULATED)
    FetchContent_Populate(nlohmann_json)
endif()

FetchContent_GetProperties(googletest)
if(NOT googletest_POPULATED)
    FetchContent_Populate(googletest)
    add_subdirectory(${googletest_SOURCE_DIR} ${googletest_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

FetchContent_GetProperties(pybind11)
if(NOT pybind11_POPULATED)
    FetchContent_Populate(pybind11)
    add_subdirectory(${pybind11_SOURCE_DIR} ${pybind11_BINARY_DIR})
endif()

add_library(infer_router STATIC
    scorers/latency_config.cpp
    scorers/scorer_category.cpp
    scorers/scorer_utils.cpp
    scorers/queue_depth_scorer.cpp
    scorers/load_aware_scorer.cpp
    scorers/kv_cache_utilization_scorer.cpp
    scorers/context_length_aware_scorer.cpp
    scorers/lora_affinity_scorer.cpp
    scorers/no_hit_lru_scorer.cpp
    scorers/prefix_cache_scorer.cpp
    scorers/running_requests_scorer.cpp
    scorers/session_affinity_scorer.cpp
    scorers/token_load_scorer.cpp
    scorers/latency_scorer.cpp
    scorers/precise_prefix_cache_scorer.cpp
    scorers/default_scorer.cpp
    scorers/composite_scorer.cpp
    prefix_cache/indexer_config.cpp
    prefix_cache/token_processor_config.cpp
    prefix_cache/kv_block_scorer_config.cpp
    prefix_cache/lru_cache.cpp
    prefix_cache/block_indexer.cpp
    prefix_cache/chunked_token_processor.cpp
    prefix_cache/longest_prefix_scorer.cpp
    prefix_cache/kv_cache_indexer.cpp
)

target_include_directories(infer_router PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${nlohmann_json_SOURCE_DIR}
)

target_compile_options(infer_router PRIVATE
    -Wall -Wextra -Wno-unused-parameter
)

add_library(infer_router_shared SHARED
    api/c_api.cpp
)

target_link_libraries(infer_router_shared PRIVATE infer_router)
target_include_directories(infer_router_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${nlohmann_json_SOURCE_DIR}
)

set_target_properties(infer_router_shared PROPERTIES
    OUTPUT_NAME infer_router
    PREFIX "lib"
)

pybind11_add_module(infer_router_python
    bindings/python_bindings.cpp
)

target_link_libraries(infer_router_python PRIVATE
    -Wl,--whole-archive
    infer_router
    -Wl,--no-whole-archive
)
target_include_directories(infer_router_python PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/scorers
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${nlohmann_json_SOURCE_DIR}
    ${pybind11_SOURCE_DIR}/include
)

set_target_properties(infer_router_python PROPERTIES
    OUTPUT_NAME infer_router_python
    PREFIX ""
)

if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
