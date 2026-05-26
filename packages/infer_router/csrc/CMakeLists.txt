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

# 使用 FetchContent 管理第三方依赖
include(FetchContent)

# nlohmann_json - 单头文件版本
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
    DOWNLOAD_NO_EXTRACT TRUE
    DOWNLOAD_DIR ${CMAKE_CURRENT_BINARY_DIR}/third_party/nlohmann_json
)

FetchContent_GetProperties(nlohmann_json)
if(NOT nlohmann_json_POPULATED)
    FetchContent_Populate(nlohmann_json)
endif()

add_library(infer_router STATIC
    # scorers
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
    # prefix_cache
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
    ${nlohmann_json_SOURCE_DIR}
)

target_compile_options(infer_router PRIVATE
    -Wall -Wextra -Wno-unused-parameter
)

add_library(infer_router_shared SHARED
    c_api.cpp
)

target_link_libraries(infer_router_shared PRIVATE infer_router)
target_include_directories(infer_router_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${nlohmann_json_SOURCE_DIR}
)

set_target_properties(infer_router_shared PROPERTIES
    OUTPUT_NAME infer_router
    PREFIX "lib"
)

if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()
