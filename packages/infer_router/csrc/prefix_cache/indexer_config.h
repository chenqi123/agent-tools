#pragma once

#include <string>
#include <vector>
#include <cstdint>

namespace infer_router {

constexpr int kDefaultBlockSizeTokens = 128;
constexpr int kDefaultLRUCapacity = 10000;
constexpr int kMaxPrefixBlocks = 256;

struct IndexerConfig {
    int lru_capacity_per_server = kDefaultLRUCapacity;
    int block_size_tokens = kDefaultBlockSizeTokens;
    int max_prefix_blocks = kMaxPrefixBlocks;
    std::string hash_seed;
    std::string scoring_strategy = "LongestPrefix";
    std::vector<double> medium_weights = {1.0};
    int speculative_ttl = 2000;
};

IndexerConfig DefaultIndexerConfig();

using BlockHash = uint64_t;

}
