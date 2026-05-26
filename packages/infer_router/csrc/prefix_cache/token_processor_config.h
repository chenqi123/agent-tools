#pragma once

#include <string>
#include "indexer_config.h"

namespace infer_router {

struct TokenProcessorConfig {
    int block_size_tokens = kDefaultBlockSizeTokens;
    std::string hash_seed;
};

TokenProcessorConfig DefaultTokenProcessorConfig();

}
