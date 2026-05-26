#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include "indexer_config.h"
#include "token_processor_config.h"

namespace infer_router {

class ChunkedTokenProcessor {
public:
    explicit ChunkedTokenProcessor(const TokenProcessorConfig& config);

    std::vector<BlockHash> TokensToKVBlockKeys(BlockHash parent_key,
                                                const std::vector<uint32_t>& tokens,
                                                const std::string& model_name) const;
    int BlockSize() const;

private:
    BlockHash HashBlock(const std::vector<uint32_t>& tokens, BlockHash prev_hash, const std::string& model_name) const;
    static std::vector<uint8_t> Uint32sToBytes(const std::vector<uint32_t>& tokens);

    TokenProcessorConfig config_;
    int block_size_;
    uint64_t hash_seed_;
};

}
