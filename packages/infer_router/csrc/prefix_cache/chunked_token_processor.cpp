#include "chunked_token_processor.h"
#include <sstream>
#include <iomanip>

namespace infer_router {

namespace {

uint64_t FNV1a64(const std::string& data) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t FNV1a64(const uint8_t* data, size_t len) {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

ChunkedTokenProcessor::ChunkedTokenProcessor(const TokenProcessorConfig& config)
    : config_(config), block_size_(config.block_size_tokens > 0 ? config.block_size_tokens : kDefaultBlockSizeTokens) {
    std::string seed = config.hash_seed;
    if (seed.empty()) seed = "none";
    hash_seed_ = FNV1a64(seed);
}

std::vector<BlockHash> ChunkedTokenProcessor::TokensToKVBlockKeys(BlockHash parent_key,
                                                                  const std::vector<uint32_t>& tokens,
                                                                  const std::string& model_name) const {
    if (tokens.empty()) return {};

    std::vector<BlockHash> hashes;
    hashes.reserve((tokens.size() + block_size_ - 1) / block_size_);
    BlockHash prev_hash = parent_key;

    for (size_t i = 0; i < tokens.size(); i += block_size_) {
        size_t end = std::min(i + static_cast<size_t>(block_size_), tokens.size());
        std::vector<uint32_t> block_tokens(tokens.begin() + i, tokens.begin() + end);
        BlockHash hash = HashBlock(block_tokens, prev_hash, model_name);
        hashes.push_back(hash);
        prev_hash = hash;
    }

    return hashes;
}

int ChunkedTokenProcessor::BlockSize() const {
    return block_size_;
}

BlockHash ChunkedTokenProcessor::HashBlock(const std::vector<uint32_t>& tokens,
                                            BlockHash prev_hash,
                                            const std::string& model_name) const {
    std::string data;

    data.append(model_name);

    auto bytes = Uint32sToBytes(tokens);
    data.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());

    if (prev_hash != 0) {
        std::string prev_str = std::to_string(prev_hash);
        data.append(prev_str);
    }

    return FNV1a64(reinterpret_cast<const uint8_t*>(data.data()), data.size());
}

std::vector<uint8_t> ChunkedTokenProcessor::Uint32sToBytes(const std::vector<uint32_t>& tokens) {
    std::vector<uint8_t> result(tokens.size() * 4);
    for (size_t i = 0; i < tokens.size(); ++i) {
        result[i * 4] = static_cast<uint8_t>(tokens[i]);
        result[i * 4 + 1] = static_cast<uint8_t>(tokens[i] >> 8);
        result[i * 4 + 2] = static_cast<uint8_t>(tokens[i] >> 16);
        result[i * 4 + 3] = static_cast<uint8_t>(tokens[i] >> 24);
    }
    return result;
}

}
