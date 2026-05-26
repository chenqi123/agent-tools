#pragma once

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <map>
#include <string>
#include <shared_mutex>
#include "indexer_config.h"
#include "lru_cache.h"
#include "pod_entry.h"
#include "speculative_entries.h"

namespace infer_router {

class BlockIndexer {
public:
    explicit BlockIndexer(const IndexerConfig& config);

    void Add(const std::vector<BlockHash>& hashes, const std::string& pod_id, const std::string& device_tier);
    std::vector<PodEntry> Get(BlockHash hash) const;
    std::unordered_map<std::string, std::unordered_set<std::string>> GetByHash(BlockHash hash) const;
    void RemovePod(const std::string& pod_id);
    std::vector<std::string> Pods() const;
    std::map<std::string, int> MatchLongestPrefix(const std::vector<BlockHash>& hashes) const;
    std::map<BlockHash, std::vector<PodEntry>> GetKeyToPods(const std::vector<BlockHash>& hashes) const;
    void AddSpeculativeHash(BlockHash hash, const PodEntry& pod);
    void RemoveSpeculativeEntries(const std::string& request_id, const SpeculativeEntries& entries);

private:
    void RemoveHashFromIndexLocked(BlockHash hash, const std::string& pod_id);

    mutable std::shared_mutex mu_;
    std::unordered_map<BlockHash, std::vector<PodEntry>> hash_to_pods_;
    std::unordered_map<std::string, LRUCache> pod_to_lru_;
    int default_lru_size_;
};

}
