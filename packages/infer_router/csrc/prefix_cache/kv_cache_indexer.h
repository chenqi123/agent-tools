#pragma once

#include <vector>
#include <string>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <unordered_map>
#include "indexer_config.h"
#include "chunked_token_processor.h"
#include "longest_prefix_scorer.h"
#include "block_indexer.h"
#include "pod_entry.h"

namespace infer_router {

class KVCacheIndexer {
public:
    KVCacheIndexer(const IndexerConfig& config,
                   ChunkedTokenProcessor* token_processor,
                   LongestPrefixScorer* scorer);

    ~KVCacheIndexer();

    std::vector<BlockHash> ComputeBlockKeysFromTokens(const std::vector<uint32_t>& tokens,
                                                       const std::string& model_name) const;
    std::map<std::string, double> ScoreTokens(const std::vector<uint32_t>& tokens,
                                               const std::string& model_name) const;
    void AddWorker(const std::string& worker_id, const std::string& device_tier,
                   const std::vector<BlockHash>& hashes);
    void RemoveWorker(const std::string& worker_id);
    int GetWorkerCount() const;
    std::vector<std::string> GetAllWorkers() const;
    std::map<std::string, int> MatchLongestPrefix(const std::vector<BlockHash>& hashes) const;

    BlockIndexer& GetBlockIndexer() { return *block_indexer_; }

    void AddSpeculativeEntries(const std::string& request_id,
                               const std::vector<BlockHash>& block_keys,
                               const std::vector<PodEntry>& pod_entries,
                               int ttl_ms);
    void RemoveSpeculativeEntries(const std::string& request_id);

    void InitSpeculativeCache(int ttl_ms);

private:
    void SpeculativeEvictor();

    IndexerConfig config_;
    ChunkedTokenProcessor* token_processor_;
    LongestPrefixScorer* scorer_;
    BlockIndexer* block_indexer_;

    bool owns_token_processor_;
    bool owns_scorer_;

    struct SpeculativeEntry {
        std::vector<BlockHash> block_keys;
        std::vector<PodEntry> pod_entries;
        std::chrono::steady_clock::time_point expiry;
    };

    mutable std::mutex speculative_mu_;
    std::unordered_map<std::string, SpeculativeEntry> speculative_cache_;
    std::chrono::milliseconds speculative_ttl_;
    std::thread evictor_thread_;
    std::atomic<bool> evictor_running_{false};
    std::condition_variable evictor_cv_;
};

KVCacheIndexer* GetGlobalIndexer();
void SetGlobalIndexerConfig(const IndexerConfig& config);
int CreateGlobalKVCacheIndexer(const std::string& config_json);
void DestroyGlobalKVCacheIndexer();

}
