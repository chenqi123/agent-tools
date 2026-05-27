#include "kv_cache_indexer.h"
#include <json.hpp>

namespace infer_router {

using json = nlohmann::json;

namespace {

static KVCacheIndexer* g_global_indexer = nullptr;
static IndexerConfig g_global_config;

} // namespace

KVCacheIndexer::KVCacheIndexer(const IndexerConfig& config,
                               ChunkedTokenProcessor* token_processor,
                               LongestPrefixScorer* scorer)
    : config_(config),
      token_processor_(token_processor ? token_processor : [&config]() {
          TokenProcessorConfig tpc;
          tpc.block_size_tokens = config.block_size_tokens;
          tpc.hash_seed = config.hash_seed;
          return new ChunkedTokenProcessor(tpc);
      }()),
      scorer_(scorer ? scorer : new LongestPrefixScorer(DefaultKVBlockScorerConfig())),
      block_indexer_(new BlockIndexer(config)),
      owns_token_processor_(!token_processor),
      owns_scorer_(!scorer),
      speculative_ttl_(2000) {}

KVCacheIndexer::~KVCacheIndexer() {
    {
        std::unique_lock lock(speculative_mu_);
        evictor_running_ = false;
    }
    evictor_cv_.notify_all();
    if (evictor_thread_.joinable()) {
        evictor_thread_.join();
    }

    if (owns_token_processor_) delete token_processor_;
    if (owns_scorer_) delete scorer_;
    delete block_indexer_;
}

std::vector<BlockHash> KVCacheIndexer::ComputeBlockKeysFromTokens(
    const std::vector<uint32_t>& tokens,
    const std::string& model_name) const {
    return token_processor_->TokensToKVBlockKeys(0, tokens, model_name);
}

std::map<std::string, double> KVCacheIndexer::ScoreTokens(
    const std::vector<uint32_t>& tokens,
    const std::string& model_name) const {
    auto keys = ComputeBlockKeysFromTokens(tokens, model_name);
    auto key_to_pods = block_indexer_->GetKeyToPods(keys);
    return scorer_->Score(keys, key_to_pods);
}

void KVCacheIndexer::AddWorker(const std::string& worker_id, const std::string& device_tier,
                                const std::vector<BlockHash>& hashes) {
    block_indexer_->Add(hashes, worker_id, device_tier);
}

void KVCacheIndexer::RemoveWorker(const std::string& worker_id) {
    block_indexer_->RemovePod(worker_id);
}

int KVCacheIndexer::GetWorkerCount() const {
    return static_cast<int>(block_indexer_->Pods().size());
}

std::vector<std::string> KVCacheIndexer::GetAllWorkers() const {
    return block_indexer_->Pods();
}

std::map<std::string, int> KVCacheIndexer::MatchLongestPrefix(const std::vector<BlockHash>& hashes) const {
    return block_indexer_->MatchLongestPrefix(hashes);
}

void KVCacheIndexer::InitSpeculativeCache(int ttl_ms) {
    std::unique_lock lock(speculative_mu_);
    speculative_ttl_ = std::chrono::milliseconds(ttl_ms > 0 ? ttl_ms : 2000);
    if (!evictor_running_) {
        evictor_running_ = true;
        evictor_thread_ = std::thread(&KVCacheIndexer::SpeculativeEvictor, this);
    }
}

void KVCacheIndexer::AddSpeculativeEntries(const std::string& request_id,
                                            const std::vector<BlockHash>& block_keys,
                                            const std::vector<PodEntry>& pod_entries,
                                            int ttl_ms) {
    std::unique_lock lock(speculative_mu_);
    if (!evictor_running_) {
        InitSpeculativeCache(ttl_ms);
    }

    SpeculativeEntry entry;
    entry.block_keys = block_keys;
    entry.pod_entries = pod_entries;
    entry.expiry = std::chrono::steady_clock::now() + speculative_ttl_;
    speculative_cache_[request_id] = std::move(entry);

    for (BlockHash hash : block_keys) {
        for (const auto& pod : pod_entries) {
            block_indexer_->AddSpeculativeHash(hash, pod);
        }
    }
}

void KVCacheIndexer::RemoveSpeculativeEntries(const std::string& request_id) {
    std::unique_lock lock(speculative_mu_);
    auto it = speculative_cache_.find(request_id);
    if (it != speculative_cache_.end()) {
        SpeculativeEntries entries;
        entries.block_keys = it->second.block_keys;
        entries.pod_entries = it->second.pod_entries;
        speculative_cache_.erase(it);
        lock.unlock();
        block_indexer_->RemoveSpeculativeEntries(request_id, entries);
    }
}

void KVCacheIndexer::SpeculativeEvictor() {
    while (evictor_running_) {
        std::unique_lock lock(speculative_mu_);
        if (evictor_cv_.wait_for(lock, std::chrono::milliseconds(500),
                                  [this] { return !evictor_running_; })) {
            break;
        }

        auto now = std::chrono::steady_clock::now();
        std::vector<std::pair<std::string, SpeculativeEntries>> expired;
        for (auto it = speculative_cache_.begin(); it != speculative_cache_.end();) {
            if (now >= it->second.expiry) {
                SpeculativeEntries entries;
                entries.block_keys = it->second.block_keys;
                entries.pod_entries = it->second.pod_entries;
                expired.emplace_back(it->first, std::move(entries));
                it = speculative_cache_.erase(it);
            } else {
                ++it;
            }
        }

        lock.unlock();
        for (const auto& [req_id, entries] : expired) {
            block_indexer_->RemoveSpeculativeEntries(req_id, entries);
        }
    }
}

KVCacheIndexer* GetGlobalIndexer() {
    return g_global_indexer;
}

void SetGlobalIndexerConfig(const IndexerConfig& config) {
    g_global_config = config;
}

int CreateGlobalKVCacheIndexer(const std::string& config_json) {
    if (g_global_indexer) {
        delete g_global_indexer;
        g_global_indexer = nullptr;
    }

    IndexerConfig config = g_global_config;
    if (!config_json.empty()) {
        try {
            auto j = json::parse(config_json);
            if (j.contains("lru_capacity_per_server")) {
                config.lru_capacity_per_server = j["lru_capacity_per_server"].get<int>();
            }
            if (j.contains("block_size_tokens")) {
                config.block_size_tokens = j["block_size_tokens"].get<int>();
            }
            if (j.contains("max_prefix_blocks")) {
                config.max_prefix_blocks = j["max_prefix_blocks"].get<int>();
            }
            if (j.contains("hash_seed")) {
                config.hash_seed = j["hash_seed"].get<std::string>();
            }
            if (j.contains("scoring_strategy")) {
                config.scoring_strategy = j["scoring_strategy"].get<std::string>();
            }
            if (j.contains("medium_weights") && j["medium_weights"].is_array()) {
                config.medium_weights.clear();
                for (const auto& w : j["medium_weights"]) {
                    config.medium_weights.push_back(w.get<double>());
                }
            }
            if (j.contains("speculative_ttl")) {
                config.speculative_ttl = j["speculative_ttl"].get<int>();
            }
        } catch (...) {
            return -1;
        }
    }

    g_global_indexer = new KVCacheIndexer(config, nullptr, nullptr);
    return 0;
}

void DestroyGlobalKVCacheIndexer() {
    if (g_global_indexer) {
        delete g_global_indexer;
        g_global_indexer = nullptr;
    }
}

}
