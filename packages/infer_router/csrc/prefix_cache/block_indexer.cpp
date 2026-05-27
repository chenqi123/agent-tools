#include "block_indexer.h"
#include <mutex>

namespace infer_router {

BlockIndexer::BlockIndexer(const IndexerConfig& config)
    : default_lru_size_(config.lru_capacity_per_server > 0 ? config.lru_capacity_per_server : kDefaultLRUCapacity) {}

void BlockIndexer::Add(const std::vector<BlockHash>& hashes, const std::string& pod_id, const std::string& device_tier) {
    std::unique_lock lock(mu_);

    auto it = pod_to_lru_.find(pod_id);
    if (it == pod_to_lru_.end()) {
        pod_to_lru_.emplace(pod_id, LRUCache(default_lru_size_));
        it = pod_to_lru_.find(pod_id);
    }

    LRUCache& lru = it->second;
    for (BlockHash hash : hashes) {
        lru.Add(hash);

        auto& pod_ids = hash_to_pods_[hash];
        bool found = false;
        for (const auto& p : pod_ids) {
            if (p.pod_id == pod_id) {
                found = true;
                break;
            }
        }
        if (!found) {
            pod_ids.push_back({pod_id, device_tier});
        }
    }
}

std::vector<PodEntry> BlockIndexer::Get(BlockHash hash) const {
    std::shared_lock lock(mu_);
    auto it = hash_to_pods_.find(hash);
    if (it == hash_to_pods_.end()) return {};
    return it->second;
}

std::unordered_map<std::string, std::unordered_set<std::string>> BlockIndexer::GetByHash(BlockHash hash) const {
    auto entries = Get(hash);
    std::unordered_map<std::string, std::unordered_set<std::string>> res;
    for (const auto& e : entries) {
        res[e.pod_id].insert(e.device_tier);
    }
    return res;
}

void BlockIndexer::RemovePod(const std::string& pod_id) {
    std::unique_lock lock(mu_);
    auto it = pod_to_lru_.find(pod_id);
    if (it == pod_to_lru_.end()) return;

    auto keys = it->second.Keys();
    for (auto hash : keys) {
        RemoveHashFromIndexLocked(hash, pod_id);
    }

    pod_to_lru_.erase(it);
}

std::vector<std::string> BlockIndexer::Pods() const {
    std::shared_lock lock(mu_);
    std::vector<std::string> pods;
    for (const auto& [pod, _] : pod_to_lru_) {
        pods.push_back(pod);
    }
    return pods;
}

std::map<std::string, int> BlockIndexer::MatchLongestPrefix(const std::vector<BlockHash>& hashes) const {
    std::shared_lock lock(mu_);
    std::map<std::string, int> results;

    for (BlockHash hash : hashes) {
        auto it = hash_to_pods_.find(hash);
        if (it == hash_to_pods_.end() || it->second.empty()) {
            break;
        }
        for (const auto& pod : it->second) {
            results[pod.pod_id]++;
        }
    }

    return results;
}

std::map<BlockHash, std::vector<PodEntry>> BlockIndexer::GetKeyToPods(const std::vector<BlockHash>& hashes) const {
    std::shared_lock lock(mu_);
    std::map<BlockHash, std::vector<PodEntry>> result;
    for (BlockHash h : hashes) {
        auto it = hash_to_pods_.find(h);
        if (it != hash_to_pods_.end()) {
            result[h] = it->second;
        }
    }
    return result;
}

void BlockIndexer::AddSpeculativeHash(BlockHash hash, const PodEntry& pod) {
    std::unique_lock lock(mu_);
    auto& pod_ids = hash_to_pods_[hash];
    bool found = false;
    for (const auto& p : pod_ids) {
        if (p.pod_id == pod.pod_id) {
            found = true;
            break;
        }
    }
    if (!found) {
        pod_ids.push_back(pod);
    }
}

void BlockIndexer::RemoveSpeculativeEntries(const std::string& request_id, const SpeculativeEntries& entries) {
    std::unique_lock lock(mu_);
    for (BlockHash hash : entries.block_keys) {
        auto it = hash_to_pods_.find(hash);
        if (it != hash_to_pods_.end()) {
            auto& pod_entries = it->second;
            std::vector<PodEntry> new_entries;
            for (const auto& p : pod_entries) {
                bool found = false;
                for (const auto& entry : entries.pod_entries) {
                    if (p.pod_id == entry.pod_id) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    new_entries.push_back(p);
                }
            }
            if (new_entries.empty()) {
                hash_to_pods_.erase(it);
            } else {
                pod_entries = std::move(new_entries);
            }
        }
    }
}

void BlockIndexer::RemoveHashFromIndexLocked(BlockHash hash, const std::string& pod_id) {
    auto it = hash_to_pods_.find(hash);
    if (it == hash_to_pods_.end()) return;

    auto& entries = it->second;
    std::vector<PodEntry> new_entries;
    for (const auto& e : entries) {
        if (e.pod_id != pod_id) {
            new_entries.push_back(e);
        }
    }
    if (new_entries.empty()) {
        hash_to_pods_.erase(it);
    } else {
        entries = std::move(new_entries);
    }
}

}
