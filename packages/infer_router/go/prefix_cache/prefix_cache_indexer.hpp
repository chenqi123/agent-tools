/*
Prefix Cache Indexer - 高性能前缀缓存索引器 (C++11 实现)

提供高性能的前缀缓存索引功能：
- xxHash 快速哈希
- 每个 Worker 独立的 LRU 缓存
- 前缀匹配查询
- 线程安全的并发访问

使用方法:
    #include "prefix_cache_indexer.hpp"

    PrefixCacheIndexer indexer(10000);  // LRU capacity

    // 添加 worker 的缓存块
    std::vector<uint64_t> hashes = {...};
    indexer.AddHashes("worker-1", hashes);

    // 查询最长前缀匹配
    auto matches = indexer.MatchLongestPrefix(hashes);
*/

#ifndef PREFIX_CACHE_INDEXER_HPP
#define PREFIX_CACHE_INDEXER_HPP

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <mutex>
#include <memory>
#include <algorithm>

// xxHash3 implementation (simplified, for production use xxhash library)
namespace xxhash {
    inline uint64_t hash64(const void* data, size_t len, uint64_t seed = 0) {
        const uint64_t PRIME64_1 = 11400714785074694791ULL;
        const uint64_t PRIME64_2 = 14029467366897019727ULL;
        const uint64_t PRIME64_3 = 1609587929392839161ULL;
        const uint64_t PRIME64_4 = 9650018721787521007ULL;
        const uint64_t PRIME64_5 = 2870177450012600261ULL;

        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t len_ = len;

        uint64_t h64;
        if (len_ >= 32) {
            uint64_t v1 = seed + PRIME64_1 + PRIME64_2;
            uint64_t v2 = seed + PRIME64_2;
            uint64_t v3 = seed;
            uint64_t v4 = seed - PRIME64_1;

            do {
                v1 += *reinterpret_cast<const uint64_t*>(p) * PRIME64_2;
                v1 = (v1 << 31) | (v1 >> 33);
                v1 *= PRIME64_1;
                p += 8;

                v2 += *reinterpret_cast<const uint64_t*>(p) * PRIME64_2;
                v2 = (v2 << 31) | (v2 >> 33);
                v2 *= PRIME64_1;
                p += 8;

                v3 += *reinterpret_cast<const uint64_t*>(p) * PRIME64_2;
                v3 = (v3 << 31) | (v3 >> 33);
                v3 *= PRIME64_1;
                p += 8;

                v4 += *reinterpret_cast<const uint64_t*>(p) * PRIME64_2;
                v4 = (v4 << 31) | (v4 >> 33);
                v4 *= PRIME64_1;
                p += 8;
            } while (p <= reinterpret_cast<const uint8_t*>(data) + len_ - 32);

            h64 = ((v1 << 1) | (v1 >> 63)) +
                  ((v2 << 7) | (v2 >> 57)) +
                  ((v3 << 12) | (v3 >> 52)) +
                  ((v4 << 18) | (v4 >> 46));

            v1 *= PRIME64_2;
            v1 = (v1 << 31) | (v1 >> 33);
            v1 *= PRIME64_1;
            h64 ^= v1;
            h64 = h64 * PRIME64_1 + PRIME64_4;

            v2 *= PRIME64_2;
            v2 = (v2 << 31) | (v2 >> 33);
            v2 *= PRIME64_1;
            h64 ^= v2;
            h64 = h64 * PRIME64_1 + PRIME64_4;

            v3 *= PRIME64_2;
            v3 = (v3 << 31) | (v3 >> 33);
            v3 *= PRIME64_1;
            h64 ^= v3;
            h64 = h64 * PRIME64_1 + PRIME64_4;

            v4 *= PRIME64_2;
            v4 = (v4 << 31) | (v4 >> 33);
            v4 *= PRIME64_1;
            h64 ^= v4;
            h64 = h64 * PRIME64_1 + PRIME64_4;
        } else {
            h64 = seed + PRIME64_5;
        }

        h64 += len_;

        while (p <= reinterpret_cast<const uint8_t*>(data) + len_ - 8) {
            uint64_t k1 = *reinterpret_cast<const uint64_t*>(p);
            k1 *= PRIME64_2;
            k1 = (k1 << 31) | (k1 >> 33);
            k1 *= PRIME64_1;
            h64 ^= k1;
            h64 = (h64 << 27) | (h64 >> 37);
            h64 *= PRIME64_1;
            h64 += PRIME64_4;
            p += 8;
        }

        while (p < reinterpret_cast<const uint8_t*>(data) + len_) {
            h64 ^= (*p) * PRIME64_5;
            h64 = (h64 << 11) | (h64 >> 53);
            h64 *= PRIME64_1;
            p++;
        }

        h64 ^= h64 >> 33;
        h64 *= PRIME64_2;
        h64 ^= h64 >> 29;
        h64 *= PRIME64_3;
        h64 ^= h64 >> 32;

        return h64;
    }
}

// LRU Cache entry
struct LRUEntry {
    uint64_t hash;
    uint64_t timestamp;

    LRUEntry(uint64_t h, uint64_t t) : hash(h), timestamp(t) {}
};

// Pod info
struct PodInfo {
    std::string pod_id;
    int num_gpu_blocks;
    std::list<LRUEntry> lru_list;
    std::unordered_map<uint64_t, std::list<LRUEntry>::iterator> hash_to_iter;
    size_t max_capacity;

    PodInfo(const std::string& id, size_t capacity)
        : pod_id(id), num_gpu_blocks(0), max_capacity(capacity) {}
};

// Match result for a worker
struct WorkerMatch {
    std::string worker_id;
    int match_blocks;
    int total_blocks;
    double score;

    WorkerMatch(const std::string& id, int match, int total)
        : worker_id(id), match_blocks(match), total_blocks(total),
          score(total > 0 ? static_cast<double>(match) / total : 0.0) {}
};

// Score result for a worker
struct WorkerScore {
    std::string worker_id;
    double score;

    WorkerScore(const std::string& id, double s) : worker_id(id), score(s) {}
};

class PrefixCacheIndexer {
public:
    explicit PrefixCacheIndexer(size_t default_lru_capacity = 10000)
        : default_lru_capacity_(default_lru_capacity),
          global_timestamp_(0) {}

    ~PrefixCacheIndexer() = default;

    // Disable copy
    PrefixCacheIndexer(const PrefixCacheIndexer&) = delete;
    PrefixCacheIndexer& operator=(const PrefixCacheIndexer&) = delete;

    // Add hashes for a worker
    void AddHashes(const std::string& worker_id, const std::vector<uint64_t>& hashes) {
        std::lock_guard<std::mutex> lock(mutex_);

        PodInfo* pod = GetOrCreatePod(worker_id);

        for (uint64_t hash : hashes) {
            // Check if already exists
            auto it = pod->hash_to_iter.find(hash);
            if (it != pod->hash_to_iter.end()) {
                // Update timestamp (move to front)
                it->second->timestamp = ++global_timestamp_;
                pod->lru_list.splice(pod->lru_list.begin(), pod->lru_list, it->second);
            } else {
                // Add new entry
                if (pod->lru_list.size() >= pod->max_capacity) {
                    // Evict LRU entry
                    auto lru_entry = pod->lru_list.back();
                    pod->hash_to_iter.erase(lru_entry.hash);
                    pod->lru_list.pop_back();

                    // Remove from global hash index
                    RemoveHashFromIndex(lru_entry.hash, worker_id);
                }

                pod->lru_list.push_front(LRUEntry(hash, ++global_timestamp_));
                pod->hash_to_iter[hash] = pod->lru_list.begin();

                // Add to global hash index
                hash_to_pods_[hash].insert(worker_id);
            }
        }

        pod->num_gpu_blocks = static_cast<int>(hashes.size());
    }

    // Remove a worker and all its entries
    void RemoveWorker(const std::string& worker_id) {
        std::lock_guard<std::mutex> lock(mutex_);

        auto pod_it = pods_.find(worker_id);
        if (pod_it == pods_.end()) {
            return;
        }

        PodInfo* pod = pod_it->second.get();

        // Remove all hashes from global index
        for (const auto& entry : pod->lru_list) {
            RemoveHashFromIndex(entry.hash, worker_id);
        }

        // Remove pod
        pods_.erase(pod_it);
    }

    // Find longest prefix match for given hashes
    std::vector<WorkerMatch> MatchLongestPrefix(const std::vector<uint64_t>& hashes) {
        std::lock_guard<std::mutex> lock(mutex_);

        std::unordered_map<std::string, int> match_counts;

        for (const auto& hash : hashes) {
            auto pod_set_it = hash_to_pods_.find(hash);
            if (pod_set_it == hash_to_pods_.end() || pod_set_it->second.empty()) {
                break;
            }

            for (const auto& pod_id : pod_set_it->second) {
                match_counts[pod_id]++;
            }
        }

        std::vector<WorkerMatch> results;
        int total_blocks = static_cast<int>(hashes.size());

        for (const auto& entry : match_counts) {
            results.emplace_back(entry.first, entry.second, total_blocks);
        }

        return results;
    }

    // Get scores for given hashes
    std::vector<WorkerScore> GetScores(const std::vector<uint64_t>& hashes) {
        auto matches = MatchLongestPrefix(hashes);
        std::vector<WorkerScore> results;

        for (auto& match : matches) {
            results.emplace_back(match.worker_id, match.score);
        }

        return results;
    }

    // Get all workers
    std::vector<std::string> GetAllWorkers() {
        std::lock_guard<std::mutex> lock(mutex_);

        std::vector<std::string> workers;
        workers.reserve(pods_.size());

        for (const auto& entry : pods_) {
            workers.push_back(entry.first);
        }

        return workers;
    }

    // Get worker count
    size_t GetWorkerCount() {
        std::lock_guard<std::mutex> lock(mutex_);
        return pods_.size();
    }

    // Clear all data
    void Clear() {
        std::lock_guard<std::mutex> lock(mutex_);

        pods_.clear();
        hash_to_pods_.clear();
        global_timestamp_ = 0;
    }

private:
    PodInfo* GetOrCreatePod(const std::string& worker_id) {
        auto it = pods_.find(worker_id);
        if (it == pods_.end()) {
            auto pod = std::make_unique<PodInfo>(worker_id, default_lru_capacity_);
            PodInfo* ptr = pod.get();
            pods_[worker_id] = std::move(pod);
            return ptr;
        }
        return it->second.get();
    }

    void RemoveHashFromIndex(uint64_t hash, const std::string& worker_id) {
        auto it = hash_to_pods_.find(hash);
        if (it != hash_to_pods_.end()) {
            it->second.erase(worker_id);
            if (it->second.empty()) {
                hash_to_pods_.erase(it);
            }
        }
    }

    size_t default_lru_capacity_;
    uint64_t global_timestamp_;

    std::mutex mutex_;
    std::unordered_map<std::string, std::unique_ptr<PodInfo>> pods_;
    std::unordered_map<uint64_t, std::unordered_set<std::string>> hash_to_pods_;
};

// C API for external bindings
extern "C" {

typedef void* PrefixCacheIndexerHandle;

PrefixCacheIndexerHandle CreatePrefixCacheIndexer(size_t lru_capacity) {
    return new PrefixCacheIndexer(lru_capacity);
}

void DestroyPrefixCacheIndexer(PrefixCacheIndexerHandle handle) {
    if (handle) {
        delete static_cast<PrefixCacheIndexer*>(handle);
    }
}

int AddWorkerHashes(PrefixCacheIndexerHandle handle,
                    const char* worker_id,
                    const uint64_t* hashes,
                    int hash_count) {
    if (!handle || !worker_id || !hashes || hash_count <= 0) {
        return -1;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    std::vector<uint64_t> hash_vec(hashes, hashes + hash_count);
    indexer->AddHashes(worker_id, hash_vec);
    return 0;
}

int RemoveWorkerFromIndexer(PrefixCacheIndexerHandle handle, const char* worker_id) {
    if (!handle || !worker_id) {
        return -1;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    indexer->RemoveWorker(worker_id);
    return 0;
}

// Result structures for C API
typedef struct {
    const char* worker_id;
    int match_blocks;
    int total_blocks;
    double score;
} CWorkerMatch;

typedef struct {
    const char* worker_id;
    double score;
} CWorkerScore;

// Match results are stored in provided array, returns count
int MatchLongestPrefixBatch(PrefixCacheIndexerHandle handle,
                            const uint64_t* hashes,
                            int hash_count,
                            CWorkerMatch* results,
                            int max_results) {
    if (!handle || !hashes || hash_count <= 0 || !results) {
        return -1;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    std::vector<uint64_t> hash_vec(hashes, hashes + hash_count);
    auto matches = indexer->MatchLongestPrefix(hash_vec);

    int count = 0;
    for (size_t i = 0; i < matches.size() && i < static_cast<size_t>(max_results); i++) {
        const auto& m = matches[i];
        // Note: caller must ensure worker_id memory is valid
        results[i].worker_id = m.worker_id.c_str();
        results[i].match_blocks = m.match_blocks;
        results[i].total_blocks = m.total_blocks;
        results[i].score = m.score;
        count++;
    }

    return count;
}

int GetWorkerScores(PrefixCacheIndexerHandle handle,
                    const uint64_t* hashes,
                    int hash_count,
                    CWorkerScore* results,
                    int max_results) {
    if (!handle || !hashes || hash_count <= 0 || !results) {
        return -1;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    std::vector<uint64_t> hash_vec(hashes, hashes + hash_count);
    auto scores = indexer->GetScores(hash_vec);

    int count = 0;
    for (size_t i = 0; i < scores.size() && i < static_cast<size_t>(max_results); i++) {
        const auto& s = scores[i];
        results[i].worker_id = s.worker_id.c_str();
        results[i].score = s.score;
        count++;
    }

    return count;
}

// Get all workers - returns count, worker_ids is array of pointers to strings
int GetAllWorkersFromIndexer(PrefixCacheIndexerHandle handle,
                              const char** worker_ids,
                              int max_workers) {
    if (!handle || !worker_ids) {
        return -1;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    auto workers = indexer->GetAllWorkers();

    int count = 0;
    for (size_t i = 0; i < workers.size() && i < static_cast<size_t>(max_workers); i++) {
        worker_ids[i] = workers[i].c_str();
        count++;
    }

    return count;
}

size_t GetWorkerCountFromIndexer(PrefixCacheIndexerHandle handle) {
    if (!handle) {
        return 0;
    }

    auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
    return indexer->GetWorkerCount();
}

void ClearIndexer(PrefixCacheIndexerHandle handle) {
    if (handle) {
        auto* indexer = static_cast<PrefixCacheIndexer*>(handle);
        indexer->Clear();
    }
}

} // extern "C"

#endif // PREFIX_CACHE_INDEXER_HPP
