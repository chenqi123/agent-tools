#include "c_api.h"
#include "scorers/scorers.h"
#include "scorers/composite_scorer.h"
#include "prefix_cache/kv_cache_indexer.h"
#include <json.hpp>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

using json = nlohmann::json;

static char* AllocCString(const std::string& s) {
    if (s.empty()) {
        char* p = static_cast<char*>(malloc(1));
        p[0] = '\0';
        return p;
    }
    char* p = static_cast<char*>(malloc(s.size() + 1));
    memcpy(p, s.data(), s.size());
    p[s.size()] = '\0';
    return p;
}

extern "C" {

EXPORT char* ScorerScoreJSON(const char* scorer_type, const char* config_json, const char* workers_json) {
    if (!workers_json) return AllocCString("[]");

    std::string workers_str(workers_json);
    auto workers = infer_router::ParseWorkersJSON(workers_str);
    if (workers.empty()) return AllocCString("[]");

    std::string config_str = config_json ? config_json : "";
    auto config = infer_router::ParseConfigJSON(config_str);

    std::string type_str = scorer_type ? scorer_type : "";
    std::vector<infer_router::WorkerScore> results;

    if (type_str == "queue-depth-scorer") {
        infer_router::QueueDepthScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "load-aware-scorer") {
        infer_router::LoadAwareScorer scorer;
        results = scorer.Score(workers, config);
    } else if (type_str == "kv-cache-utilization-scorer") {
        infer_router::KVCacheUtilizationScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "context-length-aware") {
        infer_router::ContextLengthAwareScorer scorer;
        results = scorer.Score(workers, config);
    } else if (type_str == "lora-affinity-scorer") {
        infer_router::LoraAffinityScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "no-hit-lru-scorer") {
        infer_router::NoHitLRUScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "prefix-cache-scorer") {
        infer_router::PrefixCacheScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "running-requests-size-scorer") {
        infer_router::RunningRequestsScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "session-affinity-scorer") {
        infer_router::SessionAffinityScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "token-load-scorer") {
        infer_router::TokenLoadScorer scorer;
        results = scorer.Score(workers, config);
    } else if (type_str == "latency-scorer") {
        infer_router::LatencyScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "precise-prefix-cache-scorer") {
        infer_router::PrecisePrefixCacheScorer scorer;
        results = scorer.Score(workers);
    } else if (type_str == "composite-scorer") {
        std::string result = infer_router::CompositeScorerScoreJSON(config_str, workers_str);
        return AllocCString(result);
    } else if (type_str == "composite-scorer-normalized") {
        std::string result = infer_router::CompositeScorerScoreNormalizedJSON(config_str, workers_str);
        return AllocCString(result);
    } else {
        infer_router::DefaultScorer scorer;
        results = scorer.Score(workers);
    }

    return AllocCString(infer_router::WorkerScoreToJSON(results));
}

EXPORT char* ScorerCategory(const char* scorer_type) {
    if (!scorer_type) return AllocCString("Balance");
    auto cat = infer_router::GetScorerCategory(std::string(scorer_type));
    switch (cat) {
        case infer_router::ScorerCategoryType::Affinity: return AllocCString("affinity");
        case infer_router::ScorerCategoryType::Distribution: return AllocCString("distribution");
        default: return AllocCString("balance");
    }
}

EXPORT char* ScorerListTypes() {
    const char* types = "[\"queue-depth-scorer\",\"load-aware-scorer\",\"kv-cache-utilization-scorer\","
                        "\"context-length-aware\",\"lora-affinity-scorer\",\"no-hit-lru-scorer\","
                        "\"prefix-cache-scorer\",\"running-requests-size-scorer\",\"session-affinity-scorer\","
                        "\"token-load-scorer\",\"latency-scorer\",\"precise-prefix-cache-scorer\","
                        "\"composite-scorer\",\"composite-scorer-normalized\"]";
    return AllocCString(types);
}

EXPORT void ScorerFreeString(char* str) {
    if (str) free(str);
}

EXPORT char* CompositeScorerScoreJSON(const char* config_json, const char* workers_json) {
    if (!workers_json) return AllocCString("[]");
    std::string config_str = config_json ? config_json : "";
    std::string result = infer_router::CompositeScorerScoreJSON(config_str, std::string(workers_json));
    return AllocCString(result);
}

EXPORT char* CompositeScorerScoreNormalizedJSON(const char* config_json, const char* workers_json) {
    if (!workers_json) return AllocCString("[]");
    std::string config_str = config_json ? config_json : "";
    std::string result = infer_router::CompositeScorerScoreNormalizedJSON(config_str, std::string(workers_json));
    return AllocCString(result);
}

EXPORT char* CompositeScorerListScorers() {
    return AllocCString(infer_router::CompositeScorerListScorers());
}

EXPORT int CreateKVCacheIndexer(const char* config_json) {
    std::string config_str = config_json ? config_json : "";
    return infer_router::CreateGlobalKVCacheIndexer(config_str);
}

EXPORT void DestroyKVCacheIndexer() {
    infer_router::DestroyGlobalKVCacheIndexer();
}

EXPORT int AddWorkerWithTokens(const char* worker_id, const uint32_t* tokens, int token_count,
                                const char* model_name, const char* device_tier) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !worker_id || !tokens || token_count <= 0) return 0;

    std::string wid(worker_id);
    std::string model(model_name ? model_name : "default");
    std::string tier(device_tier ? device_tier : "tier-0");
    if (tier.empty()) tier = "tier-0";

    std::vector<uint32_t> go_tokens(tokens, tokens + token_count);
    auto hashes = indexer->ComputeBlockKeysFromTokens(go_tokens, model);
    if (hashes.empty()) return 0;

    indexer->AddWorker(wid, tier, hashes);
    return static_cast<int>(hashes.size());
}

EXPORT int AddWorkerWithHashes(const char* worker_id, const uint64_t* hashes, int hash_count,
                                const char* device_tier) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !worker_id || !hashes || hash_count <= 0) return 0;

    std::string wid(worker_id);
    std::string tier(device_tier ? device_tier : "tier-0");
    if (tier.empty()) tier = "tier-0";

    std::vector<infer_router::BlockHash> go_hashes(hashes, hashes + hash_count);
    indexer->AddWorker(wid, tier, go_hashes);
    return 1;
}

EXPORT int RemoveWorker(const char* worker_id) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !worker_id) return 0;

    indexer->RemoveWorker(std::string(worker_id));
    return 1;
}

EXPORT int ScoreTokens(const uint32_t* tokens, int token_count, const char* model_name, char** result_json) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !tokens || token_count <= 0) return 0;

    std::string model(model_name ? model_name : "default");
    if (model.empty()) model = "default";

    std::vector<uint32_t> go_tokens(tokens, tokens + token_count);
    auto scores = indexer->ScoreTokens(go_tokens, model);

    json results = json::array();
    for (const auto& [wid, score] : scores) {
        results.push_back({{"worker_id", wid}, {"score", score}});
    }

    std::string result_str = results.dump();
    *result_json = AllocCString(result_str);
    return static_cast<int>(scores.size());
}

EXPORT int MatchLongestPrefix(const uint64_t* hashes, int hash_count, char** result_json) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !hashes || hash_count <= 0) return 0;

    std::vector<infer_router::BlockHash> go_hashes(hashes, hashes + hash_count);
    auto matches = indexer->MatchLongestPrefix(go_hashes);

    json results = json::array();
    for (const auto& [wid, match_len] : matches) {
        results.push_back({
            {"worker_id", wid},
            {"match_blocks", match_len},
            {"total_blocks", static_cast<int>(go_hashes.size())},
            {"score", static_cast<double>(match_len) / static_cast<double>(go_hashes.size())}
        });
    }

    std::string result_str = results.dump();
    *result_json = AllocCString(result_str);
    return static_cast<int>(matches.size());
}

EXPORT int GetAllWorkers(char** workers_json) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer) return 0;

    auto pods = indexer->GetAllWorkers();
    json j = pods;
    std::string result_str = j.dump();
    *workers_json = AllocCString(result_str);
    return static_cast<int>(pods.size());
}

EXPORT int GetWorkerCount() {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer) return 0;
    return indexer->GetWorkerCount();
}

EXPORT int ComputeBlockKeys(const uint32_t* tokens, int token_count, const char* model_name, char** result_json) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !tokens || token_count <= 0) return 0;

    std::string model(model_name ? model_name : "default");
    if (model.empty()) model = "default";

    std::vector<uint32_t> go_tokens(tokens, tokens + token_count);
    auto hashes = indexer->ComputeBlockKeysFromTokens(go_tokens, model);
    if (hashes.empty()) return 0;

    json j = hashes;
    std::string result_str = j.dump();
    *result_json = AllocCString(result_str);
    return static_cast<int>(hashes.size());
}

EXPORT void FreeString(char* str) {
    if (str) free(str);
}

EXPORT int AddSpeculativeEntries(const char* request_id, const uint64_t* hashes, int hash_count,
                                  const char* worker_id, const char* device_tier, int ttl_ms) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !request_id || !hashes || hash_count <= 0 || !worker_id) return 0;

    std::string req_id(request_id);
    std::string wid(worker_id);
    std::string tier(device_tier ? device_tier : "tier-0");
    if (tier.empty()) tier = "tier-0";

    std::vector<infer_router::BlockHash> go_hashes(hashes, hashes + hash_count);
    infer_router::PodEntry pod_entry{wid, tier};
    std::vector<infer_router::PodEntry> pod_entries = {pod_entry};

    indexer->AddSpeculativeEntries(req_id, go_hashes, pod_entries, ttl_ms);
    return 1;
}

EXPORT int RemoveSpeculativeEntriesByRequestID(const char* request_id) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer || !request_id) return 0;

    indexer->RemoveSpeculativeEntries(std::string(request_id));
    return 1;
}

EXPORT int InitSpeculativeCache(int ttl_ms) {
    auto* indexer = infer_router::GetGlobalIndexer();
    if (!indexer) return 0;
    indexer->InitSpeculativeCache(ttl_ms);
    return 1;
}

}
