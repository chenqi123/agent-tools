#include "kv_cache_utilization_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> KVCacheUtilizationScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        double score = 1.0 - w.kv_cache_usage_percent;
        if (score < 0) score = 0;
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(KVCacheUtilizationScorer, "kv-cache-utilization-scorer");

}
