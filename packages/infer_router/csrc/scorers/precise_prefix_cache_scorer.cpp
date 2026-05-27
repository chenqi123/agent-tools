#include "precise_prefix_cache_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> PrecisePrefixCacheScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (const auto& w : workers) {
        double score = 0.0;
        if (w.total_blocks != 0) {
            score = static_cast<double>(w.precise_match_blocks) / static_cast<double>(w.total_blocks);
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(PrecisePrefixCacheScorer, "precise-prefix-cache-scorer");

}
