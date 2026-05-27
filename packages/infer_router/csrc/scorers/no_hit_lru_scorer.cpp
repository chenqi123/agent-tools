#include "no_hit_lru_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> NoHitLRUScorer::Score(const std::vector<WorkerInfo>& workers) const {
    int total_endpoints = static_cast<int>(workers.size());
    if (total_endpoints == 1) {
        return {{workers[0].worker_id, 1.0}};
    }

    std::vector<WorkerInfo> used_workers;
    std::vector<WorkerInfo> never_used_workers;
    for (const auto& w : workers) {
        if (w.lru_position >= 0) {
            used_workers.push_back(w);
        } else {
            never_used_workers.push_back(w);
        }
    }

    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (int i = 0; i < static_cast<int>(never_used_workers.size()); ++i) {
        double score = 1.0 - static_cast<double>(i) / static_cast<double>(total_endpoints - 1);
        results.push_back({never_used_workers[i].worker_id, score});
    }

    int never_used_count = static_cast<int>(never_used_workers.size());
    for (const auto& w : used_workers) {
        int rank = never_used_count + w.lru_position;
        double score = 1.0 - static_cast<double>(rank) / static_cast<double>(total_endpoints - 1);
        if (score < 0) score = 0;
        results.push_back({w.worker_id, score});
    }

    return results;
}

REGISTER_SCORER(NoHitLRUScorer, "no-hit-lru-scorer");

}
