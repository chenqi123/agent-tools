#include "session_affinity_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> SessionAffinityScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        if (w.extra.count("session_affinity_match")) {
            results.push_back({w.worker_id, 1.0});
        } else {
            results.push_back({w.worker_id, 0.5});
        }
    }
    return results;
}

REGISTER_SCORER(SessionAffinityScorer, "session-affinity-scorer");

}
