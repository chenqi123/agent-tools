#include "default_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> DefaultScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        results.push_back({w.worker_id, 0.5});
    }
    return results;
}

REGISTER_SCORER(DefaultScorer, "default-scorer");

}
