#include "default_scorer.h"

namespace infer_router {

std::vector<WorkerScore> DefaultScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        results.push_back({w.worker_id, 0.5});
    }
    return results;
}

}
