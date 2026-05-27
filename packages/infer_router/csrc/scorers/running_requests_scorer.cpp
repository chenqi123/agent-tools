#include "running_requests_scorer.h"
#include "scorer_plugin_manager.h"
#include <numeric>
#include <limits>

namespace infer_router {

std::vector<WorkerScore> RunningRequestsScorer::Score(const std::vector<WorkerInfo>& workers) const {
    int min_queue = std::numeric_limits<int>::max();
    int max_queue = std::numeric_limits<int>::min();

    for (const auto& w : workers) {
        min_queue = std::min(min_queue, w.running_requests);
        max_queue = std::max(max_queue, w.running_requests);
    }

    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        double score;
        if (max_queue == min_queue) {
            score = 1.0;
        } else {
            score = static_cast<double>(max_queue - w.running_requests) / static_cast<double>(max_queue - min_queue);
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(RunningRequestsScorer, "running-requests-size-scorer");

}
