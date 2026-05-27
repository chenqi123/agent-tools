#include "queue_depth_scorer.h"
#include "scorer_plugin_manager.h"
#include <numeric>
#include <limits>

namespace infer_router {

std::vector<WorkerScore> QueueDepthScorer::Score(const std::vector<WorkerInfo>& workers) const {
    int min_queue = std::numeric_limits<int>::max();
    int max_queue = std::numeric_limits<int>::min();

    for (const auto& w : workers) {
        min_queue = std::min(min_queue, w.queue_size);
        max_queue = std::max(max_queue, w.queue_size);
    }

    std::vector<WorkerScore> results;
    results.reserve(workers.size());
    for (const auto& w : workers) {
        double score;
        if (max_queue == min_queue) {
            score = 1.0;
        } else {
            score = static_cast<double>(max_queue - w.queue_size) / static_cast<double>(max_queue - min_queue);
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(QueueDepthScorer, "queue-depth-scorer");

}
