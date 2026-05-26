#include "load_aware_scorer.h"

namespace infer_router {

std::vector<WorkerScore> LoadAwareScorer::Score(const std::vector<WorkerInfo>& workers, const ScorerConfig& config) const {
    double queue_threshold = static_cast<double>(config.threshold);
    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (const auto& w : workers) {
        double waiting_requests = static_cast<double>(w.queue_size);
        double score;

        if (waiting_requests == 0) {
            score = 0.5;
        } else {
            if (waiting_requests > queue_threshold) {
                waiting_requests = queue_threshold;
            }
            score = 0.5 * (1.0 - (waiting_requests / queue_threshold));
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

}
