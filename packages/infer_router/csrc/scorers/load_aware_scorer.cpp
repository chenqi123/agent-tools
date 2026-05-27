#include "load_aware_scorer.h"
#include "scorer_utils.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

bool LoadAwareScorer::Initialize(const std::string& config_json) {
    config_ = ParseConfigJSON(config_json);
    return true;
}

std::vector<WorkerScore> LoadAwareScorer::Score(const std::vector<WorkerInfo>& workers) const {
    double queue_threshold = static_cast<double>(config_.threshold);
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

REGISTER_SCORER(LoadAwareScorer, "load-aware-scorer");

}
