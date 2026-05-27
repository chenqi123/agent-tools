#include "token_load_scorer.h"
#include "scorer_utils.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

bool TokenLoadScorer::Initialize(const std::string& config_json) {
    config_ = ParseConfigJSON(config_json);
    return true;
}

std::vector<WorkerScore> TokenLoadScorer::Score(const std::vector<WorkerInfo>& workers) const {
    double queue_threshold = static_cast<double>(config_.queue_threshold_tokens);
    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (const auto& w : workers) {
        double token_load = static_cast<double>(w.token_load);
        double score;

        if (token_load <= 0) {
            score = 1.0;
        } else {
            if (token_load > queue_threshold) {
                token_load = queue_threshold;
            }
            score = 1.0 - (token_load / queue_threshold);
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(TokenLoadScorer, "token-load-scorer");

}
