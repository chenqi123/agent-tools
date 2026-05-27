#include "lora_affinity_scorer.h"
#include "scorer_plugin_manager.h"

namespace infer_router {

std::vector<WorkerScore> LoraAffinityScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (const auto& w : workers) {
        const auto& target = w.target_model;
        bool active = w.active_models.count(target) > 0;
        bool waiting = w.waiting_models.count(target) > 0;

        double score;
        if (active) {
            score = 1.0;
        } else if (static_cast<int>(w.active_models.size() + w.waiting_models.size()) < w.max_active_models) {
            score = 0.8;
        } else if (waiting) {
            score = 0.6;
        } else {
            score = 0.0;
        }
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(LoraAffinityScorer, "lora-affinity-scorer");

}
