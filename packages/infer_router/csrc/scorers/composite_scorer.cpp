#include "composite_scorer.h"
#include "queue_depth_scorer.h"
#include "load_aware_scorer.h"
#include "kv_cache_utilization_scorer.h"
#include "context_length_aware_scorer.h"
#include "lora_affinity_scorer.h"
#include "no_hit_lru_scorer.h"
#include "prefix_cache_scorer.h"
#include "running_requests_scorer.h"
#include "session_affinity_scorer.h"
#include "token_load_scorer.h"
#include "latency_scorer.h"
#include "precise_prefix_cache_scorer.h"
#include "default_scorer.h"
#include "scorer_utils.h"
#include <json.hpp>

namespace infer_router {

using json = nlohmann::json;

CompositeScorer::CompositeScorer(const CompositeScorerConfig& config)
    : scorers_(config.scorers), debug_(config.debug) {}

std::string CompositeScorer::Score(const std::vector<WorkerInfo>& workers) {
    if (workers.empty()) return "[]";

    if (scorers_.empty()) {
        json results = json::array();
        for (const auto& w : workers) {
            results.push_back({{"worker_id", w.worker_id}, {"score", 0.5}});
        }
        return results.dump();
    }

    std::map<std::string, double> weighted_score_per_worker;
    for (const auto& w : workers) {
        weighted_score_per_worker[w.worker_id] = 0;
    }

    QueueDepthScorer queue_depth_scorer;
    LoadAwareScorer load_aware_scorer;
    KVCacheUtilizationScorer kv_cache_scorer;
    ContextLengthAwareScorer context_length_scorer;
    LoraAffinityScorer lora_scorer;
    NoHitLRUScorer lru_scorer;
    PrefixCacheScorer prefix_scorer;
    RunningRequestsScorer running_scorer;
    SessionAffinityScorer session_scorer;
    TokenLoadScorer token_scorer;
    LatencyScorer latency_scorer;
    PrecisePrefixCacheScorer precise_prefix_scorer;
    DefaultScorer default_scorer;

    for (const auto& scorer_config : scorers_) {
        ScorerConfig cfg = ParseConfigJSON(scorer_config.config);
        std::vector<WorkerScore> scores;

        const std::string& scorer_type = scorer_config.type;
        if (scorer_type == "queue-depth-scorer") {
            scores = queue_depth_scorer.Score(workers);
        } else if (scorer_type == "load-aware-scorer") {
            scores = load_aware_scorer.Score(workers, cfg);
        } else if (scorer_type == "kv-cache-utilization-scorer") {
            scores = kv_cache_scorer.Score(workers);
        } else if (scorer_type == "context-length-aware") {
            scores = context_length_scorer.Score(workers, cfg);
        } else if (scorer_type == "lora-affinity-scorer") {
            scores = lora_scorer.Score(workers);
        } else if (scorer_type == "no-hit-lru-scorer") {
            scores = lru_scorer.Score(workers);
        } else if (scorer_type == "prefix-cache-scorer") {
            scores = prefix_scorer.Score(workers);
        } else if (scorer_type == "running-requests-size-scorer") {
            scores = running_scorer.Score(workers);
        } else if (scorer_type == "session-affinity-scorer") {
            scores = session_scorer.Score(workers);
        } else if (scorer_type == "token-load-scorer") {
            scores = token_scorer.Score(workers, cfg);
        } else if (scorer_type == "latency-scorer") {
            scores = latency_scorer.Score(workers);
        } else if (scorer_type == "precise-prefix-cache-scorer") {
            scores = precise_prefix_scorer.Score(workers);
        } else {
            scores = default_scorer.Score(workers);
        }

        for (const auto& s : scores) {
            weighted_score_per_worker[s.worker_id] += EnforceScoreRange(s.score) * scorer_config.weight;
        }
    }

    json results = json::array();
    for (const auto& w : workers) {
        results.push_back({{"worker_id", w.worker_id}, {"score", weighted_score_per_worker[w.worker_id]}});
    }
    return results.dump();
}

std::string CompositeScorer::ScoreNormalized(const std::vector<WorkerInfo>& workers) {
    if (workers.empty()) return "[]";

    std::string scores_json = Score(workers);

    try {
        auto scores_j = json::parse(scores_json);
        if (!scores_j.is_array() || scores_j.empty()) return "[]";

        std::vector<WorkerScore> scores;
        for (const auto& item : scores_j) {
            scores.push_back({item["worker_id"].get<std::string>(), item["score"].get<double>()});
        }

        double min_score = scores[0].score;
        double max_score = scores[0].score;
        for (const auto& s : scores) {
            min_score = std::min(min_score, s.score);
            max_score = std::max(max_score, s.score);
        }

        double range_score = max_score - min_score;
        json results = json::array();
        for (const auto& s : scores) {
            double normalized_score;
            if (range_score > 0) {
                normalized_score = (s.score - min_score) / range_score;
            } else {
                normalized_score = 0.5;
            }
            results.push_back({{"worker_id", s.worker_id}, {"score", normalized_score}});
        }
        return results.dump();
    } catch (...) {
        return "[]";
    }
}

std::string CompositeScorerScoreJSON(const std::string& config_json, const std::string& workers_json) {
    if (workers_json.empty()) return "[]";

    auto workers = ParseWorkersJSON(workers_json);
    if (workers.empty()) return "[]";

    auto config = ParseCompositeScorerConfigJSON(config_json);
    CompositeScorer scorer(config);
    return scorer.Score(workers);
}

std::string CompositeScorerScoreNormalizedJSON(const std::string& config_json, const std::string& workers_json) {
    if (workers_json.empty()) return "[]";

    auto workers = ParseWorkersJSON(workers_json);
    if (workers.empty()) return "[]";

    auto config = ParseCompositeScorerConfigJSON(config_json);
    CompositeScorer scorer(config);
    return scorer.ScoreNormalized(workers);
}

std::string CompositeScorerListScorers() {
    json scorers = json::array({
        "queue-depth-scorer",
        "load-aware-scorer",
        "kv-cache-utilization-scorer",
        "context-length-aware",
        "lora-affinity-scorer",
        "no-hit-lru-scorer",
        "prefix-cache-scorer",
        "running-requests-size-scorer",
        "session-affinity-scorer",
        "token-load-scorer",
        "latency-scorer",
        "precise-prefix-cache-scorer"
    });
    return scorers.dump();
}

}
