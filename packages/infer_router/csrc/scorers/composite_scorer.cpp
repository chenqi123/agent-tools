#include "composite_scorer.h"
#include "scorer_utils.h"
#include <json.hpp>

namespace infer_router {

using json = nlohmann::json;

CompositeScorer::CompositeScorer(const std::string& config_json)
    : debug_(false) {
    // 解析配置 JSON
    auto config = ParseCompositeScorerConfigJSON(config_json);
    debug_ = config.debug;

    // 使用插件管理器动态创建 scorer 实例
    auto& plugin_manager = ScorerPluginManager::GetInstance();

    for (const auto& scorer_entry : config.scorers) {
        ScorerPtr scorer = plugin_manager.CreateScorer(scorer_entry.type);
        if (scorer) {
            scorer->Initialize(scorer_entry.config);
            scorer_instances_.emplace_back(std::move(scorer), scorer_entry);
        }
    }
}

std::string CompositeScorer::Score(const std::string& workers_json) {
    if (workers_json.empty()) return "[]";

    auto workers = ParseWorkersJSON(workers_json);
    if (workers.empty()) return "[]";

    if (scorer_instances_.empty()) {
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

    for (const auto& [scorer, scorer_config] : scorer_instances_) {
        std::vector<WorkerScore> scores = scorer->Score(workers);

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

std::string CompositeScorer::ScoreNormalized(const std::string& workers_json) {
    if (workers_json.empty()) return "[]";

    std::string scores_json = Score(workers_json);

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

std::string CompositeScorer::ListScorers() const {
    auto& plugin_manager = ScorerPluginManager::GetInstance();
    auto scorer_types = plugin_manager.ListScorers();

    json scorers = json::array();
    for (const auto& type : scorer_types) {
        scorers.push_back(type);
    }
    return scorers.dump();
}

} // namespace infer_router
