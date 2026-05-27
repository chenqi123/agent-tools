#include "scorer_utils.h"
#include <json.hpp>
#include <sstream>

namespace infer_router {

using json = nlohmann::json;

double EnforceScoreRange(double score) {
    if (score < 0) return 0;
    if (score > 1) return 1;
    return score;
}

std::vector<WorkerInfo> ParseWorkersJSON(const std::string& json_str) {
    std::vector<WorkerInfo> workers;
    try {
        auto j = json::parse(json_str);
        if (!j.is_array()) return workers;

        for (const auto& item : j) {
            WorkerInfo w;
            w.worker_id = item.value("worker_id", "");
            w.queue_size = item.value("queue_size", 0);
            w.kv_cache_usage_percent = item.value("kv_cache_usage_percent", 0.0);
            w.context_length_range = item.value("context_length_range", "");
            w.context_length = item.value("context_length", 0);

            if (item.contains("active_models") && item["active_models"].is_object()) {
                for (auto& [key, val] : item["active_models"].items()) {
                    w.active_models[key] = val.get<int>();
                }
            }
            if (item.contains("waiting_models") && item["waiting_models"].is_object()) {
                for (auto& [key, val] : item["waiting_models"].items()) {
                    w.waiting_models[key] = val.get<int>();
                }
            }

            w.max_active_models = item.value("max_active_models", 0);
            w.target_model = item.value("target_model", "");
            w.match_blocks = item.value("match_blocks", 0);
            w.total_blocks = item.value("total_blocks", 0);
            w.running_requests = item.value("running_requests", 0);
            w.token_load = item.value("token_load", (int64_t)0);
            w.lru_position = item.value("lru_position", -1);
            w.is_cold_request = item.value("is_cold_request", false);

            if (item.contains("extra") && item["extra"].is_object()) {
                for (auto& [key, val] : item["extra"].items()) {
                    if (val.is_string()) {
                        w.extra[key] = val.get<std::string>();
                    } else {
                        w.extra[key] = val.dump();
                    }
                }
            }

            w.latency = item.value("latency", (int64_t)0);
            w.precise_match_blocks = item.value("precise_match_blocks", 0);
            w.ttft_headroom = item.value("ttft_headroom", 0.0);
            w.tpot_headroom = item.value("tpot_headroom", 0.0);
            w.dispatched_request_count = item.value("dispatched_request_count", 0);

            workers.push_back(w);
        }
    } catch (...) {}
    return workers;
}

ScorerConfig ParseConfigJSON(const std::string& json_str) {
    ScorerConfig config;
    if (json_str.empty()) return config;
    try {
        auto j = json::parse(json_str);
        config.threshold = j.value("threshold", 128);
        config.queue_threshold_tokens = j.value("queue_threshold_tokens", (int64_t)4194304);
        config.label = j.value("label", "context-length-range");
        config.enable_filtering = j.value("enable_filtering", false);
    } catch (...) {
        config.threshold = 128;
        config.queue_threshold_tokens = 4194304;
        config.label = "context-length-range";
    }
    if (config.threshold <= 0) config.threshold = 128;
    if (config.queue_threshold_tokens <= 0) config.queue_threshold_tokens = 4194304;
    if (config.label.empty()) config.label = "context-length-range";
    return config;
}

CompositeScorerConfig ParseCompositeScorerConfigJSON(const std::string& json_str) {
    CompositeScorerConfig config;
    if (json_str.empty()) return config;
    try {
        auto j = json::parse(json_str);
        config.debug = j.value("debug", false);
        if (j.contains("scorers") && j["scorers"].is_array()) {
            for (const auto& s : j["scorers"]) {
                ScorerConfigEntry entry;
                entry.type = s.value("type", "");
                entry.name = s.value("name", "");
                entry.weight = s.value("weight", 1.0);
                entry.config = s.value("config", "");
                config.scorers.push_back(entry);
            }
        }
    } catch (...) {}
    return config;
}

std::string WorkerScoreToJSON(const std::vector<WorkerScore>& scores) {
    json j = json::array();
    for (const auto& s : scores) {
        j.push_back({{"worker_id", s.worker_id}, {"score", s.score}});
    }
    return j.dump();
}

}
