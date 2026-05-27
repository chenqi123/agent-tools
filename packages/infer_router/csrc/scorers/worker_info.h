#pragma once

#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <cstdint>

namespace infer_router {

struct WorkerInfo {
    std::string worker_id;
    int queue_size = 0;
    double kv_cache_usage_percent = 0.0;
    std::string context_length_range;
    int context_length = 0;
    std::map<std::string, int> active_models;
    std::map<std::string, int> waiting_models;
    int max_active_models = 0;
    std::string target_model;
    int match_blocks = 0;
    int total_blocks = 0;
    int running_requests = 0;
    int64_t token_load = 0;
    int lru_position = -1;
    bool is_cold_request = false;
    std::map<std::string, std::string> extra;
    int64_t latency = 0;
    int precise_match_blocks = 0;
    double ttft_headroom = 0.0;
    double tpot_headroom = 0.0;
    int dispatched_request_count = 0;
};

}
