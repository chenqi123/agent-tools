#pragma once

#include <string>

namespace infer_router {

struct LatencyConfig {
    double ttft_weight = 0.8;
    double tpot_weight = 0.2;
    std::string headroom_selection_strategy = "least";
    double composite_kv_weight = 1.0;
    double composite_queue_weight = 1.0;
    double composite_prefix_weight = 1.0;
};

const LatencyConfig& DefaultLatencyConfig();

}
