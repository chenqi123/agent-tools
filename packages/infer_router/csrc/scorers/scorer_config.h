#pragma once

#include <string>

namespace infer_router {

struct ScorerConfig {
    int threshold = 128;
    int64_t queue_threshold_tokens = 4194304;
    std::string label = "context-length-range";
    bool enable_filtering = false;
};

}
