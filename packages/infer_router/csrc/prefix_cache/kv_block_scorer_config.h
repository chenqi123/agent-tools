#pragma once

#include <string>
#include <vector>

namespace infer_router {

struct KVBlockScorerConfig {
    std::string scoring_strategy = "LongestPrefix";
    std::vector<double> medium_weights = {1.0};
};

KVBlockScorerConfig DefaultKVBlockScorerConfig();

}
