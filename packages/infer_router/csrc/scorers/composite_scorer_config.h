#pragma once

#include <string>
#include <vector>

namespace infer_router {

struct ScorerConfigEntry {
    std::string type;
    std::string name;
    double weight = 1.0;
    std::string config;
};

struct CompositeScorerConfig {
    std::vector<ScorerConfigEntry> scorers;
    bool debug = false;
};

}
