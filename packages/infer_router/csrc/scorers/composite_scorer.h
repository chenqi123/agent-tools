#pragma once

#include "scorer_base.h"
#include "scorer_plugin_manager.h"
#include "composite_scorer_config.h"
#include <string>
#include <vector>
#include <map>
#include <memory>

namespace infer_router {

class CompositeScorer {
public:
    explicit CompositeScorer(const std::string& config_json);
    ~CompositeScorer() = default;

    std::string Score(const std::string& workers_json);
    std::string ScoreNormalized(const std::string& workers_json);

    std::string ListScorers() const;

private:
    std::vector<std::pair<ScorerPtr, ScorerConfigEntry>> scorer_instances_;
    bool debug_;
};

}
