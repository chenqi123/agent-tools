#pragma once

#include "scorers.h"
#include <string>
#include <vector>
#include <map>

namespace infer_router {

class CompositeScorer {
public:
    explicit CompositeScorer(const CompositeScorerConfig& config);

    std::string Score(const std::vector<WorkerInfo>& workers);
    std::string ScoreNormalized(const std::vector<WorkerInfo>& workers);

private:
    std::vector<ScorerConfigEntry> scorers_;
    bool debug_;
};

std::string CompositeScorerScoreJSON(const std::string& config_json, const std::string& workers_json);
std::string CompositeScorerScoreNormalizedJSON(const std::string& config_json, const std::string& workers_json);
std::string CompositeScorerListScorers();

}
