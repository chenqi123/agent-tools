#pragma once

#include "worker_info.h"
#include "worker_score.h"
#include "scorer_config.h"
#include "composite_scorer_config.h"
#include <string>
#include <vector>

namespace infer_router {

double EnforceScoreRange(double score);

std::vector<WorkerInfo> ParseWorkersJSON(const std::string& json_str);
ScorerConfig ParseConfigJSON(const std::string& json_str);
CompositeScorerConfig ParseCompositeScorerConfigJSON(const std::string& json_str);

std::string WorkerScoreToJSON(const std::vector<WorkerScore>& scores);

}
