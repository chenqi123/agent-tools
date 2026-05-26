#pragma once

#include "worker_info.h"
#include "worker_score.h"
#include "scorer_config.h"
#include <vector>

namespace infer_router {

class ContextLengthAwareScorer {
public:
    std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers, const ScorerConfig& config) const;
};

}
