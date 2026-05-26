#pragma once

#include "worker_info.h"
#include "worker_score.h"
#include <vector>

namespace infer_router {

class PrecisePrefixCacheScorer {
public:
    std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers) const;
};

}
