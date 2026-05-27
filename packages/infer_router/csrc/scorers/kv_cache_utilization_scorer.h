#pragma once

#include "scorer_base.h"

namespace infer_router {

class KVCacheUtilizationScorer : public ScorerBase {
public:
    std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers) const override;
    std::string GetName() const override { return "kv-cache-utilization-scorer"; }
};

}
