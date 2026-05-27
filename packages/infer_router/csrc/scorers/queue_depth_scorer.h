#pragma once

#include "scorer_base.h"

namespace infer_router {

class QueueDepthScorer : public ScorerBase {
public:
    std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers) const override;
    std::string GetName() const override { return "queue-depth-scorer"; }
};

}
