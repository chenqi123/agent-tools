#pragma once

#include "scorer_base.h"
#include "scorer_config.h"

namespace infer_router {

class TokenLoadScorer : public ScorerBase {
public:
    bool Initialize(const std::string& config_json) override;
    std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers) const override;
    std::string GetName() const override { return "token-load-scorer"; }
    bool RequiresConfig() const override { return true; }

private:
    ScorerConfig config_;
};

}
