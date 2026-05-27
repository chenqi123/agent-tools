#pragma once

#include "worker_info.h"
#include "worker_score.h"
#include "scorer_config.h"
#include "scorer_category.h"
#include <vector>
#include <memory>
#include <string>

namespace infer_router {

class ScorerBase {
public:
    virtual ~ScorerBase() = default;

    virtual bool Initialize(const std::string& config_json) {
        return true;
    }

    virtual std::vector<WorkerScore> Score(const std::vector<WorkerInfo>& workers) const = 0;

    virtual std::string GetName() const = 0;

    virtual ScorerCategoryType GetCategory() const {
        return ScorerCategoryType::Balance;
    }

    virtual bool RequiresConfig() const {
        return false;
    }
};

using ScorerPtr = std::unique_ptr<ScorerBase>;

}
