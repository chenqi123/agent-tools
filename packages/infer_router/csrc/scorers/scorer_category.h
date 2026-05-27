#pragma once

#include <string>

namespace infer_router {

enum class ScorerCategoryType {
    Affinity,
    Distribution,
    Balance
};

ScorerCategoryType GetScorerCategory(const std::string& scorer_type);

}
