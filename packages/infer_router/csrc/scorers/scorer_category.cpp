#include "scorer_category.h"

namespace infer_router {

ScorerCategoryType GetScorerCategory(const std::string& scorer_type) {
    if (scorer_type == "context-length-aware" ||
        scorer_type == "lora-affinity-scorer" ||
        scorer_type == "prefix-cache-scorer" ||
        scorer_type == "session-affinity-scorer" ||
        scorer_type == "precise-prefix-cache-scorer") {
        return ScorerCategoryType::Affinity;
    }
    if (scorer_type == "queue-depth-scorer" ||
        scorer_type == "load-aware-scorer" ||
        scorer_type == "kv-cache-utilization-scorer" ||
        scorer_type == "no-hit-lru-scorer" ||
        scorer_type == "running-requests-size-scorer" ||
        scorer_type == "token-load-scorer" ||
        scorer_type == "latency-scorer") {
        return ScorerCategoryType::Distribution;
    }
    return ScorerCategoryType::Balance;
}

}
