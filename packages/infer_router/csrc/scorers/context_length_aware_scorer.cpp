#include "context_length_aware_scorer.h"
#include "scorer_utils.h"
#include "scorer_plugin_manager.h"
#include <sstream>
#include <vector>
#include <string>

namespace infer_router {

namespace {

struct ContextRange {
    int min_val = 0;
    int max_val = 0;
};

std::vector<std::string> SplitString(const std::string& s, char sep) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream iss(s);
    while (std::getline(iss, part, sep)) {
        parts.push_back(part);
    }
    return parts;
}

int Atoi(const std::string& s) {
    int result = 0;
    for (char c : s) {
        if (c >= '0' && c <= '9') {
            result = result * 10 + (c - '0');
        }
    }
    return result;
}

ContextRange ParseContextRange(const std::string& range_str) {
    auto bounds = SplitString(range_str, '-');
    ContextRange r;
    if (bounds.size() != 2) {
        r.min_val = 0;
        r.max_val = 0;
        return r;
    }
    r.min_val = Atoi(bounds[0]);
    r.max_val = Atoi(bounds[1]);
    return r;
}

double CalculateRangeScore(int context_length, const ContextRange& r) {
    const double max_fallback_score = 0.3;

    if (context_length >= r.min_val && context_length <= r.max_val) {
        double range_width = r.max_val - r.min_val;
        if (range_width == 0) return 1.0;
        double width_score = 1.0 / (1.0 + range_width / 10000.0);
        double headroom = r.max_val - context_length;
        double position_score = headroom / range_width;
        double raw_score = 0.7 * width_score + 0.3 * position_score;
        return max_fallback_score + raw_score * (1.0 - max_fallback_score);
    }

    int distance;
    if (context_length > r.max_val) {
        distance = context_length - r.max_val;
    } else {
        distance = r.min_val - context_length;
    }
    return max_fallback_score / (1.0 + static_cast<double>(distance) / 1000.0);
}

} // namespace

std::vector<WorkerScore> ContextLengthAwareScorer::Score(const std::vector<WorkerInfo>& workers) const {
    std::vector<WorkerScore> results;
    results.reserve(workers.size());

    for (const auto& w : workers) {
        if (w.context_length_range.empty()) {
            results.push_back({w.worker_id, 0.5});
            continue;
        }

        auto r = ParseContextRange(w.context_length_range);
        if (r.min_val > r.max_val) {
            results.push_back({w.worker_id, 0.0});
            continue;
        }

        double score = CalculateRangeScore(w.context_length, r);
        results.push_back({w.worker_id, score});
    }
    return results;
}

REGISTER_SCORER(ContextLengthAwareScorer, "context-length-aware");

}
