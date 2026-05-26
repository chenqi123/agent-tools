#include "longest_prefix_scorer.h"
#include <unordered_set>

namespace infer_router {

LongestPrefixScorer::LongestPrefixScorer(const KVBlockScorerConfig& config) {
    for (size_t i = 0; i < config.medium_weights.size(); ++i) {
        medium_weights_["tier-" + std::to_string(i)] = config.medium_weights[i];
    }
    if (medium_weights_.empty()) {
        medium_weights_["tier-0"] = 1.0;
    }
}

void LongestPrefixScorer::FillMaxWeights(std::map<std::string, double>& dst,
                                          const std::vector<PodEntry>& entries) const {
    for (const auto& entry : entries) {
        double weight = 1.0;
        auto it = medium_weights_.find(entry.device_tier);
        if (it != medium_weights_.end()) {
            weight = it->second;
        }
        auto cur = dst.find(entry.pod_id);
        if (cur == dst.end() || weight > cur->second) {
            dst[entry.pod_id] = weight;
        }
    }
}

std::map<std::string, double> LongestPrefixScorer::Score(
    const std::vector<BlockHash>& keys,
    const std::map<BlockHash, std::vector<PodEntry>>& key_to_pods) const {
    if (keys.empty()) return {};

    std::map<std::string, double> pod_scores;
    std::map<std::string, double> cur_weights;
    std::unordered_set<std::string> active_pods;

    auto it = key_to_pods.find(keys[0]);
    if (it != key_to_pods.end()) {
        FillMaxWeights(cur_weights, it->second);
    }

    for (const auto& [pod, w] : cur_weights) {
        active_pods.insert(pod);
        pod_scores[pod] = w;
    }

    for (size_t i = 1; i < keys.size(); ++i) {
        if (active_pods.empty()) break;

        cur_weights.clear();
        auto kit = key_to_pods.find(keys[i]);
        if (kit != key_to_pods.end()) {
            FillMaxWeights(cur_weights, kit->second);
        }

        std::unordered_set<std::string> to_remove;
        for (const auto& pod : active_pods) {
            auto weight = cur_weights.find(pod);
            if (weight != cur_weights.end()) {
                pod_scores[pod] += weight->second;
            } else {
                to_remove.insert(pod);
            }
        }
        for (const auto& pod : to_remove) {
            active_pods.erase(pod);
        }
    }

    return pod_scores;
}

}
