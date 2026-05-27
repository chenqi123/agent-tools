#pragma once

#include <map>
#include <string>
#include <vector>
#include "indexer_config.h"
#include "kv_block_scorer_config.h"
#include "pod_entry.h"

namespace infer_router {

class LongestPrefixScorer {
public:
    explicit LongestPrefixScorer(const KVBlockScorerConfig& config);

    std::map<std::string, double> Score(const std::vector<BlockHash>& keys,
                                        const std::map<BlockHash, std::vector<PodEntry>>& key_to_pods) const;

private:
    void FillMaxWeights(std::map<std::string, double>& dst, const std::vector<PodEntry>& entries) const;

    std::map<std::string, double> medium_weights_;
};

}
