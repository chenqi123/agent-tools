#pragma once

#include <vector>
#include "indexer_config.h"
#include "pod_entry.h"

namespace infer_router {

struct SpeculativeEntries {
    std::vector<BlockHash> block_keys;
    std::vector<PodEntry> pod_entries;
};

}
