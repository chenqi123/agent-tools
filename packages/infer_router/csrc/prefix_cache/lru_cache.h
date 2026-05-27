#pragma once

#include "indexer_config.h"
#include <unordered_map>
#include <list>
#include <vector>

namespace infer_router {

class LRUCache {
public:
    explicit LRUCache(int capacity);

    bool Add(BlockHash key);
    bool Contains(BlockHash key) const;
    bool Remove(BlockHash key);
    std::vector<BlockHash> Keys() const;
    int Size() const;

private:
    int capacity_;
    std::list<BlockHash> order_;
    std::unordered_map<BlockHash, std::list<BlockHash>::iterator> map_;
};

}
