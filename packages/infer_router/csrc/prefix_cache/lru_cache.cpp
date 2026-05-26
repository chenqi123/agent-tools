#include "lru_cache.h"

namespace infer_router {

LRUCache::LRUCache(int capacity) : capacity_(capacity) {}

bool LRUCache::Add(BlockHash key) {
    auto it = map_.find(key);
    if (it != map_.end()) {
        order_.erase(it->second);
        order_.push_front(key);
        it->second = order_.begin();
        return true;
    }

    if (static_cast<int>(order_.size()) >= capacity_) {
        BlockHash evicted = order_.back();
        order_.pop_back();
        map_.erase(evicted);
    }

    order_.push_front(key);
    map_[key] = order_.begin();
    return true;
}

bool LRUCache::Contains(BlockHash key) const {
    return map_.find(key) != map_.end();
}

bool LRUCache::Remove(BlockHash key) {
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    order_.erase(it->second);
    map_.erase(it);
    return true;
}

std::vector<BlockHash> LRUCache::Keys() const {
    return std::vector<BlockHash>(order_.begin(), order_.end());
}

int LRUCache::Size() const {
    return static_cast<int>(map_.size());
}

}
