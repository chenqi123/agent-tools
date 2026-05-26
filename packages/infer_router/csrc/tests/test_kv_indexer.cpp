#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include "kv_indexer.h"

using namespace infer_router;

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) \
    do { std::cout << "  TEST " << #name << " ... "; } while(0)

#define PASS() \
    do { std::cout << "PASSED" << std::endl; tests_passed++; } while(0)

#define FAIL(msg) \
    do { std::cout << "FAILED: " << msg << std::endl; tests_failed++; } while(0)

#define ASSERT_EQ(a, b) \
    do { if ((a) != (b)) { FAIL(#a " != " #b); return; } } while(0)

#define ASSERT_TRUE(a) \
    do { if (!(a)) { FAIL(#a " is false"); return; } } while(0)

#define ASSERT_NEAR(a, b, eps) \
    do { if (std::abs((a) - (b)) > (eps)) { FAIL(#a " != " #b); return; } } while(0)

static void test_lru_cache_basic() {
    TEST(lru_cache_basic);
    LRUCache cache(3);
    ASSERT_EQ(cache.Add(1), true);
    ASSERT_EQ(cache.Add(2), true);
    ASSERT_EQ(cache.Add(3), true);
    ASSERT_EQ(cache.Contains(1), true);
    ASSERT_EQ(cache.Contains(2), true);
    ASSERT_EQ(cache.Contains(3), true);
    PASS();
}

static void test_lru_cache_eviction() {
    TEST(lru_cache_eviction);
    LRUCache cache(2);
    cache.Add(1);
    cache.Add(2);
    cache.Add(3);
    ASSERT_EQ(cache.Contains(1), false);
    ASSERT_EQ(cache.Contains(2), true);
    ASSERT_EQ(cache.Contains(3), true);
    PASS();
}

static void test_lru_cache_remove() {
    TEST(lru_cache_remove);
    LRUCache cache(5);
    cache.Add(1);
    cache.Add(2);
    ASSERT_EQ(cache.Remove(1), true);
    ASSERT_EQ(cache.Contains(1), false);
    ASSERT_EQ(cache.Contains(2), true);
    PASS();
}

static void test_lru_cache_keys() {
    TEST(lru_cache_keys);
    LRUCache cache(5);
    cache.Add(10);
    cache.Add(20);
    cache.Add(30);
    auto keys = cache.Keys();
    ASSERT_EQ(keys.size(), 3u);
    PASS();
}

static void test_block_indexer_add_get() {
    TEST(block_indexer_add_get);
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes = {100, 200, 300};
    indexer.Add(hashes, "worker-1", "tier-0");

    auto entries = indexer.Get(100);
    ASSERT_EQ(entries.size(), 1u);
    ASSERT_EQ(entries[0].pod_id, "worker-1");
    ASSERT_EQ(entries[0].device_tier, "tier-0");
    PASS();
}

static void test_block_indexer_match_prefix() {
    TEST(block_indexer_match_prefix);
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes1 = {100, 200, 300};
    indexer.Add(hashes1, "worker-1", "tier-0");

    std::vector<BlockHash> hashes2 = {100, 200};
    indexer.Add(hashes2, "worker-2", "tier-0");

    std::vector<BlockHash> query = {100, 200, 300};
    auto matches = indexer.MatchLongestPrefix(query);
    ASSERT_EQ(matches["worker-1"], 3);
    ASSERT_EQ(matches["worker-2"], 2);
    PASS();
}

static void test_block_indexer_remove_pod() {
    TEST(block_indexer_remove_pod);
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes = {100, 200};
    indexer.Add(hashes, "worker-1", "tier-0");
    indexer.RemovePod("worker-1");

    auto entries = indexer.Get(100);
    ASSERT_EQ(entries.size(), 0u);

    auto pods = indexer.Pods();
    ASSERT_EQ(pods.size(), 0u);
    PASS();
}

static void test_token_processor() {
    TEST(token_processor);
    TokenProcessorConfig config;
    config.block_size_tokens = 4;
    ChunkedTokenProcessor processor(config);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto keys = processor.TokensToKVBlockKeys(0, tokens, "test-model");
    ASSERT_EQ(keys.size(), 2u);
    ASSERT_EQ(processor.BlockSize(), 4);
    PASS();
}

static void test_kv_cache_indexer_basic() {
    TEST(kv_cache_indexer_basic);
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");
    ASSERT_EQ(hashes.size(), 2u);

    indexer.AddWorker("worker-1", "tier-0", hashes);
    ASSERT_EQ(indexer.GetWorkerCount(), 1);

    auto workers = indexer.GetAllWorkers();
    ASSERT_EQ(workers.size(), 1u);
    ASSERT_EQ(workers[0], "worker-1");

    auto matches = indexer.MatchLongestPrefix(hashes);
    ASSERT_EQ(matches["worker-1"], 2);
    PASS();
}

static void test_kv_cache_indexer_score() {
    TEST(kv_cache_indexer_score);
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");

    indexer.AddWorker("worker-1", "tier-0", hashes);

    auto scores = indexer.ScoreTokens(tokens, "test-model");
    ASSERT_EQ(scores.count("worker-1"), 1u);
    ASSERT_EQ(scores["worker-1"] > 0, true);
    PASS();
}

static void test_kv_cache_indexer_remove_worker() {
    TEST(kv_cache_indexer_remove_worker);
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");

    indexer.AddWorker("worker-1", "tier-0", hashes);
    ASSERT_EQ(indexer.GetWorkerCount(), 1);

    indexer.RemoveWorker("worker-1");
    ASSERT_EQ(indexer.GetWorkerCount(), 0);
    PASS();
}

static void test_longest_prefix_scorer() {
    TEST(longest_prefix_scorer);
    KVBlockScorerConfig config;
    LongestPrefixScorer scorer(config);

    std::vector<BlockHash> keys = {100, 200, 300};
    std::map<BlockHash, std::vector<PodEntry>> key_to_pods;
    key_to_pods[100] = {{"w1", "tier-0"}, {"w2", "tier-0"}};
    key_to_pods[200] = {{"w1", "tier-0"}};
    key_to_pods[300] = {{"w1", "tier-0"}};

    auto scores = scorer.Score(keys, key_to_pods);
    ASSERT_EQ(scores.count("w1"), 1u);
    ASSERT_EQ(scores.count("w2"), 1u);
    ASSERT_TRUE(scores.at("w1") > scores.at("w2"));
    PASS();
}

static void test_global_indexer() {
    TEST(global_indexer);
    DestroyGlobalKVCacheIndexer();
    int result = CreateGlobalKVCacheIndexer("{\"block_size_tokens\": 4}");
    ASSERT_EQ(result, 1);

    auto* indexer = GetGlobalIndexer();
    ASSERT_EQ(indexer != nullptr, true);

    std::vector<uint32_t> tokens = {1, 2, 3, 4};
    auto hashes = indexer->ComputeBlockKeysFromTokens(tokens, "test-model");
    ASSERT_EQ(hashes.size(), 1u);

    indexer->AddWorker("gw-1", "tier-0", hashes);
    ASSERT_EQ(indexer->GetWorkerCount(), 1);

    DestroyGlobalKVCacheIndexer();
    PASS();
}

int main() {
    std::cout << "=== KV Indexer Tests ===" << std::endl;

    test_lru_cache_basic();
    test_lru_cache_eviction();
    test_lru_cache_remove();
    test_lru_cache_keys();
    test_block_indexer_add_get();
    test_block_indexer_match_prefix();
    test_block_indexer_remove_pod();
    test_token_processor();
    test_kv_cache_indexer_basic();
    test_kv_cache_indexer_score();
    test_kv_cache_indexer_remove_worker();
    test_longest_prefix_scorer();
    test_global_indexer();

    std::cout << "\n=== Results: " << tests_passed << " passed, " << tests_failed << " failed ===" << std::endl;
    return tests_failed > 0 ? 1 : 0;
}
