#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <string>
#include <map>
#include "prefix_cache/kv_cache_indexer.h"

using namespace infer_router;

TEST(LRUCacheTest, Basic) {
    LRUCache cache(3);
    EXPECT_TRUE(cache.Add(1));
    EXPECT_TRUE(cache.Add(2));
    EXPECT_TRUE(cache.Add(3));
    EXPECT_TRUE(cache.Contains(1));
    EXPECT_TRUE(cache.Contains(2));
    EXPECT_TRUE(cache.Contains(3));
}

TEST(LRUCacheTest, Eviction) {
    LRUCache cache(2);
    cache.Add(1);
    cache.Add(2);
    cache.Add(3);
    EXPECT_FALSE(cache.Contains(1));
    EXPECT_TRUE(cache.Contains(2));
    EXPECT_TRUE(cache.Contains(3));
}

TEST(LRUCacheTest, Remove) {
    LRUCache cache(5);
    cache.Add(1);
    cache.Add(2);
    EXPECT_TRUE(cache.Remove(1));
    EXPECT_FALSE(cache.Contains(1));
    EXPECT_TRUE(cache.Contains(2));
}

TEST(LRUCacheTest, Keys) {
    LRUCache cache(5);
    cache.Add(10);
    cache.Add(20);
    cache.Add(30);
    auto keys = cache.Keys();
    EXPECT_EQ(keys.size(), 3u);
}

TEST(BlockIndexerTest, AddGet) {
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes = {100, 200, 300};
    indexer.Add(hashes, "worker-1", "tier-0");

    auto entries = indexer.Get(100);
    EXPECT_EQ(entries.size(), 1u);
    EXPECT_EQ(entries[0].pod_id, "worker-1");
    EXPECT_EQ(entries[0].device_tier, "tier-0");
}

TEST(BlockIndexerTest, MatchPrefix) {
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes1 = {100, 200, 300};
    indexer.Add(hashes1, "worker-1", "tier-0");

    std::vector<BlockHash> hashes2 = {100, 200};
    indexer.Add(hashes2, "worker-2", "tier-0");

    std::vector<BlockHash> query = {100, 200, 300};
    auto matches = indexer.MatchLongestPrefix(query);
    EXPECT_EQ(matches["worker-1"], 3);
    EXPECT_EQ(matches["worker-2"], 2);
}

TEST(BlockIndexerTest, RemovePod) {
    IndexerConfig config;
    BlockIndexer indexer(config);

    std::vector<BlockHash> hashes = {100, 200};
    indexer.Add(hashes, "worker-1", "tier-0");
    indexer.RemovePod("worker-1");

    auto entries = indexer.Get(100);
    EXPECT_EQ(entries.size(), 0u);

    auto pods = indexer.Pods();
    EXPECT_EQ(pods.size(), 0u);
}

TEST(TokenProcessorTest, Basic) {
    TokenProcessorConfig config;
    config.block_size_tokens = 4;
    ChunkedTokenProcessor processor(config);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto keys = processor.TokensToKVBlockKeys(0, tokens, "test-model");
    EXPECT_EQ(keys.size(), 2u);
    EXPECT_EQ(processor.BlockSize(), 4);
}

TEST(KVCacheIndexerTest, Basic) {
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");
    EXPECT_EQ(hashes.size(), 2u);

    indexer.AddWorker("worker-1", "tier-0", hashes);
    EXPECT_EQ(indexer.GetWorkerCount(), 1);

    auto workers = indexer.GetAllWorkers();
    EXPECT_EQ(workers.size(), 1u);
    EXPECT_EQ(workers[0], "worker-1");

    auto matches = indexer.MatchLongestPrefix(hashes);
    EXPECT_EQ(matches["worker-1"], 2);
}

TEST(KVCacheIndexerTest, Score) {
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");

    indexer.AddWorker("worker-1", "tier-0", hashes);

    auto scores = indexer.ScoreTokens(tokens, "test-model");
    EXPECT_TRUE(scores.count("worker-1") > 0);
    EXPECT_TRUE(scores["worker-1"] > 0);
}

TEST(KVCacheIndexerTest, RemoveWorker) {
    IndexerConfig config;
    config.block_size_tokens = 4;
    KVCacheIndexer indexer(config, nullptr, nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4};
    auto hashes = indexer.ComputeBlockKeysFromTokens(tokens, "test-model");

    indexer.AddWorker("worker-1", "tier-0", hashes);
    EXPECT_EQ(indexer.GetWorkerCount(), 1);

    indexer.RemoveWorker("worker-1");
    EXPECT_EQ(indexer.GetWorkerCount(), 0);
}

TEST(LongestPrefixScorerTest, Basic) {
    KVBlockScorerConfig config;
    LongestPrefixScorer scorer(config);

    std::vector<BlockHash> keys = {100, 200, 300};
    std::map<BlockHash, std::vector<PodEntry>> key_to_pods;
    key_to_pods[100] = {{"w1", "tier-0"}, {"w2", "tier-0"}};
    key_to_pods[200] = {{"w1", "tier-0"}};
    key_to_pods[300] = {{"w1", "tier-0"}};

    auto scores = scorer.Score(keys, key_to_pods);
    EXPECT_TRUE(scores.count("w1") > 0);
    EXPECT_TRUE(scores.count("w2") > 0);
    EXPECT_TRUE(scores.at("w1") > scores.at("w2"));
}

TEST(GlobalIndexerTest, Basic) {
    DestroyGlobalKVCacheIndexer();
    int result = CreateGlobalKVCacheIndexer("{\"block_size_tokens\": 4}");
    EXPECT_EQ(result, 0);

    auto* indexer = GetGlobalIndexer();
    EXPECT_TRUE(indexer != nullptr);

    std::vector<uint32_t> tokens = {1, 2, 3, 4};
    auto hashes = indexer->ComputeBlockKeysFromTokens(tokens, "test-model");
    EXPECT_EQ(hashes.size(), 1u);

    indexer->AddWorker("gw-1", "tier-0", hashes);
    EXPECT_EQ(indexer->GetWorkerCount(), 1);

    DestroyGlobalKVCacheIndexer();
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
