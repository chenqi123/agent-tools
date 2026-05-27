#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include <string>
#include "scorers.h"
#include "queue_depth_scorer.h"
#include "default_scorer.h"
#include "kv_cache_utilization_scorer.h"
#include "prefix_cache_scorer.h"
#include "session_affinity_scorer.h"
#include "load_aware_scorer.h"
#include "token_load_scorer.h"
#include "lora_affinity_scorer.h"
#include "running_requests_scorer.h"
#include "no_hit_lru_scorer.h"
#include "precise_prefix_cache_scorer.h"

using namespace infer_router;

TEST(ScorerUtilsTest, EnforceScoreRange) {
    EXPECT_NEAR(EnforceScoreRange(-0.5), 0.0, 1e-9);
    EXPECT_NEAR(EnforceScoreRange(0.3), 0.3, 1e-9);
    EXPECT_NEAR(EnforceScoreRange(1.5), 1.0, 1e-9);
    EXPECT_NEAR(EnforceScoreRange(0.0), 0.0, 1e-9);
    EXPECT_NEAR(EnforceScoreRange(1.0), 1.0, 1e-9);
}

TEST(QueueDepthScorerTest, Basic) {
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 0}, WorkerInfo{"w2", 5}, WorkerInfo{"w3", 10}
    };
    QueueDepthScorer scorer;
    auto scores = scorer.Score(workers);
    EXPECT_EQ(scores.size(), 3u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.5, 1e-9);
    EXPECT_NEAR(scores[2].score, 0.0, 1e-9);
}

TEST(QueueDepthScorerTest, EqualQueues) {
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 5}, WorkerInfo{"w2", 5}
    };
    QueueDepthScorer scorer;
    auto scores = scorer.Score(workers);
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 1.0, 1e-9);
}

TEST(KVCacheUtilizationScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.kv_cache_usage_percent = 0.3;
    WorkerInfo w2; w2.worker_id = "w2"; w2.kv_cache_usage_percent = 0.8;
    KVCacheUtilizationScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 0.7, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.2, 1e-9);
}

TEST(PrefixCacheScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.match_blocks = 5; w1.total_blocks = 10;
    WorkerInfo w2; w2.worker_id = "w2"; w2.match_blocks = 0; w2.total_blocks = 10;
    PrefixCacheScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 0.5, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.0, 1e-9);
}

TEST(SessionAffinityScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.extra["session_affinity_match"] = "true";
    WorkerInfo w2; w2.worker_id = "w2";
    SessionAffinityScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.5, 1e-9);
}

TEST(LoadAwareScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.queue_size = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.queue_size = 64;
    WorkerInfo w3; w3.worker_id = "w3"; w3.queue_size = 128;
    LoadAwareScorer scorer;
    scorer.Initialize(R"({"threshold": 128})");
    auto scores = scorer.Score({w1, w2, w3});
    EXPECT_EQ(scores.size(), 3u);
    EXPECT_NEAR(scores[0].score, 0.5, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.5 * (1.0 - 64.0 / 128.0), 1e-9);
    EXPECT_NEAR(scores[2].score, 0.0, 1e-9);
}

TEST(TokenLoadScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.token_load = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.token_load = 2097152;
    TokenLoadScorer scorer;
    scorer.Initialize(R"({"queue_threshold_tokens": 4194304})");
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 1.0 - 2097152.0 / 4194304.0, 1e-9);
}

TEST(LoraAffinityScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.active_models["model-a"] = 1; w1.max_active_models = 2; w1.target_model = "model-a";
    WorkerInfo w2; w2.worker_id = "w2"; w2.waiting_models["model-a"] = 1; w2.max_active_models = 1; w2.target_model = "model-a";
    WorkerInfo w3; w3.worker_id = "w3"; w3.max_active_models = 2; w3.target_model = "model-a";
    LoraAffinityScorer scorer;
    auto scores = scorer.Score({w1, w2, w3});
    EXPECT_EQ(scores.size(), 3u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.6, 1e-9);
    EXPECT_NEAR(scores[2].score, 0.8, 1e-9);
}

TEST(RunningRequestsScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.running_requests = 2;
    WorkerInfo w2; w2.worker_id = "w2"; w2.running_requests = 8;
    RunningRequestsScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.0, 1e-9);
}

TEST(NoHitLRUScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.lru_position = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.lru_position = -1;
    NoHitLRUScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 1.0, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.0, 1e-9);
}

TEST(DefaultScorerTest, Basic) {
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 0}, WorkerInfo{"w2", 0}
    };
    DefaultScorer scorer;
    auto scores = scorer.Score(workers);
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 0.5, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.5, 1e-9);
}

TEST(ScorerCategoryTest, Basic) {
    EXPECT_EQ(GetScorerCategory("queue-depth-scorer"), ScorerCategoryType::Distribution);
    EXPECT_EQ(GetScorerCategory("lora-affinity-scorer"), ScorerCategoryType::Affinity);
    EXPECT_EQ(GetScorerCategory("composite-scorer"), ScorerCategoryType::Balance);
}

TEST(ParseWorkersJSONTest, Basic) {
    std::string json = R"([
        {"worker_id": "w1", "queue_size": 5, "kv_cache_usage_percent": 0.3},
        {"worker_id": "w2", "queue_size": 10, "kv_cache_usage_percent": 0.8}
    ])";
    auto workers = ParseWorkersJSON(json);
    EXPECT_EQ(workers.size(), 2u);
    EXPECT_EQ(workers[0].worker_id, "w1");
    EXPECT_EQ(workers[0].queue_size, 5);
    EXPECT_NEAR(workers[0].kv_cache_usage_percent, 0.3, 1e-9);
    EXPECT_EQ(workers[1].worker_id, "w2");
}

TEST(WorkerScoreToJSONTest, Basic) {
    std::vector<WorkerScore> scores = {{"w1", 0.8}, {"w2", 0.3}};
    std::string json = WorkerScoreToJSON(scores);
    EXPECT_TRUE(json.find("w1") != std::string::npos);
    EXPECT_TRUE(json.find("w2") != std::string::npos);
    EXPECT_TRUE(json.find("0.8") != std::string::npos);
}

TEST(PrecisePrefixCacheScorerTest, Basic) {
    WorkerInfo w1; w1.worker_id = "w1"; w1.precise_match_blocks = 3; w1.total_blocks = 10;
    WorkerInfo w2; w2.worker_id = "w2"; w2.precise_match_blocks = 0; w2.total_blocks = 10;
    PrecisePrefixCacheScorer scorer;
    auto scores = scorer.Score({w1, w2});
    EXPECT_EQ(scores.size(), 2u);
    EXPECT_NEAR(scores[0].score, 0.3, 1e-9);
    EXPECT_NEAR(scores[1].score, 0.0, 1e-9);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
