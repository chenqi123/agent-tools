#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include "scorers.h"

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

#define ASSERT_NEAR(a, b, eps) \
    do { if (std::abs((a) - (b)) > (eps)) { FAIL(#a " != " #b); return; } } while(0)

static void test_enforce_score_range() {
    TEST(enforce_score_range);
    ASSERT_NEAR(EnforceScoreRange(-0.5), 0.0, 1e-9);
    ASSERT_NEAR(EnforceScoreRange(0.3), 0.3, 1e-9);
    ASSERT_NEAR(EnforceScoreRange(1.5), 1.0, 1e-9);
    ASSERT_NEAR(EnforceScoreRange(0.0), 0.0, 1e-9);
    ASSERT_NEAR(EnforceScoreRange(1.0), 1.0, 1e-9);
    PASS();
}

static void test_queue_depth_scorer() {
    TEST(queue_depth_scorer);
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 0}, WorkerInfo{"w2", 5}, WorkerInfo{"w3", 10}
    };
    auto scores = ScoreQueueDepth(workers);
    ASSERT_EQ(scores.size(), 3u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.5, 1e-9);
    ASSERT_NEAR(scores[2].score, 0.0, 1e-9);
    PASS();
}

static void test_queue_depth_equal() {
    TEST(queue_depth_equal_queues);
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 5}, WorkerInfo{"w2", 5}
    };
    auto scores = ScoreQueueDepth(workers);
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 1.0, 1e-9);
    PASS();
}

static void test_kv_cache_utilization_scorer() {
    TEST(kv_cache_utilization_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.kv_cache_usage_percent = 0.3;
    WorkerInfo w2; w2.worker_id = "w2"; w2.kv_cache_usage_percent = 0.8;
    auto scores = ScoreKVCacheUtilization({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 0.7, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.2, 1e-9);
    PASS();
}

static void test_prefix_cache_scorer() {
    TEST(prefix_cache_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.match_blocks = 5; w1.total_blocks = 10;
    WorkerInfo w2; w2.worker_id = "w2"; w2.match_blocks = 0; w2.total_blocks = 10;
    auto scores = ScorePrefixCache({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 0.5, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.0, 1e-9);
    PASS();
}

static void test_session_affinity_scorer() {
    TEST(session_affinity_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.extra["session_affinity_match"] = "true";
    WorkerInfo w2; w2.worker_id = "w2";
    auto scores = ScoreSessionAffinity({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.5, 1e-9);
    PASS();
}

static void test_load_aware_scorer() {
    TEST(load_aware_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.queue_size = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.queue_size = 64;
    WorkerInfo w3; w3.worker_id = "w3"; w3.queue_size = 128;
    ScorerConfig config;
    config.threshold = 128;
    auto scores = ScoreLoadAware({w1, w2, w3}, config);
    ASSERT_EQ(scores.size(), 3u);
    ASSERT_NEAR(scores[0].score, 0.5, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.5 * (1.0 - 64.0 / 128.0), 1e-9);
    ASSERT_NEAR(scores[2].score, 0.0, 1e-9);
    PASS();
}

static void test_token_load_scorer() {
    TEST(token_load_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.token_load = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.token_load = 2097152;
    ScorerConfig config;
    config.queue_threshold_tokens = 4194304;
    auto scores = ScoreTokenLoad({w1, w2}, config);
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 1.0 - 2097152.0 / 4194304.0, 1e-9);
    PASS();
}

static void test_lora_affinity_scorer() {
    TEST(lora_affinity_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.active_models["model-a"] = 1; w1.max_active_models = 2; w1.target_model = "model-a";
    WorkerInfo w2; w2.worker_id = "w2"; w2.waiting_models["model-a"] = 1; w2.max_active_models = 1; w2.target_model = "model-a";
    WorkerInfo w3; w3.worker_id = "w3"; w3.max_active_models = 2; w3.target_model = "model-a";
    auto scores = ScoreLoraAffinity({w1, w2, w3});
    ASSERT_EQ(scores.size(), 3u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.6, 1e-9);
    ASSERT_NEAR(scores[2].score, 0.8, 1e-9);
    PASS();
}

static void test_running_requests_scorer() {
    TEST(running_requests_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.running_requests = 2;
    WorkerInfo w2; w2.worker_id = "w2"; w2.running_requests = 8;
    auto scores = ScoreRunningRequests({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.0, 1e-9);
    PASS();
}

static void test_no_hit_lru_scorer() {
    TEST(no_hit_lru_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.lru_position = 0;
    WorkerInfo w2; w2.worker_id = "w2"; w2.lru_position = -1;
    auto scores = ScoreNoHitLRU({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 1.0, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.0, 1e-9);
    PASS();
}

static void test_default_scorer() {
    TEST(default_scorer);
    std::vector<WorkerInfo> workers = {
        WorkerInfo{"w1", 0}, WorkerInfo{"w2", 0}
    };
    auto scores = ScoreDefault(workers);
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 0.5, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.5, 1e-9);
    PASS();
}

static void test_scorer_category() {
    TEST(scorer_category);
    ASSERT_EQ(static_cast<int>(GetScorerCategory("queue-depth-scorer")), static_cast<int>(ScorerCategoryType::Distribution));
    ASSERT_EQ(static_cast<int>(GetScorerCategory("lora-affinity-scorer")), static_cast<int>(ScorerCategoryType::Affinity));
    ASSERT_EQ(static_cast<int>(GetScorerCategory("composite-scorer")), static_cast<int>(ScorerCategoryType::Balance));
    PASS();
}

static void test_parse_workers_json() {
    TEST(parse_workers_json);
    std::string json = R"([
        {"worker_id": "w1", "queue_size": 5, "kv_cache_usage_percent": 0.3},
        {"worker_id": "w2", "queue_size": 10, "kv_cache_usage_percent": 0.8}
    ])";
    auto workers = ParseWorkersJSON(json);
    ASSERT_EQ(workers.size(), 2u);
    ASSERT_EQ(workers[0].worker_id, "w1");
    ASSERT_EQ(workers[0].queue_size, 5);
    ASSERT_NEAR(workers[0].kv_cache_usage_percent, 0.3, 1e-9);
    ASSERT_EQ(workers[1].worker_id, "w2");
    PASS();
}

static void test_worker_score_to_json() {
    TEST(worker_score_to_json);
    std::vector<WorkerScore> scores = {{"w1", 0.8}, {"w2", 0.3}};
    std::string json = WorkerScoreToJSON(scores);
    ASSERT_EQ(json.find("w1") != std::string::npos, true);
    ASSERT_EQ(json.find("w2") != std::string::npos, true);
    ASSERT_EQ(json.find("0.8") != std::string::npos, true);
    PASS();
}

static void test_precise_prefix_cache_scorer() {
    TEST(precise_prefix_cache_scorer);
    WorkerInfo w1; w1.worker_id = "w1"; w1.precise_match_blocks = 3; w1.total_blocks = 10;
    WorkerInfo w2; w2.worker_id = "w2"; w2.precise_match_blocks = 0; w2.total_blocks = 10;
    auto scores = ScorePrecisePrefixCache({w1, w2});
    ASSERT_EQ(scores.size(), 2u);
    ASSERT_NEAR(scores[0].score, 0.3, 1e-9);
    ASSERT_NEAR(scores[1].score, 0.0, 1e-9);
    PASS();
}

int main() {
    std::cout << "=== Scorer Tests ===" << std::endl;

    test_enforce_score_range();
    test_queue_depth_scorer();
    test_queue_depth_equal();
    test_kv_cache_utilization_scorer();
    test_prefix_cache_scorer();
    test_session_affinity_scorer();
    test_load_aware_scorer();
    test_token_load_scorer();
    test_lora_affinity_scorer();
    test_running_requests_scorer();
    test_no_hit_lru_scorer();
    test_default_scorer();
    test_scorer_category();
    test_parse_workers_json();
    test_worker_score_to_json();
    test_precise_prefix_cache_scorer();

    std::cout << "\n=== Results: " << tests_passed << " passed, " << tests_failed << " failed ===" << std::endl;
    return tests_failed > 0 ? 1 : 0;
}
