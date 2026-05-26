#include <iostream>
#include <cstring>
#include <cstdlib>
#include "c_api.h"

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

static void test_scorer_score_json() {
    TEST(scorer_score_json_queue_depth);
    const char* workers = R"([{"worker_id":"w1","queue_size":0},{"worker_id":"w2","queue_size":10}])";
    char* result = ScorerScoreJSON("queue-depth-scorer", "{}", workers);
    ASSERT_TRUE(result != nullptr);
    ASSERT_TRUE(std::strstr(result, "w1") != nullptr);
    ASSERT_TRUE(std::strstr(result, "w2") != nullptr);
    ScorerFreeString(result);
    PASS();
}

static void test_scorer_category() {
    TEST(scorer_category);
    char* cat = ScorerCategory("queue-depth-scorer");
    ASSERT_TRUE(cat != nullptr);
    ASSERT_TRUE(std::strcmp(cat, "distribution") == 0);
    ScorerFreeString(cat);

    cat = ScorerCategory("lora-affinity-scorer");
    ASSERT_TRUE(std::strcmp(cat, "affinity") == 0);
    ScorerFreeString(cat);

    cat = ScorerCategory("composite-scorer");
    ASSERT_TRUE(std::strcmp(cat, "balance") == 0);
    ScorerFreeString(cat);
    PASS();
}

static void test_scorer_list_types() {
    TEST(scorer_list_types);
    char* types = ScorerListTypes();
    ASSERT_TRUE(types != nullptr);
    ASSERT_TRUE(std::strstr(types, "queue-depth-scorer") != nullptr);
    ASSERT_TRUE(std::strstr(types, "latency-scorer") != nullptr);
    ScorerFreeString(types);
    PASS();
}

static void test_composite_scorer() {
    TEST(composite_scorer);
    const char* config = R"({"scorers":[{"type":"queue-depth-scorer","weight":1.0,"config":"{}"}]})";
    const char* workers = R"([{"worker_id":"w1","queue_size":0},{"worker_id":"w2","queue_size":10}])";
    char* result = CompositeScorerScoreJSON(config, workers);
    ASSERT_TRUE(result != nullptr);
    ASSERT_TRUE(std::strstr(result, "w1") != nullptr);
    ScorerFreeString(result);
    PASS();
}

static void test_composite_scorer_normalized() {
    TEST(composite_scorer_normalized);
    const char* config = R"({"scorers":[{"type":"queue-depth-scorer","weight":1.0,"config":"{}"}]})";
    const char* workers = R"([{"worker_id":"w1","queue_size":0},{"worker_id":"w2","queue_size":10}])";
    char* result = CompositeScorerScoreNormalizedJSON(config, workers);
    ASSERT_TRUE(result != nullptr);
    ASSERT_TRUE(std::strstr(result, "w1") != nullptr);
    ScorerFreeString(result);
    PASS();
}

static void test_composite_scorer_list_scorers() {
    TEST(composite_scorer_list_scorers);
    char* result = CompositeScorerListScorers();
    ASSERT_TRUE(result != nullptr);
    ASSERT_TRUE(std::strstr(result, "queue-depth-scorer") != nullptr);
    ScorerFreeString(result);
    PASS();
}

static void test_kv_cache_indexer_c_api() {
    TEST(kv_cache_indexer_c_api);
    DestroyKVCacheIndexer();
    int rc = CreateKVCacheIndexer("{\"block_size_tokens\":4,\"lru_capacity_per_server\":100}");
    ASSERT_EQ(rc, 1);

    uint32_t tokens[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int hash_count = AddWorkerWithTokens("w1", tokens, 8, "test-model", "tier-0");
    ASSERT_TRUE(hash_count > 0);

    int wc = GetWorkerCount();
    ASSERT_EQ(wc, 1);

    char* result_json = nullptr;
    int score_count = ScoreTokens(tokens, 8, "test-model", &result_json);
    ASSERT_TRUE(score_count > 0);
    ASSERT_TRUE(result_json != nullptr);
    ASSERT_TRUE(std::strstr(result_json, "w1") != nullptr);
    FreeString(result_json);

    int remove_rc = RemoveWorker("w1");
    ASSERT_EQ(remove_rc, 1);
    ASSERT_EQ(GetWorkerCount(), 0);

    DestroyKVCacheIndexer();
    PASS();
}

static void test_kv_cache_match_prefix_c_api() {
    TEST(kv_cache_match_prefix_c_api);
    DestroyKVCacheIndexer();
    CreateKVCacheIndexer("{\"block_size_tokens\":4}");

    uint32_t tokens[] = {1, 2, 3, 4, 5, 6, 7, 8};
    AddWorkerWithTokens("w1", tokens, 8, "test-model", "tier-0");

    char* block_keys_json = nullptr;
    int key_count = ComputeBlockKeys(tokens, 8, "test-model", &block_keys_json);
    ASSERT_TRUE(key_count > 0);
    FreeString(block_keys_json);

    char* match_json = nullptr;
    uint64_t hashes[] = {12345, 67890};
    int match_count = MatchLongestPrefix(hashes, 2, &match_json);
    FreeString(match_json);

    DestroyKVCacheIndexer();
    PASS();
}

static void test_speculative_entries_c_api() {
    TEST(speculative_entries_c_api);
    DestroyKVCacheIndexer();
    CreateKVCacheIndexer("{\"block_size_tokens\":4}");

    InitSpeculativeCache(2000);

    uint64_t hashes[] = {111, 222, 333};
    int rc = AddSpeculativeEntries("req-1", hashes, 3, "w1", "tier-0", 2000);
    ASSERT_EQ(rc, 1);

    rc = RemoveSpeculativeEntriesByRequestID("req-1");
    ASSERT_EQ(rc, 1);

    DestroyKVCacheIndexer();
    PASS();
}

static void test_null_inputs() {
    TEST(null_inputs);
    char* result = ScorerScoreJSON("queue-depth-scorer", "{}", nullptr);
    ASSERT_TRUE(result != nullptr);
    ScorerFreeString(result);

    result = CompositeScorerScoreJSON("{}", nullptr);
    ASSERT_TRUE(result != nullptr);
    ScorerFreeString(result);

    ASSERT_EQ(AddWorkerWithTokens(nullptr, nullptr, 0, nullptr, nullptr), 0);
    ASSERT_EQ(RemoveWorker(nullptr), 0);
    ASSERT_EQ(GetWorkerCount(), 0);
    PASS();
}

int main() {
    std::cout << "=== C API Tests ===" << std::endl;

    test_scorer_score_json();
    test_scorer_category();
    test_scorer_list_types();
    test_composite_scorer();
    test_composite_scorer_normalized();
    test_composite_scorer_list_scorers();
    test_kv_cache_indexer_c_api();
    test_kv_cache_match_prefix_c_api();
    test_speculative_entries_c_api();
    test_null_inputs();

    std::cout << "\n=== Results: " << tests_passed << " passed, " << tests_failed << " failed ===" << std::endl;
    return tests_failed > 0 ? 1 : 0;
}
