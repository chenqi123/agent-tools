#pragma once

#include <cstdint>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

EXPORT char* ScorerScoreJSON(const char* scorer_type, const char* config_json, const char* workers_json);
EXPORT char* ScorerCategory(const char* scorer_type);
EXPORT char* ScorerListTypes();
EXPORT void ScorerFreeString(char* str);

EXPORT char* CompositeScorerScoreJSON(const char* config_json, const char* workers_json);
EXPORT char* CompositeScorerScoreNormalizedJSON(const char* config_json, const char* workers_json);
EXPORT char* CompositeScorerListScorers();

EXPORT int CreateKVCacheIndexer(const char* config_json);
EXPORT void DestroyKVCacheIndexer();

EXPORT int AddWorkerWithTokens(const char* worker_id, const uint32_t* tokens, int token_count, const char* model_name, const char* device_tier);
EXPORT int AddWorkerWithHashes(const char* worker_id, const uint64_t* hashes, int hash_count, const char* device_tier);
EXPORT int RemoveWorker(const char* worker_id);

EXPORT int ScoreTokens(const uint32_t* tokens, int token_count, const char* model_name, char** result_json);
EXPORT int MatchLongestPrefix(const uint64_t* hashes, int hash_count, char** result_json);
EXPORT int GetAllWorkers(char** workers_json);
EXPORT int GetWorkerCount();
EXPORT int ComputeBlockKeys(const uint32_t* tokens, int token_count, const char* model_name, char** result_json);

EXPORT void FreeString(char* str);

EXPORT int AddSpeculativeEntries(const char* request_id, const uint64_t* hashes, int hash_count, const char* worker_id, const char* device_tier, int ttl_ms);
EXPORT int RemoveSpeculativeEntriesByRequestID(const char* request_id);
EXPORT int InitSpeculativeCache(int ttl_ms);

}
