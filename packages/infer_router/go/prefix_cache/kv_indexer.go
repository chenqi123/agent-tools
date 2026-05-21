/*
Prefix Cache Indexer - 高性能 KV Cache 索引器

纯 Go 实现的 KV Cache 索引器，不依赖 llm-d 模块

完整对应 llm-d 的 kvcache.NewKVCacheIndexer 架构:
├── TokenProcessor (token -> hash 转换)
├── KVBlockScorer (基于前缀匹配的 Pod 评分)
└── Indexer (底层块索引存储)

主要功能:
- 支持 token 序列的前缀哈希索引
- 每个 Worker 独立的 LRU 缓存
- 前缀匹配：给定请求的 token 序列，找到最长匹配前缀的 Worker
- 基于权重的评分策略
- 线程安全的并发访问
*/

package main

// #include <stdlib.h>
// #include <stdint.h>
import "C"

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"sync"
	"time"
	"unsafe"

	"github.com/ReneKroon/ttlcache/v2"
	lru "github.com/hashicorp/golang-lru/v2"
)

// ============================================================================
// 配置定义
// ============================================================================

const (
	DefaultBlockSizeTokens = 128
	DefaultLRUCapacity     = 10000
	MaxPrefixBlocks        = 256
)

// Config 索引器配置
type Config struct {
	LRUCapacityPerServer int       `json:"lru_capacity_per_server"`
	BlockSizeTokens      int       `json:"block_size_tokens"`
	MaxPrefixBlocks      int       `json:"max_prefix_blocks"`
	HashSeed             string    `json:"hash_seed"`
	ScoringStrategy      string    `json:"scoring_strategy"`
	MediumWeights        []float64 `json:"medium_weights"`  // per-tier weights
	SpeculativeTTL       int       `json:"speculative_ttl"` // TTL in milliseconds for speculative entries
}

// DefaultConfig 默认配置
var DefaultConfig = Config{
	LRUCapacityPerServer: DefaultLRUCapacity,
	BlockSizeTokens:      DefaultBlockSizeTokens,
	MaxPrefixBlocks:      MaxPrefixBlocks,
	HashSeed:             "",
	ScoringStrategy:      "LongestPrefix",
	MediumWeights:        []float64{1.0},
	SpeculativeTTL:       2000, // 2 seconds default
}

// ============================================================================
// Speculative Entry (用于 PreRequest 机制)
// ============================================================================

type speculativeEntries struct {
	blockKeys  []blockHash
	podEntries []PodEntry
}

// ============================================================================
// 底层块索引 (对应 kvblock.Index)
// ============================================================================

// blockHash 是缓存块的哈希类型
type blockHash uint64

// podSet 保存持有特定哈希的 Pod 集合
type podSet map[string]struct{}

// PodEntry 表示一个 Pod 的缓存条目
type PodEntry struct {
	PodID      string
	DeviceTier string
}

// Indexer 维护每个 Worker 的 LRU 缓存和用于查找持有特定哈希的 Worker 的数据结构
// 对应 llm-d 的 kvblock.Index
type Indexer struct {
	mu             sync.RWMutex
	hashToPods     map[blockHash][]PodEntry                   // 查找缓存了特定哈希的 Worker
	podToLRU       map[string]*lru.Cache[blockHash, struct{}] // 每个 Worker 的 LRU 缓存
	defaultLRUSize int
}

// NewBlockIndexer 创建底层块索引
func NewBlockIndexer(config Config) *Indexer {
	if config.LRUCapacityPerServer <= 0 {
		config.LRUCapacityPerServer = DefaultConfig.LRUCapacityPerServer
	}

	return &Indexer{
		hashToPods:     make(map[blockHash][]PodEntry),
		podToLRU:       make(map[string]*lru.Cache[blockHash, struct{}]),
		defaultLRUSize: config.LRUCapacityPerServer,
	}
}

// Add 添加哈希到缓存
func (i *Indexer) Add(hashes []blockHash, podID string, deviceTier string) {
	i.mu.Lock()
	defer i.mu.Unlock()

	lruForPod, exists := i.podToLRU[podID]
	if !exists {
		newLRU, _ := lru.NewWithEvict[blockHash, struct{}](i.defaultLRUSize, func(hash blockHash, _ struct{}) {
			i.removeHashFromIndexLocked(hash, podID)
		})
		i.podToLRU[podID] = newLRU
		lruForPod = newLRU
	}

	for _, hash := range hashes {
		lruForPod.Add(hash, struct{}{})

		podIDs := i.hashToPods[hash]
		found := false
		for _, p := range podIDs {
			if p.PodID == podID {
				found = true
				break
			}
		}
		if !found {
			i.hashToPods[hash] = append(podIDs, PodEntry{PodID: podID, DeviceTier: deviceTier})
		}
	}
}

// Get 返回持有给定哈希的 Pod 条目
func (i *Indexer) Get(hash blockHash) []PodEntry {
	i.mu.RLock()
	defer i.mu.RUnlock()

	entries := i.hashToPods[hash]
	if entries == nil {
		return nil
	}

	res := make([]PodEntry, len(entries))
	copy(res, entries)
	return res
}

// GetByHash 返回给定哈希的 Pod 列表
func (i *Indexer) GetByHash(hash blockHash) map[string]struct{} {
	entries := i.Get(hash)
	res := make(map[string]struct{})
	for _, e := range entries {
		res[e.PodID] = struct{}{}
	}
	return res
}

// RemovePod 从索引中移除 Worker 及其所有条目
func (i *Indexer) RemovePod(podID string) {
	i.mu.Lock()
	defer i.mu.Unlock()

	lruCache, exists := i.podToLRU[podID]
	if !exists {
		return
	}

	for _, hash := range lruCache.Keys() {
		lruCache.Remove(hash)
	}

	delete(i.podToLRU, podID)
}

// Pods 返回所有当前跟踪的 Worker 列表
func (i *Indexer) Pods() []string {
	i.mu.RLock()
	defer i.mu.RUnlock()

	pods := make([]string, 0, len(i.podToLRU))
	for pod := range i.podToLRU {
		pods = append(pods, pod)
	}
	return pods
}

// MatchLongestPrefix 查找最长前缀匹配
func (i *Indexer) MatchLongestPrefix(hashes []blockHash) map[string]int {
	i.mu.RLock()
	defer i.mu.RUnlock()

	results := make(map[string]int)

	for _, hash := range hashes {
		pods, ok := i.hashToPods[hash]
		if !ok || len(pods) == 0 {
			break
		}
		for _, pod := range pods {
			results[pod.PodID]++
		}
	}

	return results
}

// GetKeyToPods 获取 key 到 pods 的映射
func (i *Indexer) GetKeyToPods(hashes []blockHash) map[blockHash][]PodEntry {
	i.mu.RLock()
	defer i.mu.RUnlock()

	result := make(map[blockHash][]PodEntry)
	for _, h := range hashes {
		if entries, ok := i.hashToPods[h]; ok {
			result[h] = entries
		}
	}
	return result
}

// AddSpeculativeHash 添加推测性哈希（不经过 LRU，直接添加到索引）
func (i *Indexer) AddSpeculativeHash(hash blockHash, pod PodEntry) {
	i.mu.Lock()
	defer i.mu.Unlock()

	podIDs := i.hashToPods[hash]
	found := false
	for _, p := range podIDs {
		if p.PodID == pod.PodID {
			found = true
			break
		}
	}
	if !found {
		i.hashToPods[hash] = append(podIDs, pod)
	}
}

// RemoveSpeculativeEntries 从索引中移除推测条目
func (i *Indexer) RemoveSpeculativeEntries(requestID string, entries *speculativeEntries) {
	i.mu.Lock()
	defer i.mu.Unlock()

	for _, hash := range entries.blockKeys {
		if podEntries, ok := i.hashToPods[hash]; ok {
			newEntries := make([]PodEntry, 0, len(podEntries))
			for _, p := range podEntries {
				found := false
				for _, entry := range entries.podEntries {
					if p.PodID == entry.PodID {
						found = true
						break
					}
				}
				if !found {
					newEntries = append(newEntries, p)
				}
			}
			if len(newEntries) == 0 {
				delete(i.hashToPods, hash)
			} else {
				i.hashToPods[hash] = newEntries
			}
		}
	}
}

func (i *Indexer) removeHashFromIndexLocked(hash blockHash, podID string) {
	if entries, ok := i.hashToPods[hash]; ok {
		newEntries := make([]PodEntry, 0, len(entries))
		for _, e := range entries {
			if e.PodID != podID {
				newEntries = append(newEntries, e)
			}
		}
		if len(newEntries) == 0 {
			delete(i.hashToPods, hash)
		} else {
			i.hashToPods[hash] = newEntries
		}
	}
}

// ============================================================================
// Token Processor (对应 kvblock.TokenProcessor)
// ============================================================================

// TokenProcessorConfig Token处理器配置
type TokenProcessorConfig struct {
	BlockSizeTokens int    `json:"block_size_tokens"`
	HashSeed        string `json:"hash_seed"`
	initHash        uint64
}

// DefaultTokenProcessorConfig 默认配置
func DefaultTokenProcessorConfig() TokenProcessorConfig {
	return TokenProcessorConfig{
		BlockSizeTokens: DefaultBlockSizeTokens,
		HashSeed:        "",
	}
}

// TokenProcessor 定义 token 转 hash 的接口
type TokenProcessor interface {
	TokensToKVBlockKeys(parentKey blockHash, tokens []uint32, modelName string) ([]blockHash, error)
	BlockSize() int
}

// ChunkedTokenProcessor 是 TokenProcessor 的实现
// 将 token 序列分块并计算每块的哈希
type ChunkedTokenProcessor struct {
	config    TokenProcessorConfig
	blockSize int
	hashSeed  uint64
}

// NewChunkedTokenProcessor 创建 TokenProcessor
func NewChunkedTokenProcessor(config TokenProcessorConfig) *ChunkedTokenProcessor {
	if config.BlockSizeTokens <= 0 {
		config.BlockSizeTokens = DefaultBlockSizeTokens
	}

	seed := config.HashSeed
	if seed == "" {
		seed = "none"
	}

	h := fnv.New64a()
	h.Write([]byte(seed))
	hashSeed := h.Sum64()

	return &ChunkedTokenProcessor{
		config:    config,
		blockSize: config.BlockSizeTokens,
		hashSeed:  hashSeed,
	}
}

// TokensToKVBlockKeys 将 token 序列转换为块哈希
func (t *ChunkedTokenProcessor) TokensToKVBlockKeys(parentKey blockHash, tokens []uint32, modelName string) ([]blockHash, error) {
	if len(tokens) == 0 {
		return nil, nil
	}

	hashes := make([]blockHash, 0, (len(tokens)+t.blockSize-1)/t.blockSize)
	var prevHash blockHash = parentKey

	for i := 0; i < len(tokens); i += t.blockSize {
		end := i + t.blockSize
		if end > len(tokens) {
			end = len(tokens)
		}

		blockTokens := tokens[i:end]
		hash := t.hashBlock(blockTokens, prevHash, modelName)
		hashes = append(hashes, hash)
		prevHash = hash
	}

	return hashes, nil
}

// BlockSize 返回块大小
func (t *ChunkedTokenProcessor) BlockSize() int {
	return t.blockSize
}

// hashBlock 计算一块 token 的哈希
func (t *ChunkedTokenProcessor) hashBlock(tokens []uint32, prevHash blockHash, modelName string) blockHash {
	h := fnv.New64a()

	h.Write([]byte(modelName))
	h.Write(t.uint32sToBytes(tokens))

	if prevHash != 0 {
		h.Write([]byte(fmt.Sprintf("%d", prevHash)))
	}

	return blockHash(h.Sum64())
}

func (t *ChunkedTokenProcessor) uint32sToBytes(tokens []uint32) []byte {
	result := make([]byte, len(tokens)*4)
	for i, v := range tokens {
		result[i*4] = byte(v)
		result[i*4+1] = byte(v >> 8)
		result[i*4+2] = byte(v >> 16)
		result[i*4+3] = byte(v >> 24)
	}
	return result
}

// ============================================================================
// KVBlock Scorer (对应 kvcache.KVBlockScorer)
// ============================================================================

// KVScoringStrategy 评分策略
type KVScoringStrategy string

const (
	LongestPrefixMatch KVScoringStrategy = "LongestPrefix"
)

// KVBlockScorerConfig 评分器配置
type KVBlockScorerConfig struct {
	ScoringStrategy KVScoringStrategy `json:"scoring_strategy"`
	MediumWeights   []float64         `json:"medium_weights"` // per-tier weights
}

// DefaultKVBlockScorerConfig 默认评分器配置
func DefaultKVBlockScorerConfig() KVBlockScorerConfig {
	return KVBlockScorerConfig{
		ScoringStrategy: LongestPrefixMatch,
		MediumWeights:   []float64{1.0},
	}
}

// KVBlockScorer 定义评分接口
type KVBlockScorer interface {
	Strategy() KVScoringStrategy
	Score(ctx context.Context, keys []blockHash, keyToPods map[blockHash][]PodEntry) (map[string]float64, error)
}

// LongestPrefixScorer 基于最长前缀匹配的评分器
type LongestPrefixScorer struct {
	mediumWeights map[string]float64
}

// NewLongestPrefixScorer 创建最长前缀评分器
func NewLongestPrefixScorer(config KVBlockScorerConfig) *LongestPrefixScorer {
	weights := make(map[string]float64)
	for i, w := range config.MediumWeights {
		weights[fmt.Sprintf("tier-%d", i)] = w
	}
	if len(weights) == 0 {
		weights["tier-0"] = 1.0
	}
	return &LongestPrefixScorer{
		mediumWeights: weights,
	}
}

// Strategy 返回评分策略
func (s *LongestPrefixScorer) Strategy() KVScoringStrategy {
	return LongestPrefixMatch
}

// fillMaxWeights 填充每个 pod 的最大权重
func (s *LongestPrefixScorer) fillMaxWeights(dst map[string]float64, entries []PodEntry) {
	for _, entry := range entries {
		weight := s.mediumWeights[entry.DeviceTier]
		if weight == 0 {
			weight = 1.0
		}
		if cur, exists := dst[entry.PodID]; !exists || weight > cur {
			dst[entry.PodID] = weight
		}
	}
}

// Score 实现最长前缀评分逻辑
func (s *LongestPrefixScorer) Score(ctx context.Context, keys []blockHash, keyToPods map[blockHash][]PodEntry) (map[string]float64, error) {
	if len(keys) == 0 {
		return make(map[string]float64), nil
	}

	podScores := make(map[string]float64)
	curWeights := make(map[string]float64)
	activePods := make(map[string]struct{})

	s.fillMaxWeights(curWeights, keyToPods[keys[0]])
	for pod, w := range curWeights {
		activePods[pod] = struct{}{}
		podScores[pod] = w
	}

	for i := 1; i < len(keys); i++ {
		if len(activePods) == 0 {
			break
		}

		clear(curWeights)
		s.fillMaxWeights(curWeights, keyToPods[keys[i]])

		for pod := range activePods {
			if w, exists := curWeights[pod]; exists {
				podScores[pod] += w
			} else {
				delete(activePods, pod)
			}
		}
	}

	return podScores, nil
}

// ============================================================================
// 高层 KVCacheIndexer (对应 kvcache.Indexer)
// ============================================================================

// KVCacheIndexer 高层索引器，整合 TokenProcessor、KVBlockScorer 和底层 Indexer
type KVCacheIndexer struct {
	config         Config
	tokenProcessor TokenProcessor
	scorer         KVBlockScorer
	blockIndexer   *Indexer

	workerCounter uint64
}

// NewKVCacheIndexer 创建高层索引器
// 对应 llm-d 的 kvcache.NewKVCacheIndexer
func NewKVCacheIndexer(config Config, tokenProcessor TokenProcessor, scorer KVBlockScorer) *KVCacheIndexer {
	if tokenProcessor == nil {
		tokenProcessor = NewChunkedTokenProcessor(DefaultTokenProcessorConfig())
	}
	if scorer == nil {
		scorer = NewLongestPrefixScorer(DefaultKVBlockScorerConfig())
	}

	return &KVCacheIndexer{
		config:         config,
		tokenProcessor: tokenProcessor,
		scorer:         scorer,
		blockIndexer:   NewBlockIndexer(config),
	}
}

// ComputeBlockKeysFromTokens 将 token 序列转换为块哈希
func (k *KVCacheIndexer) ComputeBlockKeysFromTokens(tokens []uint32, modelName string) ([]blockHash, error) {
	return k.tokenProcessor.TokensToKVBlockKeys(0, tokens, modelName)
}

// ScoreTokens 对 token 序列进行评分，返回每个 worker 的分数
func (k *KVCacheIndexer) ScoreTokens(ctx context.Context, tokens []uint32, modelName string) (map[string]float64, error) {
	keys, err := k.ComputeBlockKeysFromTokens(tokens, modelName)
	if err != nil {
		return nil, err
	}

	keyToPods := k.blockIndexer.GetKeyToPods(keys)
	return k.scorer.Score(ctx, keys, keyToPods)
}

// AddWorker 添加 worker 及其缓存的块哈希
func (k *KVCacheIndexer) AddWorker(workerID string, deviceTier string, hashes []blockHash) {
	k.blockIndexer.Add(hashes, workerID, deviceTier)
}

// RemoveWorker 移除 worker
func (k *KVCacheIndexer) RemoveWorker(workerID string) {
	k.blockIndexer.RemovePod(workerID)
}

// GetWorkerCount 获取 worker 数量
func (k *KVCacheIndexer) GetWorkerCount() int {
	return len(k.blockIndexer.Pods())
}

// GetAllWorkers 获取所有 worker
func (k *KVCacheIndexer) GetAllWorkers() []string {
	return k.blockIndexer.Pods()
}

// MatchLongestPrefix 查找最长前缀匹配
func (k *KVCacheIndexer) MatchLongestPrefix(hashes []blockHash) map[string]int {
	return k.blockIndexer.MatchLongestPrefix(hashes)
}

// ============================================================================
// 全局单例管理
// ============================================================================

var (
	globalIndexer          *KVCacheIndexer
	indexerOnce            sync.Once
	globalConfig           Config
	speculativeCache       *ttlcache.Cache
	speculativeTTLDuration time.Duration
	speculativeCacheOnce   sync.Once
)

// GetGlobalIndexer 获取全局单例索引器
func GetGlobalIndexer() *KVCacheIndexer {
	indexerOnce.Do(func() {
		globalIndexer = NewKVCacheIndexer(globalConfig, nil, nil)
	})
	return globalIndexer
}

// initSpeculativeCache 初始化推测缓存
func initSpeculativeCache(ttlMs int) {
	speculativeCacheOnce.Do(func() {
		ttl := time.Duration(ttlMs) * time.Millisecond
		if ttl <= 0 {
			ttl = 2 * time.Second
		}
		speculativeTTLDuration = ttl
		speculativeCache = ttlcache.NewCache()
		speculativeCache.SetTTL(ttl)
		speculativeCache.SetExpirationCallback(func(key string, value interface{}) {
			if entries, ok := value.(*speculativeEntries); ok {
				globalIndexer.blockIndexer.RemoveSpeculativeEntries(key, entries)
			}
		})
	})
}

// addSpeculativeEntries 添加推测条目到索引器（内部函数）
func addSpeculativeEntries(requestID string, blockKeys []blockHash, podEntries []PodEntry, ttlMs int) {
	if speculativeCache == nil {
		initSpeculativeCache(ttlMs)
	}

	entries := &speculativeEntries{
		blockKeys:  blockKeys,
		podEntries: podEntries,
	}

	speculativeCache.Set(requestID, entries)

	for _, hash := range blockKeys {
		for _, pod := range podEntries {
			globalIndexer.blockIndexer.AddSpeculativeHash(hash, pod)
		}
	}
}

// removeSpeculativeEntries 移除推测条目（内部函数）
func removeSpeculativeEntries(requestID string) {
	if speculativeCache != nil {
		speculativeCache.Remove(requestID)
	}
}

// ============================================================================
// CGO 导出接口
// ============================================================================

// WorkerMatchResult 表示匹配结果
type WorkerMatchResult struct {
	WorkerID    string  `json:"worker_id"`
	MatchBlocks int     `json:"match_blocks"`
	TotalBlocks int     `json:"total_blocks"`
	Score       float64 `json:"score"`
}

// WorkerScoreResult 表示评分结果
type WorkerScoreResult struct {
	WorkerID string  `json:"worker_id"`
	Score    float64 `json:"score"`
}

//export CreateKVCacheIndexer
func CreateKVCacheIndexer(configJSON *C.char) C.int {
	cfg := DefaultConfig

	if configJSON != nil {
		configStr := C.GoString(configJSON)
		if configStr != "" {
			if err := json.Unmarshal([]byte(configStr), &cfg); err != nil {
				fmt.Printf("Failed to parse config: %v\n", err)
				return 0
			}
		}
	}

	globalConfig = cfg

	indexerOnce.Do(func() {
		globalIndexer = NewKVCacheIndexer(cfg, nil, nil)
	})

	return 1
}

//export DestroyKVCacheIndexer
func DestroyKVCacheIndexer() {
	globalIndexer = nil
}

//export AddWorkerWithTokens
func AddWorkerWithTokens(workerID *C.char, tokens *C.uint32_t, tokenCount C.int, modelName *C.char, deviceTier *C.char) C.int {
	if globalIndexer == nil || workerID == nil || tokens == nil || tokenCount <= 0 {
		return 0
	}

	workerIDStr := C.GoString(workerID)
	modelNameStr := C.GoString(modelName)
	deviceTierStr := C.GoString(deviceTier)
	if deviceTierStr == "" {
		deviceTierStr = "tier-0"
	}

	tokenSlice := (*[1 << 30]C.uint32_t)(unsafe.Pointer(tokens))[:tokenCount:tokenCount]
	goTokens := make([]uint32, tokenCount)
	for i := 0; i < int(tokenCount); i++ {
		goTokens[i] = uint32(tokenSlice[i])
	}

	hashes, err := globalIndexer.ComputeBlockKeysFromTokens(goTokens, modelNameStr)
	if err != nil {
		return 0
	}

	globalIndexer.AddWorker(workerIDStr, deviceTierStr, hashes)
	return C.int(len(hashes))
}

//export AddWorkerWithHashes
func AddWorkerWithHashes(workerID *C.char, hashes *C.uint64_t, hashCount C.int, deviceTier *C.char) C.int {
	if globalIndexer == nil || workerID == nil || hashes == nil || hashCount <= 0 {
		return 0
	}

	workerIDStr := C.GoString(workerID)
	deviceTierStr := C.GoString(deviceTier)
	if deviceTierStr == "" {
		deviceTierStr = "tier-0"
	}

	hashSlice := (*[1 << 30]C.uint64_t)(unsafe.Pointer(hashes))[:hashCount:hashCount]
	goHashes := make([]blockHash, hashCount)
	for i := 0; i < int(hashCount); i++ {
		goHashes[i] = blockHash(hashSlice[i])
	}

	globalIndexer.AddWorker(workerIDStr, deviceTierStr, goHashes)
	return 1
}

//export RemoveWorker
func RemoveWorker(workerID *C.char) C.int {
	if globalIndexer == nil || workerID == nil {
		return 0
	}

	workerIDStr := C.GoString(workerID)
	globalIndexer.RemoveWorker(workerIDStr)
	return 1
}

//export ScoreTokens
func ScoreTokens(tokens *C.uint32_t, tokenCount C.int, modelName *C.char, resultJSON **C.char) C.int {
	if globalIndexer == nil || tokens == nil || tokenCount <= 0 {
		return 0
	}

	modelNameStr := C.GoString(modelName)
	if modelNameStr == "" {
		modelNameStr = "default"
	}

	tokenSlice := (*[1 << 30]C.uint32_t)(unsafe.Pointer(tokens))[:tokenCount:tokenCount]
	goTokens := make([]uint32, tokenCount)
	for i := 0; i < int(tokenCount); i++ {
		goTokens[i] = uint32(tokenSlice[i])
	}

	ctx := context.Background()
	scores, err := globalIndexer.ScoreTokens(ctx, goTokens, modelNameStr)
	if err != nil {
		return 0
	}

	results := make([]WorkerScoreResult, 0, len(scores))
	for workerID, score := range scores {
		results = append(results, WorkerScoreResult{
			WorkerID: workerID,
			Score:    score,
		})
	}

	resultBytes, err := json.Marshal(results)
	if err != nil {
		return 0
	}

	resultStr := C.CString(string(resultBytes))
	*resultJSON = resultStr

	return C.int(len(results))
}

//export MatchLongestPrefix
func MatchLongestPrefix(hashes *C.uint64_t, hashCount C.int, resultJSON **C.char) C.int {
	if globalIndexer == nil || hashes == nil || hashCount <= 0 {
		return 0
	}

	hashSlice := (*[1 << 30]C.uint64_t)(unsafe.Pointer(hashes))[:hashCount:hashCount]
	goHashes := make([]blockHash, hashCount)
	for i := 0; i < int(hashCount); i++ {
		goHashes[i] = blockHash(hashSlice[i])
	}

	matches := globalIndexer.MatchLongestPrefix(goHashes)

	results := make([]WorkerMatchResult, 0, len(matches))
	for workerID, matchLen := range matches {
		results = append(results, WorkerMatchResult{
			WorkerID:    workerID,
			MatchBlocks: matchLen,
			TotalBlocks: len(goHashes),
			Score:       float64(matchLen) / float64(len(goHashes)),
		})
	}

	resultBytes, err := json.Marshal(results)
	if err != nil {
		return 0
	}

	resultStr := C.CString(string(resultBytes))
	*resultJSON = resultStr

	return C.int(len(results))
}

//export GetAllWorkers
func GetAllWorkers(workersJSON **C.char) C.int {
	if globalIndexer == nil {
		return 0
	}

	pods := globalIndexer.GetAllWorkers()

	resultBytes, err := json.Marshal(pods)
	if err != nil {
		return 0
	}

	resultStr := C.CString(string(resultBytes))
	*workersJSON = resultStr

	return C.int(len(pods))
}

//export GetWorkerCount
func GetWorkerCount() C.int {
	if globalIndexer == nil {
		return 0
	}
	return C.int(globalIndexer.GetWorkerCount())
}

//export ComputeBlockKeys
func ComputeBlockKeys(tokens *C.uint32_t, tokenCount C.int, modelName *C.char, resultJSON **C.char) C.int {
	if globalIndexer == nil || tokens == nil || tokenCount <= 0 {
		return 0
	}

	modelNameStr := C.GoString(modelName)
	if modelNameStr == "" {
		modelNameStr = "default"
	}

	tokenSlice := (*[1 << 30]C.uint32_t)(unsafe.Pointer(tokens))[:tokenCount:tokenCount]
	goTokens := make([]uint32, tokenCount)
	for i := 0; i < int(tokenCount); i++ {
		goTokens[i] = uint32(tokenSlice[i])
	}

	hashesResult, err := globalIndexer.ComputeBlockKeysFromTokens(goTokens, modelNameStr)
	if err != nil {
		return 0
	}

	hashCount := len(hashesResult)
	if hashCount == 0 {
		return 0
	}

	resultBytes, err := json.Marshal(hashesResult)
	if err != nil {
		return 0
	}

	resultStr := C.CString(string(resultBytes))
	*resultJSON = resultStr

	return C.int(hashCount)
}

//export FreeString
func FreeString(str *C.char) {
	if str != nil {
		C.free(unsafe.Pointer(str))
	}
}

//export AddSpeculativeEntries
func AddSpeculativeEntries(requestID *C.char, hashes *C.uint64_t, hashCount C.int, workerID *C.char, deviceTier *C.char, ttlMs C.int) C.int {
	if globalIndexer == nil || requestID == nil || hashes == nil || hashCount <= 0 || workerID == nil {
		return 0
	}

	requestIDStr := C.GoString(requestID)
	workerIDStr := C.GoString(workerID)
	deviceTierStr := C.GoString(deviceTier)
	if deviceTierStr == "" {
		deviceTierStr = "tier-0"
	}

	hashSlice := (*[1 << 30]C.uint64_t)(unsafe.Pointer(hashes))[:hashCount:hashCount]
	goHashes := make([]blockHash, hashCount)
	for i := 0; i < int(hashCount); i++ {
		goHashes[i] = blockHash(hashSlice[i])
	}

	podEntry := PodEntry{
		PodID:      workerIDStr,
		DeviceTier: deviceTierStr,
	}

	podEntries := []PodEntry{podEntry}

	addSpeculativeEntries(requestIDStr, goHashes, podEntries, int(ttlMs))

	return 1
}

//export RemoveSpeculativeEntriesByRequestID
func RemoveSpeculativeEntriesByRequestID(requestID *C.char) C.int {
	if globalIndexer == nil || requestID == nil {
		return 0
	}

	requestIDStr := C.GoString(requestID)
	removeSpeculativeEntries(requestIDStr)
	return 1
}

//export InitSpeculativeCache
func InitSpeculativeCache(ttlMs C.int) C.int {
	initSpeculativeCache(int(ttlMs))
	return 1
}

func main() {}
