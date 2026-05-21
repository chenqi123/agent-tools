/*
Scorer CGO Wrapper - 独立的评分器实现

本文件是一个完全独立的实现，不依赖外部的任何模块。
所有评分器逻辑都在此文件中实现。

支持的 Scorer 类型:
- queue-depth-scorer: 队列深度评分器
- load-aware-scorer: 负载感知评分器
- kv-cache-utilization-scorer: KV缓存利用率评分器
- context-length-aware: 上下文长度感知评分器
- lora-affinity-scorer: LoRA亲和性评分器
- no-hit-lru-scorer: 冷请求LRU评分器
- prefix-cache-scorer: 前缀缓存评分器
- running-requests-size-scorer: 运行中请求数评分器
- session-affinity-scorer: 会话亲和性评分器
- token-load-scorer: Token负载评分器
- latency-scorer: 延迟评分器
- precise-prefix-cache-scorer: 精确前缀缓存评分器
*/

package main

// #cgo CFLAGS: -fPIC
// #cgo LDFLAGS: -shared
// #include <stdlib.h>
// #include <string.h>
//
// static void my_free(void* p) {
//     free(p);
// }
import "C"

import (
	"encoding/json"
	"fmt"
	"math"
	"unsafe"
)

// ScorerCategory 常量
const (
	Affinity     = "affinity"
	Distribution = "distribution"
	Balance      = "balance"
)

// WorkerInfo 表示工作器信息（用于所有评分器）
type WorkerInfo struct {
	WorkerID            string                 `json:"worker_id"`
	QueueSize           int                    `json:"queue_size"`             // 队列大小
	KVCacheUsagePercent float64                `json:"kv_cache_usage_percent"` // KV缓存使用率
	ContextLengthRange  string                 `json:"context_length_range"`   // 上下文长度范围 "min-max"
	ContextLength       int                    `json:"context_length"`         // 请求上下文长度
	ActiveModels        map[string]int         `json:"active_models"`          // 活跃模型
	WaitingModels       map[string]int         `json:"waiting_models"`         // 等待中的模型
	MaxActiveModels     int                    `json:"max_active_models"`      // 最大活跃模型数
	TargetModel         string                 `json:"target_model"`           // 目标模型
	MatchBlocks         int                    `json:"match_blocks"`           // 匹配的缓存块数
	TotalBlocks         int                    `json:"total_blocks"`           // 总缓存块数
	RunningRequests     int                    `json:"running_requests"`       // 运行中的请求数
	TokenLoad           int64                  `json:"token_load"`             // Token负载
	LRUPosition         int                    `json:"lru_position"`           // LRU位置 (-1表示从未使用)
	IsColdRequest       bool                   `json:"is_cold_request"`        // 是否为冷请求
	Extra               map[string]interface{} `json:"extra"`                  // 额外信息
	// 新增字段
	Latency            int64 `json:"latency"`              // 延迟（毫秒）
	PreciseMatchBlocks int   `json:"precise_match_blocks"` // 精确匹配的缓存块数
	// 延迟预测数据（由 latency predictor 设置）
	TTFTHeadroom           float64 `json:"ttft_headroom"`            // TTFT headroom (正值=在SLO内，负值=违反SLO)
	TPOTHeadroom           float64 `json:"tpot_headroom"`            // TPOT headroom
	DispatchedRequestCount int     `json:"dispatched_request_count"` // 已派发请求数
}

// WorkerScore 表示工作器评分结果
type WorkerScore struct {
	WorkerID string  `json:"worker_id"`
	Score    float64 `json:"score"`
}

// ScorerConfig 表示评分器配置
type ScorerConfig struct {
	Threshold            int    `json:"threshold"`              // 阈值
	QueueThresholdTokens int64  `json:"queue_threshold_tokens"` // Token阈值
	Label                string `json:"label"`                  // 标签名
	EnableFiltering      bool   `json:"enable_filtering"`       // 是否启用过滤
}

// Cloneable 接口 - 本地实现
type Cloneable interface {
	Clone() Cloneable
}

// simpleCloneable 实现 Cloneable 接口
type simpleCloneable struct {
	value interface{}
}

func (s *simpleCloneable) Clone() Cloneable {
	return &simpleCloneable{value: s.value}
}

// ScorerScoreJSON 接收评分器类型、配置和工作器信息，返回评分结果
// scorerType: 评分器类型
// configJSON: 配置JSON
// workersJSON: 工作器信息JSON
// 返回值: JSON字符串，格式为 [{"worker_id": "xxx", "score": 0.0-1.0}, ...]
//
//export ScorerScoreJSON
func ScorerScoreJSON(scorerType *C.char, configJSON *C.char, workersJSON *C.char) *C.char {
	if workersJSON == nil {
		return cString("[]")
	}

	// 解析输入
	workers := parseWorkersJSON(workersJSON)
	if len(workers) == 0 {
		return cString("[]")
	}

	// 解析配置
	config := parseConfigJSON(configJSON)

	// 根据类型调用对应的评分器
	scorerTypeStr := C.GoString(scorerType)
	var results []WorkerScore

	switch scorerTypeStr {
	case "queue-depth-scorer":
		results = scoreQueueDepth(workers)
	case "load-aware-scorer":
		results = scoreLoadAware(workers, config)
	case "kv-cache-utilization-scorer":
		results = scoreKVCacheUtilization(workers)
	case "context-length-aware":
		results = scoreContextLengthAware(workers, config)
	case "lora-affinity-scorer":
		results = scoreLoraAffinity(workers)
	case "no-hit-lru-scorer":
		results = scoreNoHitLRU(workers)
	case "prefix-cache-scorer":
		results = scorePrefixCache(workers)
	case "running-requests-size-scorer":
		results = scoreRunningRequests(workers)
	case "session-affinity-scorer":
		results = scoreSessionAffinity(workers)
	case "token-load-scorer":
		results = scoreTokenLoad(workers, config)
	case "latency-scorer":
		results = scoreLatency(workers)
	case "precise-prefix-cache-scorer":
		results = scorePrecisePrefixCache(workers)
	case "composite-scorer":
		return CompositeScorerScoreJSON(configJSON, workersJSON)
	case "composite-scorer-normalized":
		return CompositeScorerScoreNormalizedJSON(configJSON, workersJSON)
	default:
		results = scoreDefault(workers)
	}

	outputJSON, _ := json.Marshal(results)
	return cString(string(outputJSON))
}

// ScorerCategory 返回评分器类别
//
//export ScorerCategory
func ScorerCategory(scorerType *C.char) *C.char {
	scorerTypeStr := C.GoString(scorerType)

	switch scorerTypeStr {
	case "context-length-aware", "lora-affinity-scorer", "prefix-cache-scorer", "session-affinity-scorer",
		"precise-prefix-cache-scorer":
		return cString(Affinity)
	case "queue-depth-scorer", "load-aware-scorer", "kv-cache-utilization-scorer",
		"no-hit-lru-scorer", "running-requests-size-scorer", "token-load-scorer", "latency-scorer":
		return cString(Distribution)
	case "composite-scorer", "composite-scorer-normalized":
		return cString(Balance)
	default:
		return cString(Balance)
	}
}

// cString 使用 C 的 malloc 分配内存并复制字符串
func cString(s string) *C.char {
	if s == "" {
		return nil
	}
	cstr := (*C.char)(C.malloc(C.size_t(len(s) + 1)))
	if cstr == nil {
		return nil
	}
	for i, ch := range s {
		*(*C.char)(unsafe.Pointer(uintptr(unsafe.Pointer(cstr)) + uintptr(i))) = C.char(ch)
	}
	*(*C.char)(unsafe.Pointer(uintptr(unsafe.Pointer(cstr)) + uintptr(len(s)))) = C.char(0)
	return cstr
}

//export ScorerFreeString
func ScorerFreeString(str *C.char) {
	if str != nil {
		C.my_free(unsafe.Pointer(str))
	}
}

// ScorerListTypes 返回支持的评分器类型列表
//
//export ScorerListTypes
func ScorerListTypes() *C.char {
	types := []string{
		"queue-depth-scorer",
		"load-aware-scorer",
		"kv-cache-utilization-scorer",
		"context-length-aware",
		"lora-affinity-scorer",
		"no-hit-lru-scorer",
		"prefix-cache-scorer",
		"running-requests-size-scorer",
		"session-affinity-scorer",
		"token-load-scorer",
		"latency-scorer",
		"precise-prefix-cache-scorer",
		"composite-scorer",
		"composite-scorer-normalized",
	}
	data, _ := json.Marshal(types)
	str := string(data)
	cstr := (*C.char)(C.malloc(C.size_t(len(str) + 1)))
	if cstr == nil {
		return nil
	}
	C.strcpy(cstr, C.CString(str))
	return cstr
}

// 解析工作器JSON
func parseWorkersJSON(input *C.char) []WorkerInfo {
	inputJSON := C.GoString(input)
	var workers []WorkerInfo
	json.Unmarshal([]byte(inputJSON), &workers)
	return workers
}

// 解析配置JSON
func parseConfigJSON(input *C.char) ScorerConfig {
	if input == nil {
		return ScorerConfig{
			Threshold:            128,
			QueueThresholdTokens: 4194304,
			Label:                "llm-d.ai/context-length-range",
			EnableFiltering:      false,
		}
	}
	inputJSON := C.GoString(input)
	var config ScorerConfig
	json.Unmarshal([]byte(inputJSON), &config)
	if config.Threshold <= 0 {
		config.Threshold = 128
	}
	if config.QueueThresholdTokens <= 0 {
		config.QueueThresholdTokens = 4194304
	}
	if config.Label == "" {
		config.Label = "llm-d.ai/context-length-range"
	}
	return config
}

// ===== 各个评分器实现 =====

// QueueDepth 评分器
func scoreQueueDepth(workers []WorkerInfo) []WorkerScore {
	minQueueSize := math.MaxInt
	maxQueueSize := math.MinInt

	for _, w := range workers {
		if w.QueueSize < minQueueSize {
			minQueueSize = w.QueueSize
		}
		if w.QueueSize > maxQueueSize {
			maxQueueSize = w.QueueSize
		}
	}

	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		var score float64
		if maxQueueSize == minQueueSize {
			score = 1.0
		} else {
			score = float64(maxQueueSize-w.QueueSize) / float64(maxQueueSize-minQueueSize)
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// LoadAware 评分器
func scoreLoadAware(workers []WorkerInfo, config ScorerConfig) []WorkerScore {
	queueThreshold := float64(config.Threshold)
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		waitingRequests := float64(w.QueueSize)
		var score float64

		if waitingRequests == 0 {
			score = 0.5
		} else {
			if waitingRequests > queueThreshold {
				waitingRequests = queueThreshold
			}
			score = 0.5 * (1.0 - (waitingRequests / queueThreshold))
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// KVCacheUtilization 评分器
func scoreKVCacheUtilization(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		score := 1 - w.KVCacheUsagePercent
		if score < 0 {
			score = 0
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// ContextLengthAware 评分器
func scoreContextLengthAware(workers []WorkerInfo, config ScorerConfig) []WorkerScore {
	const maxFallbackScore = 0.3
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		contextLength := w.ContextLength
		rangeStr := w.ContextLengthRange

		if rangeStr == "" {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 0.5})
			continue
		}

		r, err := parseContextRange(rangeStr)
		if err != nil {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 0.0})
			continue
		}

		score := calculateRangeScore(contextLength, r)
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

func parseContextRange(rangeStr string) (contextRange, error) {
	bounds := splitString(rangeStr, string('-'))
	if len(bounds) != 2 {
		return contextRange{}, fmt.Errorf("invalid range")
	}
	minVal := atoi(bounds[0])
	maxVal := atoi(bounds[1])
	if minVal > maxVal {
		return contextRange{}, fmt.Errorf("min > max")
	}
	return contextRange{min: minVal, max: maxVal}, nil
}

func calculateRangeScore(contextLength int, r contextRange) float64 {
	const maxFallbackScore = 0.3

	if contextLength >= r.min && contextLength <= r.max {
		rangeWidth := r.max - r.min
		if rangeWidth == 0 {
			return 1.0
		}
		widthScore := 1.0 / (1.0 + float64(rangeWidth)/10000.0)
		headroom := float64(r.max - contextLength)
		positionScore := headroom / float64(rangeWidth)
		rawScore := 0.7*widthScore + 0.3*positionScore
		return maxFallbackScore + rawScore*(1.0-maxFallbackScore)
	}

	var distance int
	if contextLength > r.max {
		distance = contextLength - r.max
	} else {
		distance = r.min - contextLength
	}
	return maxFallbackScore / (1.0 + float64(distance)/1000.0)
}

type contextRange struct {
	min, max int
}

// LoraAffinity 评分器
func scoreLoraAffinity(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		targetModel := w.TargetModel
		_, active := w.ActiveModels[targetModel]
		_, waiting := w.WaitingModels[targetModel]

		var score float64
		switch {
		case active:
			score = 1.0
		case len(w.ActiveModels)+len(w.WaitingModels) < w.MaxActiveModels:
			score = 0.8
		case waiting:
			score = 0.6
		default:
			score = 0.0
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// NoHitLRU 评分器
func scoreNoHitLRU(workers []WorkerInfo) []WorkerScore {
	totalEndpoints := len(workers)
	if totalEndpoints == 1 {
		return []WorkerScore{{WorkerID: workers[0].WorkerID, Score: 1.0}}
	}

	var usedWorkers, neverUsedWorkers []WorkerInfo
	for _, w := range workers {
		if w.LRUPosition >= 0 {
			usedWorkers = append(usedWorkers, w)
		} else {
			neverUsedWorkers = append(neverUsedWorkers, w)
		}
	}

	results := make([]WorkerScore, 0, len(workers))

	for i, w := range neverUsedWorkers {
		score := 1.0 - float64(i)/float64(totalEndpoints-1)
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}

	neverUsedCount := len(neverUsedWorkers)
	for _, w := range usedWorkers {
		rank := neverUsedCount + w.LRUPosition
		score := 1.0 - float64(rank)/float64(totalEndpoints-1)
		if score < 0 {
			score = 0
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}

	return results
}

// PrefixCache 评分器
func scorePrefixCache(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		var score float64
		if w.TotalBlocks != 0 {
			score = float64(w.MatchBlocks) / float64(w.TotalBlocks)
		} else {
			score = 0.0
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// RunningRequests 评分器
func scoreRunningRequests(workers []WorkerInfo) []WorkerScore {
	minQueueSize := math.MaxInt
	maxQueueSize := math.MinInt

	for _, w := range workers {
		if w.RunningRequests < minQueueSize {
			minQueueSize = w.RunningRequests
		}
		if w.RunningRequests > maxQueueSize {
			maxQueueSize = w.RunningRequests
		}
	}

	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		var score float64
		if maxQueueSize == minQueueSize {
			score = 1.0
		} else {
			score = float64(maxQueueSize-w.RunningRequests) / float64(maxQueueSize-minQueueSize)
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// SessionAffinity 评分器
func scoreSessionAffinity(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		if _, hasAffinity := w.Extra["session_affinity_match"]; hasAffinity {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 1.0})
		} else {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 0.5})
		}
	}
	return results
}

// TokenLoad 评分器
func scoreTokenLoad(workers []WorkerInfo, config ScorerConfig) []WorkerScore {
	queueThreshold := float64(config.QueueThresholdTokens)
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		tokenLoad := float64(w.TokenLoad)
		var score float64

		if tokenLoad <= 0 {
			score = 1.0
		} else {
			if tokenLoad > queueThreshold {
				tokenLoad = queueThreshold
			}
			score = 1.0 - (tokenLoad / queueThreshold)
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// Latency 评分器常量
const (
	wMax          = 100
	minWeight     = 0
	eps           = 1e-9
	StrategyLeast = "least"
	StrategyMost  = "most"
)

// Latency 评分器配置
type latencyConfig struct {
	TTFTWeight                float64
	TPOTWeight                float64
	HeadroomSelectionStrategy string
	CompositeKVWeight         float64
	CompositeQueueWeight      float64
	CompositePrefixWeight     float64
}

var defaultLatencyConfig = latencyConfig{
	TTFTWeight:                0.8,
	TPOTWeight:                0.2,
	HeadroomSelectionStrategy: StrategyLeast,
	CompositeKVWeight:         1,
	CompositeQueueWeight:      1,
	CompositePrefixWeight:     1,
}

// normalizedWeights 归一化权重
func normalizedWeights(a, b float64) (float64, float64) {
	sum := a + b
	if sum <= 0 {
		return 1.0, 0.0
	}
	return a / sum, b / sum
}

// workerLatencyData 用于存储每个工作器的延迟预测数据
type workerLatencyData struct {
	workerID           string
	ttftHeadroom       float64
	tpotHeadroom       float64
	dispatchedRequests int
}

// Latency 评分器
func scoreLatency(workers []WorkerInfo) []WorkerScore {
	if len(workers) == 0 {
		return []WorkerScore{}
	}

	config := defaultLatencyConfig
	results := make([]WorkerScore, 0, len(workers))
	scores := make(map[string]float64, len(workers))

	// 初始化所有分数为 0
	for _, w := range workers {
		scores[w.WorkerID] = 0
	}

	// 收集延迟预测数据
	data := make([]workerLatencyData, 0, len(workers))
	hasPredictions := false
	for _, w := range workers {
		d := workerLatencyData{
			workerID:           w.WorkerID,
			ttftHeadroom:       w.TTFTHeadroom,
			tpotHeadroom:       w.TPOTHeadroom,
			dispatchedRequests: w.DispatchedRequestCount,
		}
		// 检查是否有有效的延迟预测数据
		if d.ttftHeadroom != 0 || d.tpotHeadroom != 0 {
			hasPredictions = true
		}
		data = append(data, d)
	}

	// 如果没有延迟预测数据，使用 composite fallback
	if !hasPredictions {
		return scoreLatencyComposite(workers, config)
	}

	// 分离 positive 和 negative headroom 的工作器
	var positive, negative []workerLatencyData
	for _, d := range data {
		if d.ttftHeadroom < 0 || d.tpotHeadroom < 0 {
			negative = append(negative, d)
		} else {
			positive = append(positive, d)
		}
	}

	// 如果有 positive headroom 的工作器，只对它们评分
	if len(positive) > 0 {
		scoreBucket(positive, scores, config, false)
		for _, w := range workers {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: scores[w.WorkerID]})
		}
		return results
	}

	// 所有都是 negative headroom，应用 idle preference
	var idle []workerLatencyData
	for _, d := range negative {
		if d.dispatchedRequests == 0 {
			idle = append(idle, d)
		}
	}
	if len(idle) > 0 {
		scoreBucket(idle, scores, config, true)
		for _, w := range workers {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: scores[w.WorkerID]})
		}
		return results
	}

	// Deficit bucketing: 按违反的 SLO 类型分组
	var negTPOTonly, negTTFTonly, bothNeg []workerLatencyData
	for _, d := range negative {
		ttftNeg := d.ttftHeadroom < 0
		tpotNeg := d.tpotHeadroom < 0
		switch {
		case ttftNeg && tpotNeg:
			bothNeg = append(bothNeg, d)
		case ttftNeg:
			negTTFTonly = append(negTTFTonly, d)
		case tpotNeg:
			negTPOTonly = append(negTPOTonly, d)
		default:
			bothNeg = append(bothNeg, d)
		}
	}

	// 对最佳的非空 bucket 进行评分
	buckets := [][]workerLatencyData{negTPOTonly, negTTFTonly, bothNeg}
	for _, bucket := range buckets {
		if len(bucket) > 0 {
			scoreBucket(bucket, scores, config, true)
			for _, w := range workers {
				results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: scores[w.WorkerID]})
			}
			return results
		}
	}

	// Fallback: 对所有 negative 工作器评分
	scoreBucket(negative, scores, config, true)

	for _, w := range workers {
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: scores[w.WorkerID]})
	}

	return results
}

// scoreBucket 对一组工作器进行评分
func scoreBucket(data []workerLatencyData, scores map[string]float64, config latencyConfig, forceLeast bool) {
	alpha, beta := normalizedWeights(config.TTFTWeight, config.TPOTWeight)

	// 计算归一化所需的 min/max
	minTTFT, maxTTFT := math.MaxFloat64, -math.MaxFloat64
	minTPOT, maxTPOT := math.MaxFloat64, -math.MaxFloat64
	for _, d := range data {
		h := math.Abs(d.ttftHeadroom)
		if h < minTTFT {
			minTTFT = h
		}
		if h > maxTTFT {
			maxTTFT = h
		}
		h = math.Abs(d.tpotHeadroom)
		if h < minTPOT {
			minTPOT = h
		}
		if h > maxTPOT {
			maxTPOT = h
		}
	}

	ttftRange := maxTTFT - minTTFT
	tpotRange := maxTPOT - minTPOT

	// 范围归一化：如果某一维范围为零，将其权重设为 0
	if ttftRange <= eps && tpotRange > eps {
		alpha, beta = 0.0, 1.0
	} else if tpotRange <= eps && ttftRange > eps {
		alpha, beta = 1.0, 0.0
	}

	for _, d := range data {
		var nTTFT, nTPOT float64
		if ttftRange > eps {
			nTTFT = (math.Abs(d.ttftHeadroom) - minTTFT) / ttftRange
		} else {
			nTTFT = 0.5
		}
		if tpotRange > eps {
			nTPOT = (math.Abs(d.tpotHeadroom) - minTPOT) / tpotRange
		} else {
			nTPOT = 0.5
		}

		combined := alpha*nTTFT + beta*nTPOT

		var w float64
		strategy := config.HeadroomSelectionStrategy
		if forceLeast {
			strategy = StrategyLeast
		}
		switch strategy {
		case StrategyMost:
			w = float64(int(combined*float64(wMax-minWeight)) + minWeight + 1)
		default: // "least"
			w = float64(int((1.0-combined)*float64(wMax-minWeight)) + minWeight + 1)
		}
		scores[d.workerID] = w / float64(wMax)
	}
}

// scoreLatencyComposite 使用 composite fallback 进行评分
func scoreLatencyComposite(workers []WorkerInfo, config latencyConfig) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))
	scores := make(map[string]float64, len(workers))

	wkv, wq, wpref := config.CompositeKVWeight, config.CompositeQueueWeight, config.CompositePrefixWeight
	sumw := wkv + wq + wpref
	if sumw <= 0 {
		wkv, wq, wpref = 1, 0, 0
		sumw = 1
	}
	wkv /= sumw
	wq /= sumw
	wpref /= sumw

	// Find max queue for relative scoring.
	maxQ := 0
	for _, w := range workers {
		if w.QueueSize > maxQ {
			maxQ = w.QueueSize
		}
	}
	qRange := float64(maxQ)

	for _, w := range workers {
		q := w.QueueSize
		relQueue := 1.0
		if qRange > 0 {
			relQueue = float64(maxQ-q) / qRange
		}

		kvFree := 1.0 - w.KVCacheUsagePercent
		prefix := 0.0
		if w.TotalBlocks > 0 {
			prefix = float64(w.MatchBlocks) / float64(w.TotalBlocks)
		}

		composite := wkv*kvFree + wq*relQueue + wpref*prefix
		wScore := int(math.Round(float64(minWeight) + float64(wMax-minWeight)*composite))
		score := float64(wScore) / float64(wMax)

		scores[w.WorkerID] = score
	}

	for _, w := range workers {
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: scores[w.WorkerID]})
	}

	return results
}

// PrecisePrefixCache 评分器
func scorePrecisePrefixCache(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))

	for _, w := range workers {
		var score float64
		if w.TotalBlocks != 0 {
			score = float64(w.PreciseMatchBlocks) / float64(w.TotalBlocks)
		} else {
			score = 0.0
		}
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: score})
	}
	return results
}

// 默认评分器（返回中性分数）
func scoreDefault(workers []WorkerInfo) []WorkerScore {
	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 0.5})
	}
	return results
}

// 辅助函数
func splitString(s, sep string) []string {
	var parts []string
	start := 0
	for i := 0; i < len(s); i++ {
		if string(s[i]) == sep {
			parts = append(parts, s[start:i])
			start = i + 1
		}
	}
	if start < len(s) {
		parts = append(parts, s[start:])
	}
	return parts
}

func atoi(s string) int {
	result := 0
	for _, c := range s {
		if c >= '0' && c <= '9' {
			result = result*10 + int(c-'0')
		}
	}
	return result
}

func main() {
	// main 函数为空，仅用于编译共享库
}
