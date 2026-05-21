/*
Composite Scorer - 组合式评分器

本文件是独立的组合评分器实现，调用多个 scorer 分别打分，然后基于权重综合打分。

评分算法：
综合得分 = Σ(各个 scorer 的分数 × scorer 的权重)

所有 scorer 的分数会先被限制在 [0, 1] 范围内。
*/

package main

// #cgo CFLAGS: -fPIC
// #include <stdlib.h>
// #include <string.h>
import "C"

import (
	"encoding/json"
)

// ScorerConfigEntry 表示单个 scorer 的配置
type ScorerConfigEntry struct {
	Type   string  `json:"type"`   // scorer 类型
	Name   string  `json:"name"`   // scorer 名称
	Weight float64 `json:"weight"` // scorer 权重
	Config string  `json:"config"` // scorer 配置（JSON字符串）
}

// CompositeScorerConfig 表示组合评分器的配置
type CompositeScorerConfig struct {
	Scorers []ScorerConfigEntry `json:"scorers"` // scorer 列表
	Debug   bool                `json:"debug"`   // 是否开启调试模式
}

// CompositeScorer 是组合评分器对象
type CompositeScorer struct {
	scorers []ScorerConfigEntry // 持有的 scorer 配置（包含类型、权重、配置）
	debug   bool                // 是否开启调试模式
}

// NewCompositeScorer 创建一个新的组合评分器实例
// config: 组合评分器配置，包含 scorers 列表
func NewCompositeScorer(config CompositeScorerConfig) *CompositeScorer {
	return &CompositeScorer{
		scorers: config.Scorers,
		debug:   config.Debug,
	}
}

// Score 对工作器进行评分
// workers: 工作器信息列表
// 返回值: JSON字符串，格式为 [{"worker_id": "xxx", "score": 0.0-1.0}, ...]
func (c *CompositeScorer) Score(workers []WorkerInfo) string {
	if len(workers) == 0 {
		return "[]"
	}

	if len(c.scorers) == 0 {
		// 如果没有配置 scorer，返回默认分数
		results := make([]WorkerScore, 0, len(workers))
		for _, w := range workers {
			results = append(results, WorkerScore{WorkerID: w.WorkerID, Score: 0.5})
		}
		outputJSON, _ := json.Marshal(results)
		return string(outputJSON)
	}

	// 初始化加权分数映射
	weightedScorePerWorker := make(map[string]float64, len(workers))
	for _, w := range workers {
		weightedScorePerWorker[w.WorkerID] = 0
	}

	// 序列化工器信息为 JSON
	workersJSON := mustMarshal(workers)

	// 遍历每个 scorer 并累加加权分数
	for _, scorerConfig := range c.scorers {
		// 调用单个 scorer 进行评分
		scorerType := cString(scorerConfig.Type)
		scorerConfigJSON := cString(scorerConfig.Config)
		workersCStr := cString(string(workersJSON))

		scoresJSON := ScorerScoreJSON(scorerType, scorerConfigJSON, workersCStr)
		scoresJSONStr := C.GoString(scoresJSON)

		// 释放 C 字符串
		ScorerFreeString(scorerType)
		ScorerFreeString(scorerConfigJSON)
		ScorerFreeString(workersCStr)
		ScorerFreeString(scoresJSON)

		// 解析评分结果
		var scores []WorkerScore
		json.Unmarshal([]byte(scoresJSONStr), &scores)

		// 累加加权分数
		for _, score := range scores {
			weightedScorePerWorker[score.WorkerID] += enforceScoreRange(score.Score) * scorerConfig.Weight
		}
	}

	// 构建结果
	results := make([]WorkerScore, 0, len(workers))
	for _, w := range workers {
		results = append(results, WorkerScore{
			WorkerID: w.WorkerID,
			Score:    weightedScorePerWorker[w.WorkerID],
		})
	}

	outputJSON, _ := json.Marshal(results)
	return string(outputJSON)
}

// ScoreNormalized 对工作器进行评分并归一化
// 归一化后的分数范围为 [0, 1]
func (c *CompositeScorer) ScoreNormalized(workers []WorkerInfo) string {
	if len(workers) == 0 {
		return "[]"
	}

	// 先获取未归一化的分数
	scoresJSON := c.Score(workers)

	// 解析分数
	var scores []WorkerScore
	json.Unmarshal([]byte(scoresJSON), &scores)

	if len(scores) == 0 {
		return "[]"
	}

	// 找到最大和最小分数
	minScore := scores[0].Score
	maxScore := scores[0].Score
	for _, s := range scores {
		if s.Score < minScore {
			minScore = s.Score
		}
		if s.Score > maxScore {
			maxScore = s.Score
		}
	}

	// 归一化分数
	rangeScore := maxScore - minScore
	results := make([]WorkerScore, 0, len(scores))
	for _, s := range scores {
		var normalizedScore float64
		if rangeScore > 0 {
			normalizedScore = (s.Score - minScore) / rangeScore
		} else {
			normalizedScore = 0.5
		}
		results = append(results, WorkerScore{
			WorkerID: s.WorkerID,
			Score:    normalizedScore,
		})
	}

	outputJSON, _ := json.Marshal(results)
	return string(outputJSON)
}

// enforceScoreRange 强制分数在 [0, 1] 范围内
func enforceScoreRange(score float64) float64 {
	if score < 0 {
		return 0
	}
	if score > 1 {
		return 1
	}
	return score
}

func mustMarshal(v interface{}) []byte {
	data, err := json.Marshal(v)
	if err != nil {
		return []byte("[]")
	}
	return data
}

// CompositeScorerScoreJSON CGO 导出函数 - 调用多个 scorer 插件进行评分，然后综合打分
// configJSON: 组合评分器配置，包含 scorers 列表
// workersJSON: 工作器信息JSON
// 返回值: JSON字符串，格式为 [{"worker_id": "xxx", "score": 0.0-1.0}, ...]
//
//export CompositeScorerScoreJSON
func CompositeScorerScoreJSON(configJSON *C.char, workersJSON *C.char) *C.char {
	if workersJSON == nil {
		return cString("[]")
	}

	// 解析工作器信息
	workers := parseWorkersJSON(workersJSON)
	if len(workers) == 0 {
		return cString("[]")
	}

	// 解析配置
	var config CompositeScorerConfig
	if configJSON != nil {
		configJSONStr := C.GoString(configJSON)
		json.Unmarshal([]byte(configJSONStr), &config)
	}

	// 创建组合评分器实例
	scorer := NewCompositeScorer(config)

	// 调用评分
	result := scorer.Score(workers)
	return cString(result)
}

// CompositeScorerScoreNormalizedJSON CGO 导出函数 - 调用多个 scorer 插件进行评分，综合打分并归一化
// 归一化后的分数范围为 [0, 1]
//
//export CompositeScorerScoreNormalizedJSON
func CompositeScorerScoreNormalizedJSON(configJSON *C.char, workersJSON *C.char) *C.char {
	if workersJSON == nil {
		return cString("[]")
	}

	// 解析工作器信息
	workers := parseWorkersJSON(workersJSON)
	if len(workers) == 0 {
		return cString("[]")
	}

	// 解析配置
	var config CompositeScorerConfig
	if configJSON != nil {
		configJSONStr := C.GoString(configJSON)
		json.Unmarshal([]byte(configJSONStr), &config)
	}

	// 创建组合评分器实例
	scorer := NewCompositeScorer(config)

	// 调用评分（归一化）
	result := scorer.ScoreNormalized(workers)
	return cString(result)
}

// CompositeScorerListScorers 返回所有可用的 scorer 类型
//
//export CompositeScorerListScorers
func CompositeScorerListScorers() *C.char {
	scorers := []string{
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
	}
	jsonBytes, _ := json.Marshal(scorers)
	return cString(string(jsonBytes))
}
