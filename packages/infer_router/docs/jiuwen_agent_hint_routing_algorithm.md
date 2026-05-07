# Work load aware Algorithm Documentation

## Overview

This file implements a sophisticated **Contextual Thompson Sampling router** with KV cache awareness, workload balancing, and reinforcement learning capabilities. This algorithm intelligently routes LLM inference requests across multiple backend workers to optimize performance, throughput, and resource utilization.

## Algorithm Flow

### Input Parameters
- `worker_ids`: List of available worker IDs
- `req`: `RouterRequest` object containing:
  - `tokens`: Input token IDs
  - `prefix_id`: Unique prefix identifier for KV cache tracking
  - `expected_osl`: Expected Output Sequence Length (LOW/MEDIUM/HIGH)
  - `interarrival`: Inter-arrival time hint (LOW/MEDIUM/HIGH)
  - `reuse_budget`: Remaining reuse budget for this prefix
- `metrics`: Worker metrics (GPU usage, queue depth)
- `scores`: KV cache overlap scores for each worker

### Output
- `chosen`: Selected worker ID
- `chosen_ctx`: Context dictionary for chosen worker
- `all_ctx`: Context dictionaries for all workers
- `raw_scores`: Raw calculated scores before softmax
- `probs`: Softmax probabilities

## Detailed Algorithm Steps

### Step 1: Extract Request Parameters
```python
osl = self._norm_level(req.expected_osl, "MEDIUM")  # Output Sequence Length
iat = self._norm_level(req.interarrival, "MEDIUM")  # Inter-arrival time
last_w, _ = self._get_prefix(req.prefix_id)  # Previous worker for this prefix
reuse_after = max(int(req.reuse_budget), 0)  # Remaining reuse budget
decode_cost = self._decode_cost(osl)  # Decode cost based on OSL
iat_factor = self._iat_factor(iat)  # IAT stickiness factor
```

**Cost Mappings:**
- OSL: LOW=1.0, MEDIUM=2.0, HIGH=3.0
- IAT: LOW=1.5, MEDIUM=1.0, HIGH=0.6

### Step 2: Calculate Temperature for Exploration
```python
temp = self.temp_base / (1.0 + float(reuse_after) * iat_factor)
temp = min(max(temp, self.temp_min), self.temp_max)
```
Higher reuse budget and lower IAT increase stickiness (lower temperature).

### Step 3: Score Each Worker
For each worker `wid` in `worker_ids`:

#### 3.1 Calculate KV Cache Overlap
```python
overlap = float(scores.scores.get(wid, 0.0))  # 0.0-1.0
```

#### 3.2 Calculate Prefill Cost
```python
prefill_cost = self._prefill_cost_for_worker(req.tokens, overlap)
# Formula: (uncached_tokens / prefill_token_scale) * prefill_weight
# uncached_tokens = max(0, input_len * (1 - overlap))
```

#### 3.3 Total Job Cost
```python
job_cost_total = decode_cost + prefill_cost
```

#### 3.4 Build Feature Vector
```python
x = self._feature_vector(
    wid=wid,
    metrics=metrics,
    scores=scores,
    last_w=last_w,
    reuse_after=reuse_after,
    decode_cost=decode_cost,
    prefill_cost=prefill_cost,
    iat_factor=iat_factor,
)
```
Feature vector contains 9 dimensions:
1. Bias term (1.0)
2. Inverse load (1 / (1 + penalties))
3. KV overlap score
4. Affinity (1.0 if same as last worker, else 0.0)
5. Outstanding work (normalized)
6. Decode cost (normalized by 3.0)
7. Prefill cost (tanh normalized)
8. IAT factor (normalized by 1.5)
9. Reuse after (tanh normalized)

#### 3.5 LinTS (Linear Thompson Sampling) Score
```python
val = self._linTS_sample(wid, x)  # Contextual bandit score
```
Uses Linear Thompson Sampling to predict reward based on historical performance.

#### 3.6 Add Exploration Bonus
```python
explore_w = self.base_ts_weight / (1.0 + float(reuse_after) * iat_factor)
val += explore_w * self._ts_sample(wid)  # Beta bandit exploration
```

#### 3.7 Affinity Bonus (Stickiness)
```python
if last_w == wid and (reuse_after > 0):
    val += (self.affinity_base + self.affinity_reuse_weight * float(reuse_after) +
            self.affinity_iat_weight * iat_factor) * (0.5 + 0.5 * overlap)
```
Rewards continuing with the same worker for related requests.

#### 3.8 Switching Penalty
```python
if last_w is not None and wid != last_w and (reuse_after > 0):
    val -= (self.switch_cost_base + self.switch_cost_reuse * float(reuse_after) +
            self.switch_cost_iat * iat_factor)
```
Penalizes switching workers for related requests.

#### 3.9 Load Balancing Modifier
```python
load_mod = self._load_score(wid, metrics, job_cost_total=job_cost_total)
if last_w == wid and reuse_after > 0:
    load_mod = max(load_mod, self.sticky_load_floor)  # Minimum stickiness
val *= load_mod
```

**Load Score Formula:**
```python
penalty = (gpu_penalty_weight * gpu_usage +
           queue_penalty_weight * queue_depth +
           outstanding_work_weight * outstanding_work +
           job_gpu_coupling_weight * job_cost * gpu_usage +
           job_queue_coupling_weight * job_cost * queue_depth)
load_mod = 1.0 / (1.0 + max(0.0, penalty))
```

#### 3.10 Sanity Check
```python
if np.isnan(val) or np.isinf(val):
    val = -1e9  # Set invalid scores to very low value
```

#### 3.11 Store Context
```python
raw_scores.append(float(val))
load_mods.append(float(load_mod))
overlaps.append(float(overlap))
per_worker_ctx[wid] = {
    "decode_cost": decode_cost,
    "prefill_cost": prefill_cost,
    "iat_factor": iat_factor,
    "overlap": overlap,
    "reuse_after": float(reuse_after),
    "load_mod": load_mod,
}
```

### Step 4: Apply Softmax Selection
```python
probs = self._softmax(raw_scores, temp)
r = random.random()
cum = 0.0
for i, p in enumerate(probs):
    cum += p
    if r <= cum:
        idx = i
        break
chosen = int(worker_list[idx])
```

**Softmax Formula:**
```text
softmax_i = exp((score_i - max_score) / temp) / sum(exp(...))
```

### Step 5: Return Results
```python
return chosen, per_worker_ctx[chosen], per_worker_ctx, raw_scores, probs
```

## Key Algorithm Features

### 1. **KV Cache Awareness**
- Computes overlap scores between request tokens and worker KV caches
- Higher overlap reduces prefill cost and improves throughput
- Overlap influences both prefill cost and affinity bonuses

### 2. **Contextual Bandits (LinTS)**
- Linear Thompson Sampling learns optimal worker selection based on features
- Features include load, overlap, affinity, costs, and IAT
- Exploration-exploitation trade-off adapts based on reuse budget

### 3. **Multi-Armed Bandits**
- Beta bandits provide exploration bonus
- Updated based on observed rewards from feedback loop

### 4. **Workload Balancing**
- Load scores penalize overloaded workers
- Considers GPU usage, queue depth, and outstanding work
- Couples job cost with worker load for intelligent routing

### 5. **Affinity and Stickiness**
- Rewards continuing with same worker for related requests
- IAT factor influences stickiness (LOW IAT = higher stickiness)
- Minimum load floor ensures some stickiness even under load

### 6. **Switching Costs**
- Penalizes switching workers for related requests
- Costs scale with reuse budget and IAT
- Prevents thrashing between workers

### 7. **Adaptive Temperature**
- Temperature decreases with higher reuse budget (more exploitation)
- Temperature increases with higher IAT (more exploration)
- Bounds ensure reasonable exploration

## Configuration Parameters

### Affinity / Exploration
- `affinity_base=0.30`: Base stickiness bonus
- `affinity_reuse_weight=0.15`: Scaling factor for reuse budget
- `affinity_iat_weight=0.20`: Scaling factor for IAT
- `base_ts_weight=0.10`: Base exploration weight
- `sticky_load_floor=0.70`: Minimum load modifier for stickiness

### Softmax Temperature
- `temp_base=1.0`: Base temperature
- `temp_min=0.15`: Minimum temperature
- `temp_max=2.0`: Maximum temperature

### Switching Cost
- `switch_cost_base=0.20`: Base switching penalty
- `switch_cost_reuse=0.08`: Scaling factor for reuse
- `switch_cost_iat=0.05`: Scaling factor for IAT

### Load / Opportunity Cost
- `queue_penalty_weight=0.50`: Weight for queue depth penalty
- `gpu_penalty_weight=1.00`: Weight for GPU usage penalty
- `outstanding_work_weight=0.45`: Weight for outstanding work
- `job_gpu_coupling_weight=0.40`: Coupling between job cost and GPU usage
- `job_queue_coupling_weight=0.20`: Coupling between job cost and queue depth

### Prefill / ISL
- `prefill_token_scale=1024.0`: Token scaling factor for prefill cost
- `prefill_weight=1.0`: Weight for prefill cost

### LinTS (Contextual Bandits)
- `lints_lambda=1.0`: Ridge regularization
- `lints_v=0.25`: Exploration parameter
- `lints_forget=0.995`: Forgetting factor for old data

## Metrics Logging

The algorithm logs detailed metrics to CSV files:
- `router_metrics.csv`: Routing decisions with scores and factors
- `processor_requests.csv`: Latency metrics per request
- `frontend_throughput.csv`: Throughput metrics over time

Key logged fields:
- `overlap_chosen`: KV overlap score
- `decode_cost`: Decode cost estimate
- `prefill_cost`: Prefill cost estimate
- `iat_level`: Inter-arrival time hint
- `stickiness`: Worker affinity score
- `load_mod`: Load balancing modifier

## Conclusion

This algorithm is a production-ready, sophisticated routing system that balances:
- **Performance**: KV cache reuse, load balancing
- **Intelligence**: Reinforcement learning, contextual bandits
- **Adaptability**: Dynamic temperature, feedback loops
- **Observability**: Comprehensive metrics and tracing

This multi-faceted approach ensures optimal request routing for LLM inference workloads while continuously learning and adapting to changing conditions.
