#include "latency_scorer.h"
#include "latency_config.h"
#include "scorer_plugin_manager.h"
#include <map>
#include <limits>
#include <cmath>

namespace infer_router {

namespace {

struct WorkerLatencyData {
    std::string worker_id;
    double ttft_headroom = 0.0;
    double tpot_headroom = 0.0;
    int dispatched_requests = 0;
};

static constexpr int kWMax = 100;
static constexpr int kMinWeight = 0;
static constexpr double kEps = 1e-9;
static const std::string kStrategyLeast = "least";
static const std::string kStrategyMost = "most";

std::pair<double, double> NormalizedWeights(double a, double b) {
    double sum = a + b;
    if (sum <= 0) return {1.0, 0.0};
    return {a / sum, b / sum};
}

void ScoreBucket(const std::vector<WorkerLatencyData>& data,
                 std::map<std::string, double>& scores,
                 const LatencyConfig& config,
                 bool force_least) {
    auto [alpha, beta] = NormalizedWeights(config.ttft_weight, config.tpot_weight);

    double min_ttft = std::numeric_limits<double>::max();
    double max_ttft = -std::numeric_limits<double>::max();
    double min_tpot = std::numeric_limits<double>::max();
    double max_tpot = -std::numeric_limits<double>::max();

    for (const auto& d : data) {
        double h = std::abs(d.ttft_headroom);
        min_ttft = std::min(min_ttft, h);
        max_ttft = std::max(max_ttft, h);
        h = std::abs(d.tpot_headroom);
        min_tpot = std::min(min_tpot, h);
        max_tpot = std::max(max_tpot, h);
    }

    double ttft_range = max_ttft - min_ttft;
    double tpot_range = max_tpot - min_tpot;

    if (ttft_range <= kEps && tpot_range > kEps) {
        alpha = 0.0; beta = 1.0;
    } else if (tpot_range <= kEps && ttft_range > kEps) {
        alpha = 1.0; beta = 0.0;
    }

    for (const auto& d : data) {
        double n_ttft, n_tpot;
        if (ttft_range > kEps) {
            n_ttft = (std::abs(d.ttft_headroom) - min_ttft) / ttft_range;
        } else {
            n_ttft = 0.5;
        }
        if (tpot_range > kEps) {
            n_tpot = (std::abs(d.tpot_headroom) - min_tpot) / tpot_range;
        } else {
            n_tpot = 0.5;
        }

        double combined = alpha * n_ttft + beta * n_tpot;

        std::string strategy = config.headroom_selection_strategy;
        if (force_least) {
            strategy = kStrategyLeast;
        }

        double w;
        if (strategy == kStrategyMost) {
            w = static_cast<double>(static_cast<int>(combined * (kWMax - kMinWeight)) + kMinWeight + 1);
        } else {
            w = static_cast<double>(static_cast<int>((1.0 - combined) * (kWMax - kMinWeight)) + kMinWeight + 1);
        }
        scores[d.worker_id] = w / static_cast<double>(kWMax);
    }
}

std::vector<WorkerScore> ScoreLatencyComposite(const std::vector<WorkerInfo>& workers, const LatencyConfig& config) {
    std::vector<WorkerScore> results;
    std::map<std::string, double> scores;

    double wkv = config.composite_kv_weight;
    double wq = config.composite_queue_weight;
    double wpref = config.composite_prefix_weight;
    double sumw = wkv + wq + wpref;
    if (sumw <= 0) {
        wkv = 1; wq = 0; wpref = 0;
        sumw = 1;
    }
    wkv /= sumw;
    wq /= sumw;
    wpref /= sumw;

    int max_q = 0;
    for (const auto& w : workers) {
        max_q = std::max(max_q, w.queue_size);
    }
    double q_range = static_cast<double>(max_q);

    for (const auto& w : workers) {
        double rel_queue = 1.0;
        if (q_range > 0) {
            rel_queue = static_cast<double>(max_q - w.queue_size) / q_range;
        }

        double kv_free = 1.0 - w.kv_cache_usage_percent;
        double prefix = 0.0;
        if (w.total_blocks > 0) {
            prefix = static_cast<double>(w.match_blocks) / static_cast<double>(w.total_blocks);
        }

        double composite = wkv * kv_free + wq * rel_queue + wpref * prefix;
        int w_score = static_cast<int>(std::round(kMinWeight + (kWMax - kMinWeight) * composite));
        double score = static_cast<double>(w_score) / static_cast<double>(kWMax);
        scores[w.worker_id] = score;
    }

    for (const auto& w : workers) {
        results.push_back({w.worker_id, scores[w.worker_id]});
    }
    return results;
}

} // namespace

std::vector<WorkerScore> LatencyScorer::Score(const std::vector<WorkerInfo>& workers) const {
    if (workers.empty()) return {};

    LatencyConfig config = DefaultLatencyConfig();
    std::vector<WorkerScore> results;
    std::map<std::string, double> scores;

    for (const auto& w : workers) {
        scores[w.worker_id] = 0;
    }

    std::vector<WorkerLatencyData> data;
    bool has_predictions = false;
    for (const auto& w : workers) {
        WorkerLatencyData d;
        d.worker_id = w.worker_id;
        d.ttft_headroom = w.ttft_headroom;
        d.tpot_headroom = w.tpot_headroom;
        d.dispatched_requests = w.dispatched_request_count;

        if (d.ttft_headroom != 0 || d.tpot_headroom != 0) {
            has_predictions = true;
        }
        data.push_back(d);
    }

    if (!has_predictions) {
        return ScoreLatencyComposite(workers, config);
    }

    std::vector<WorkerLatencyData> positive, negative;
    for (const auto& d : data) {
        if (d.ttft_headroom < 0 || d.tpot_headroom < 0) {
            negative.push_back(d);
        } else {
            positive.push_back(d);
        }
    }

    if (!positive.empty()) {
        ScoreBucket(positive, scores, config, false);
        for (const auto& w : workers) {
            results.push_back({w.worker_id, scores[w.worker_id]});
        }
        return results;
    }

    std::vector<WorkerLatencyData> idle;
    for (const auto& d : negative) {
        if (d.dispatched_requests == 0) {
            idle.push_back(d);
        }
    }
    if (!idle.empty()) {
        ScoreBucket(idle, scores, config, true);
        for (const auto& w : workers) {
            results.push_back({w.worker_id, scores[w.worker_id]});
        }
        return results;
    }

    std::vector<WorkerLatencyData> neg_tpot_only, neg_ttft_only, both_neg;
    for (const auto& d : negative) {
        bool ttft_neg = d.ttft_headroom < 0;
        bool tpot_neg = d.tpot_headroom < 0;
        if (ttft_neg && tpot_neg) {
            both_neg.push_back(d);
        } else if (ttft_neg) {
            neg_ttft_only.push_back(d);
        } else if (tpot_neg) {
            neg_tpot_only.push_back(d);
        } else {
            both_neg.push_back(d);
        }
    }

    std::vector<std::vector<WorkerLatencyData>> buckets = {neg_tpot_only, neg_ttft_only, both_neg};
    for (auto& bucket : buckets) {
        if (!bucket.empty()) {
            ScoreBucket(bucket, scores, config, true);
            for (const auto& w : workers) {
                results.push_back({w.worker_id, scores[w.worker_id]});
            }
            return results;
        }
    }

    ScoreBucket(negative, scores, config, true);
    for (const auto& w : workers) {
        results.push_back({w.worker_id, scores[w.worker_id]});
    }
    return results;
}

REGISTER_SCORER(LatencyScorer, "latency-scorer");

}
