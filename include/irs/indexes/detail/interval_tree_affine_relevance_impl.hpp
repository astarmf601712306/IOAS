#ifndef IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP
#define IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "interval_tree_weighted_impl.hpp"

namespace irs::indexes {

// Internal affine base / older block-prefix path for:
//   P(I | q) proportional to 1[I overlaps q] * (alpha(I) + beta(I) * |I cap q|).
//
// Existing Uniform / Weighted / Pure-Relevance classes keep their specialized
// hot paths. The current benchmark main row is
// IntervalTreeAffinePreparedFenwickRelevance, which inherits this class and
// enables BlockFenwickPrefixSampler for the beta prefix-sampling step.
class IntervalTreeAffineRelevance : public IntervalTreeWeighted
{
protected:
    enum class BetaLocalBuildMode {
        BlockPrefix,
        PreparedPrefix,
        PartialMaterialized
    };

    struct LengthNodeInfo {
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> left_bucket_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> right_bucket_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> left_interval_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> right_interval_sampler;
        std::unique_ptr<BlockFenwickPrefixSampler> left_prepared_prefix_sampler;
        std::unique_ptr<BlockFenwickPrefixSampler> right_prepared_prefix_sampler;

        double weight_total_left = 0.0;
        double weight_total_right = 0.0;
        double weight_dfs_total = 0.0;
    };

    struct AffineCandidate {
        Node_log log;
        double static_weight = 0.0;
        double length_weight = 0.0;
        double weight = 0.0;
    };

    std::vector<LengthNodeInfo> length_nodes;
    std::unique_ptr<BlockWeightedRangeSamplerAdapter> dfs_beta_length_sampler;
    const std::vector<double>* beta_ptr = nullptr;
    BlockWeightedRangeSamplerOptions length_block_options;
    BetaLocalBuildMode beta_local_build_mode = BetaLocalBuildMode::BlockPrefix;

    static double positive_diff(unsigned int hi, unsigned int lo) {
        return (hi > lo) ? static_cast<double>(hi - lo) : 0.0;
    }

    static double positive_weight(double w) {
        return (w > 0.0) ? w : 0.0;
    }

    double left_beta_sum(const LengthNodeInfo& info, uint32_t r_exclusive) const {
        if (r_exclusive == 0) return 0.0;
        if (info.left_prepared_prefix_sampler) {
            const uint32_t n = info.left_prepared_prefix_sampler->size();
            if (r_exclusive > n) r_exclusive = n;
            return info.left_prepared_prefix_sampler->prefix_weight(r_exclusive);
        }
        if (r_exclusive == 0 || !info.left_interval_sampler) return 0.0;
        const uint32_t n = info.left_interval_sampler->size();
        if (r_exclusive > n) r_exclusive = n;
        if (r_exclusive == 0) return 0.0;
        return info.left_interval_sampler->range_weight_half_open(0, r_exclusive);
    }

    double right_beta_sum(const LengthNodeInfo& info, uint32_t r_exclusive) const {
        if (r_exclusive == 0) return 0.0;
        if (info.right_prepared_prefix_sampler) {
            const uint32_t n = info.right_prepared_prefix_sampler->size();
            if (r_exclusive > n) r_exclusive = n;
            return info.right_prepared_prefix_sampler->prefix_weight(r_exclusive);
        }
        if (r_exclusive == 0 || !info.right_interval_sampler) return 0.0;
        const uint32_t n = info.right_interval_sampler->size();
        if (r_exclusive > n) r_exclusive = n;
        if (r_exclusive == 0) return 0.0;
        return info.right_interval_sampler->range_weight_half_open(0, r_exclusive);
    }

    static double bucket_weight_range(const BlockWeightedRangeSamplerAdapter* sampler,
                                      uint32_t l,
                                      uint32_t r) {
        if (l > r || r == 0 || sampler == nullptr) return 0.0;
        if (l == 0) l = 1; // bucket 0 is a dummy zero-weight bucket.
        const uint32_t n = sampler->size();
        if (n == 0 || l >= n) return 0.0;
        if (r >= n) r = n - 1;
        if (l > r) return 0.0;
        return sampler->range_weight_inclusive(l, r);
    }

    void build_length_structures(int node_idx)
    {
        if (node_idx == -1) return;

        const Node& node = nodes[node_idx];
        LengthNodeInfo& info = length_nodes[node_idx];

        build_length_structures(node.left_child);
        build_length_structures(node.right_child);

        const uint32_t m = node.num;
        if (m > 0) {
            if (beta_local_build_mode == BetaLocalBuildMode::PartialMaterialized) {
                double local_total = 0.0;
                for (uint32_t i = 0; i < m; ++i) {
                    const unsigned int id = left_id_at(node, i);
                    const double len = positive_diff(
                        static_cast<unsigned int>(intervals[id].second),
                        static_cast<unsigned int>(intervals[id].first));
                    local_total += positive_weight((*beta_ptr)[id]) * len;
                }
                info.weight_total_left = local_total;
            } else {
            std::vector<double> left_interval_weights;
            std::vector<double> left_bucket_weights;
            left_interval_weights.reserve(m);
            left_bucket_weights.reserve(static_cast<size_t>(m) + 1);
            left_bucket_weights.push_back(0.0); // dummy bucket 0

            for (uint32_t i = 0; i < m; ++i) {
                const unsigned int id = left_id_at(node, i);
                const double beta = positive_weight((*beta_ptr)[id]);
                left_interval_weights.push_back(beta);
            }

            double left_running = 0.0;
            double left_running_beta = 0.0;
            for (uint32_t k = 1; k <= m; ++k) {
                left_running_beta += left_interval_weights[k - 1];
                const unsigned int prev_id = left_id_at(node, k - 1);
                double gap = 0.0;
                if (k == m) {
                    gap = positive_diff(static_cast<unsigned int>(node.key),
                                        static_cast<unsigned int>(intervals[prev_id].first));
                } else {
                    const unsigned int curr_id = left_id_at(node, k);
                    gap = positive_diff(static_cast<unsigned int>(intervals[curr_id].first),
                                        static_cast<unsigned int>(intervals[prev_id].first));
                }
                const double bucket_weight = gap * left_running_beta;
                left_bucket_weights.push_back(bucket_weight);
                left_running += bucket_weight;
            }
            info.weight_total_left = left_running;
            if (beta_local_build_mode == BetaLocalBuildMode::PreparedPrefix) {
                info.left_prepared_prefix_sampler =
                    std::make_unique<BlockFenwickPrefixSampler>(left_interval_weights);
            } else {
                info.left_interval_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    left_interval_weights, length_block_options);
            }
            info.left_bucket_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                left_bucket_weights, length_block_options);

            std::vector<double> right_interval_weights;
            std::vector<double> right_bucket_weights;
            right_interval_weights.reserve(m);
            right_bucket_weights.reserve(static_cast<size_t>(m) + 1);
            right_bucket_weights.push_back(0.0); // dummy bucket 0

            for (uint32_t i = 0; i < m; ++i) {
                const unsigned int id = right_id_at(node, i);
                const double beta = positive_weight((*beta_ptr)[id]);
                right_interval_weights.push_back(beta);
            }

            double right_running = 0.0;
            double right_running_beta = 0.0;
            for (uint32_t k = 1; k <= m; ++k) {
                right_running_beta += right_interval_weights[k - 1];
                const unsigned int prev_id = right_id_at(node, k - 1);
                double gap = 0.0;
                if (k == m) {
                    gap = positive_diff(static_cast<unsigned int>(intervals[prev_id].second),
                                        static_cast<unsigned int>(node.key));
                } else {
                    const unsigned int curr_id = right_id_at(node, k);
                    gap = positive_diff(static_cast<unsigned int>(intervals[prev_id].second),
                                        static_cast<unsigned int>(intervals[curr_id].second));
                }
                const double bucket_weight = gap * right_running_beta;
                right_bucket_weights.push_back(bucket_weight);
                right_running += bucket_weight;
            }
            info.weight_total_right = right_running;
            if (beta_local_build_mode == BetaLocalBuildMode::PreparedPrefix) {
                info.right_prepared_prefix_sampler =
                    std::make_unique<BlockFenwickPrefixSampler>(right_interval_weights);
            } else {
                info.right_interval_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    right_interval_weights, length_block_options);
            }
            info.right_bucket_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                right_bucket_weights, length_block_options);
            }
        }

        info.weight_dfs_total = info.weight_total_left + info.weight_total_right;
        if (node.left_child != -1) info.weight_dfs_total += length_nodes[node.left_child].weight_dfs_total;
        if (node.right_child != -1) info.weight_dfs_total += length_nodes[node.right_child].weight_dfs_total;
    }

    double static_candidate_weight(const Node_log& cand) const
    {
        const auto& info = weighted_nodes[cand.node_index];
        double w = 0.0;
        switch (cand._case) {
            case 4:
                w = info.weight_dfs_total;
                break;
            case 3:
                w = info.weight_total;
                break;
            case 1:
                if (cand.num1 > 0 && info.left_block_sampler) {
                    w = info.left_block_sampler->range_weight_half_open(0, cand.num1);
                }
                break;
            case 2:
                if (cand.num1 > 0 && info.right_block_sampler) {
                    w = info.right_block_sampler->range_weight_half_open(0, cand.num1);
                }
                break;
            default:
                break;
        }
        return w;
    }

    double length_candidate_weight(const Node_log& cand,
                                   const std::pair<unsigned int, unsigned int>& query) const
    {
        const Node& node = nodes[cand.node_index];
        const LengthNodeInfo& info = length_nodes[cand.node_index];

        switch (cand._case) {
            case 4:
                return info.weight_dfs_total;

            case 3: {
                const double part_l1 = bucket_weight_range(info.left_bucket_sampler.get(),
                                                           cand.num1 + 1,
                                                           node.num);
                double part_l2 = 0.0;
                if (cand.num1 > 0) {
                    const double gap = (cand.num1 == node.num)
                        ? positive_diff(static_cast<unsigned int>(node.key), query.first)
                        : positive_diff(static_cast<unsigned int>(intervals[left_id_at(node, cand.num1)].first),
                                        query.first);
                    part_l2 = gap * left_beta_sum(info, cand.num1);
                }

                const double part_r1 = bucket_weight_range(info.right_bucket_sampler.get(),
                                                           cand.num2 + 1,
                                                           node.num);
                double part_r2 = 0.0;
                if (cand.num2 > 0) {
                    const double gap = (cand.num2 == node.num)
                        ? positive_diff(query.second, static_cast<unsigned int>(node.key))
                        : positive_diff(query.second,
                                        static_cast<unsigned int>(intervals[right_id_at(node, cand.num2)].second));
                    part_r2 = gap * right_beta_sum(info, cand.num2);
                }

                return part_l1 + part_l2 + part_r1 + part_r2;
            }

            case 1: {
                const uint32_t k = cand.num1;
                const uint32_t p = cand.num2;
                if (k == 0) return 0.0;
                if (p >= k) {
                    return positive_diff(query.second, query.first) * left_beta_sum(info, k);
                }

                double part0 = 0.0;
                if (p > 0) {
                    part0 = positive_diff(static_cast<unsigned int>(intervals[left_id_at(node, p)].first),
                                          query.first) * left_beta_sum(info, p);
                }

                const double part_mid = (p + 1 <= k - 1)
                    ? bucket_weight_range(info.left_bucket_sampler.get(), p + 1, k - 1)
                    : 0.0;
                const double part_last =
                    positive_diff(query.second,
                                  static_cast<unsigned int>(intervals[left_id_at(node, k - 1)].first)) *
                    left_beta_sum(info, k);
                return part0 + part_mid + part_last;
            }

            case 2: {
                const uint32_t k = cand.num1;
                const uint32_t p = cand.num2;
                if (k == 0) return 0.0;
                if (p >= k) {
                    return positive_diff(query.second, query.first) * right_beta_sum(info, k);
                }

                double part0 = 0.0;
                if (p > 0) {
                    part0 = positive_diff(query.second,
                                          static_cast<unsigned int>(intervals[right_id_at(node, p)].second)) *
                            right_beta_sum(info, p);
                }

                const double part_mid = (p + 1 <= k - 1)
                    ? bucket_weight_range(info.right_bucket_sampler.get(), p + 1, k - 1)
                    : 0.0;
                const double part_last =
                    positive_diff(static_cast<unsigned int>(intervals[right_id_at(node, k - 1)].second),
                                  query.first) *
                    right_beta_sum(info, k);
                return part0 + part_mid + part_last;
            }

            default:
                return 0.0;
        }
    }

    template <class RNG>
    void emit_static_candidate(const Node_log& cand,
                               uint32_t count,
                               RNG& rng,
                               std::vector<unsigned int>& out)
    {
        if (count == 0) return;
        const Node& node = nodes[cand.node_index];
        const auto& info = weighted_nodes[cand.node_index];

        switch (cand._case) {
            case 4:
                if (!dfs_order_block_sampler) return;
                dfs_order_block_sampler->switch_range_inclusive(node.DFSorder_left, node.DFSorder_right);
                if (dfs_order_block_sampler->current_total_weight() <= 0.0) return;
                dfs_order_block_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
                    out.push_back(DFSorder_intervals[rank]);
                });
                break;
            case 3:
                if (!info.left_block_sampler) return;
                info.left_block_sampler->switch_range_half_open(0, node.left_len);
                if (info.left_block_sampler->current_total_weight() <= 0.0) return;
                info.left_block_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
                    out.push_back(left_id_at(node, rank));
                });
                break;
            case 1:
                if (cand.num1 == 0 || !info.left_block_sampler) return;
                info.left_block_sampler->switch_range_half_open(0, cand.num1);
                if (info.left_block_sampler->current_total_weight() <= 0.0) return;
                info.left_block_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
                    out.push_back(left_id_at(node, rank));
                });
                break;
            case 2:
                if (cand.num1 == 0 || !info.right_block_sampler) return;
                info.right_block_sampler->switch_range_half_open(0, cand.num1);
                if (info.right_block_sampler->current_total_weight() <= 0.0) return;
                info.right_block_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
                    out.push_back(right_id_at(node, rank));
                });
                break;
            default:
                break;
        }
    }

    template <class RNG>
    void emit_left_weighted_prefix(const Node& node,
                                   LengthNodeInfo& info,
                                   uint32_t r_exclusive,
                                   uint32_t count,
                                   RNG& rng,
                                   std::vector<unsigned int>& out)
    {
        if (count == 0 || r_exclusive == 0) return;
        if (info.left_prepared_prefix_sampler) {
            if (info.left_prepared_prefix_sampler->prefix_weight(r_exclusive) <= 0.0) return;
            info.left_prepared_prefix_sampler->sample_prefix_many(r_exclusive, count, rng, [&](uint32_t rank) {
                out.push_back(left_id_at(node, rank));
            });
            return;
        }
        if (!info.left_interval_sampler) return;
        info.left_interval_sampler->switch_range_half_open(0, r_exclusive);
        if (info.left_interval_sampler->current_total_weight() <= 0.0) return;
        info.left_interval_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
            out.push_back(left_id_at(node, rank));
        });
    }

    template <class RNG>
    void emit_right_weighted_prefix(const Node& node,
                                    LengthNodeInfo& info,
                                    uint32_t r_exclusive,
                                    uint32_t count,
                                    RNG& rng,
                                    std::vector<unsigned int>& out)
    {
        if (count == 0 || r_exclusive == 0) return;
        if (info.right_prepared_prefix_sampler) {
            if (info.right_prepared_prefix_sampler->prefix_weight(r_exclusive) <= 0.0) return;
            info.right_prepared_prefix_sampler->sample_prefix_many(r_exclusive, count, rng, [&](uint32_t rank) {
                out.push_back(right_id_at(node, rank));
            });
            return;
        }
        if (!info.right_interval_sampler) return;
        info.right_interval_sampler->switch_range_half_open(0, r_exclusive);
        if (info.right_interval_sampler->current_total_weight() <= 0.0) return;
        info.right_interval_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
            out.push_back(right_id_at(node, rank));
        });
    }

    template <class RNG>
    void emit_left_bucket_samples(const Node& node,
                                  LengthNodeInfo& info,
                                  uint32_t l,
                                  uint32_t r,
                                  uint32_t count,
                                  RNG& rng,
                                  std::vector<unsigned int>& out)
    {
        if (count == 0 || l > r || !info.left_bucket_sampler) return;
        info.left_bucket_sampler->switch_range_inclusive(l, r);
        if (info.left_bucket_sampler->current_total_weight() <= 0.0) return;

        static thread_local std::vector<uint32_t> bucket_counts;
        static thread_local std::vector<uint32_t> active_buckets;
        if (bucket_counts.size() <= node.num) bucket_counts.resize(static_cast<size_t>(node.num) + 1, 0u);
        active_buckets.clear();

        info.left_bucket_sampler->sample_active_batch(count, rng, [&](uint32_t bucket) {
            assert(bucket >= 1 && bucket <= node.num);
            if (bucket_counts[bucket] == 0) active_buckets.push_back(bucket);
            ++bucket_counts[bucket];
        });

        for (uint32_t bucket : active_buckets) {
            const uint32_t c = bucket_counts[bucket];
            bucket_counts[bucket] = 0;
            emit_left_weighted_prefix(node, info, bucket, c, rng, out);
        }
    }

    template <class RNG>
    void emit_right_bucket_samples(const Node& node,
                                   LengthNodeInfo& info,
                                   uint32_t l,
                                   uint32_t r,
                                   uint32_t count,
                                   RNG& rng,
                                   std::vector<unsigned int>& out)
    {
        if (count == 0 || l > r || !info.right_bucket_sampler) return;
        info.right_bucket_sampler->switch_range_inclusive(l, r);
        if (info.right_bucket_sampler->current_total_weight() <= 0.0) return;

        static thread_local std::vector<uint32_t> bucket_counts;
        static thread_local std::vector<uint32_t> active_buckets;
        if (bucket_counts.size() <= node.num) bucket_counts.resize(static_cast<size_t>(node.num) + 1, 0u);
        active_buckets.clear();

        info.right_bucket_sampler->sample_active_batch(count, rng, [&](uint32_t bucket) {
            assert(bucket >= 1 && bucket <= node.num);
            if (bucket_counts[bucket] == 0) active_buckets.push_back(bucket);
            ++bucket_counts[bucket];
        });

        for (uint32_t bucket : active_buckets) {
            const uint32_t c = bucket_counts[bucket];
            bucket_counts[bucket] = 0;
            emit_right_weighted_prefix(node, info, bucket, c, rng, out);
        }
    }

    template <class RNG>
    void emit_length_candidate(const Node_log& cand,
                               const std::pair<unsigned int, unsigned int>& query,
                               uint32_t count,
                               RNG& rng,
                               std::vector<unsigned int>& out)
    {
        if (count == 0) return;
        const Node& node = nodes[cand.node_index];
        LengthNodeInfo& info = length_nodes[cand.node_index];

        switch (cand._case) {
            case 4:
                if (!dfs_beta_length_sampler) return;
                dfs_beta_length_sampler->switch_range_inclusive(node.DFSorder_left, node.DFSorder_right);
                if (dfs_beta_length_sampler->current_total_weight() <= 0.0) return;
                dfs_beta_length_sampler->sample_active_batch(count, rng, [&](uint32_t rank) {
                    out.push_back(DFSorder_intervals[rank]);
                });
                return;

            case 3: {
                const double part_l1 = bucket_weight_range(info.left_bucket_sampler.get(), cand.num1 + 1, node.num);
                double part_l2 = 0.0;
                if (cand.num1 > 0) {
                    const double gap = (cand.num1 == node.num)
                        ? positive_diff(static_cast<unsigned int>(node.key), query.first)
                        : positive_diff(static_cast<unsigned int>(intervals[left_id_at(node, cand.num1)].first),
                                        query.first);
                    part_l2 = gap * left_beta_sum(info, cand.num1);
                }
                const double part_r1 = bucket_weight_range(info.right_bucket_sampler.get(), cand.num2 + 1, node.num);
                double part_r2 = 0.0;
                if (cand.num2 > 0) {
                    const double gap = (cand.num2 == node.num)
                        ? positive_diff(query.second, static_cast<unsigned int>(node.key))
                        : positive_diff(query.second,
                                        static_cast<unsigned int>(intervals[right_id_at(node, cand.num2)].second));
                    part_r2 = gap * right_beta_sum(info, cand.num2);
                }
                const double total = part_l1 + part_l2 + part_r1 + part_r2;
                if (total <= 0.0) return;

                uint32_t l1_count = 0, l2_count = 0, r1_count = 0, r2_count = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    double z = rng.next_double() * total;
                    if (part_l1 > 0.0 && z < part_l1) ++l1_count;
                    else if (part_l2 > 0.0 && z < part_l1 + part_l2) ++l2_count;
                    else if (part_r1 > 0.0 && z < part_l1 + part_l2 + part_r1) ++r1_count;
                    else ++r2_count;
                }
                emit_left_bucket_samples(node, info, cand.num1 + 1, node.num, l1_count, rng, out);
                emit_left_weighted_prefix(node, info, cand.num1, l2_count, rng, out);
                emit_right_bucket_samples(node, info, cand.num2 + 1, node.num, r1_count, rng, out);
                emit_right_weighted_prefix(node, info, cand.num2, r2_count, rng, out);
                return;
            }

            case 1: {
                const uint32_t k = cand.num1;
                const uint32_t p = cand.num2;
                if (k == 0) return;
                if (p >= k) {
                    emit_left_weighted_prefix(node, info, k, count, rng, out);
                    return;
                }
                double part0 = 0.0;
                if (p > 0) {
                    part0 = positive_diff(static_cast<unsigned int>(intervals[left_id_at(node, p)].first),
                                          query.first) * left_beta_sum(info, p);
                }
                const double part_mid = (p + 1 <= k - 1)
                    ? bucket_weight_range(info.left_bucket_sampler.get(), p + 1, k - 1)
                    : 0.0;
                const double part_last =
                    positive_diff(query.second,
                                  static_cast<unsigned int>(intervals[left_id_at(node, k - 1)].first)) *
                    left_beta_sum(info, k);
                const double total = part0 + part_mid + part_last;
                if (total <= 0.0) return;

                uint32_t part0_count = 0, mid_count = 0, last_count = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    double z = rng.next_double() * total;
                    if (part0 > 0.0 && z < part0) ++part0_count;
                    else if (part_mid > 0.0 && z < part0 + part_mid) ++mid_count;
                    else ++last_count;
                }
                emit_left_weighted_prefix(node, info, p, part0_count, rng, out);
                emit_left_bucket_samples(node, info, p + 1, k - 1, mid_count, rng, out);
                emit_left_weighted_prefix(node, info, k, last_count, rng, out);
                return;
            }

            case 2: {
                const uint32_t k = cand.num1;
                const uint32_t p = cand.num2;
                if (k == 0) return;
                if (p >= k) {
                    emit_right_weighted_prefix(node, info, k, count, rng, out);
                    return;
                }
                double part0 = 0.0;
                if (p > 0) {
                    part0 = positive_diff(query.second,
                                          static_cast<unsigned int>(intervals[right_id_at(node, p)].second)) *
                            right_beta_sum(info, p);
                }
                const double part_mid = (p + 1 <= k - 1)
                    ? bucket_weight_range(info.right_bucket_sampler.get(), p + 1, k - 1)
                    : 0.0;
                const double part_last =
                    positive_diff(static_cast<unsigned int>(intervals[right_id_at(node, k - 1)].second),
                                  query.first) *
                    right_beta_sum(info, k);
                const double total = part0 + part_mid + part_last;
                if (total <= 0.0) return;

                uint32_t part0_count = 0, mid_count = 0, last_count = 0;
                for (uint32_t i = 0; i < count; ++i) {
                    double z = rng.next_double() * total;
                    if (part0 > 0.0 && z < part0) ++part0_count;
                    else if (part_mid > 0.0 && z < part0 + part_mid) ++mid_count;
                    else ++last_count;
                }
                emit_right_weighted_prefix(node, info, p, part0_count, rng, out);
                emit_right_bucket_samples(node, info, p + 1, k - 1, mid_count, rng, out);
                emit_right_weighted_prefix(node, info, k, last_count, rng, out);
                return;
            }

            default:
                return;
        }
    }

public:
    IntervalTreeAffineRelevance() : IntervalTreeWeighted() {}

    IntervalTreeAffineRelevance(const std::vector<Interval>* intervals_in,
                                const std::vector<double>* alpha_in,
                                const std::vector<double>* beta_in,
                                bool use_prepared_prefix = false,
                                BetaLocalBuildMode beta_mode = BetaLocalBuildMode::BlockPrefix)
        : IntervalTreeWeighted(intervals_in,
                               alpha_in,
                               DfsSamplerKind::Block,
                               0,
                               MiddleSamplerMode::BlockAlias,
                               LocalSamplerKind::Block),
          beta_ptr(beta_in)
    {
        length_block_options.block_size = 0;
        length_block_options.middle_mode = MiddleSamplerMode::BlockAlias;
        beta_local_build_mode = use_prepared_prefix
            ? BetaLocalBuildMode::PreparedPrefix
            : beta_mode;
        if (!intervals_in || intervals_in->empty() || !beta_in || beta_in->empty() || root == -1) return;

        length_nodes.resize(node_count);
        build_length_structures(root);

        if (!DFSorder_intervals.empty()) {
            std::vector<double> dfs_weights;
            dfs_weights.reserve(DFSorder_intervals.size());
            for (unsigned int id : DFSorder_intervals) {
                const double len = positive_diff(static_cast<unsigned int>(intervals[id].second),
                                                 static_cast<unsigned int>(intervals[id].first));
                dfs_weights.push_back(positive_weight((*beta_ptr)[id]) * len);
            }
            dfs_beta_length_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                dfs_weights, length_block_options);
        }

        length_nodes.shrink_to_fit();
    }

    void Affine_Relevance_Independent_Range_Sampling(
        const std::pair<unsigned int, unsigned int>& query,
        unsigned int t,
        std::vector<unsigned int>& result_index)
    {
        result_index.clear();
        if (t == 0) return;
        irs::sampling::TopSamplerTimer total_timer(
            irs::sampling::TopSamplerProfiler::mutable_stats().total_sampling_time_ns);

        static thread_local std::vector<Node_log> logs;
        logs.clear();
        if (root != -1) {
            compute_candidates(static_cast<int>(query.first),
                               static_cast<int>(query.second),
                               root,
                               logs);
        }
        if (logs.empty()) return;

        static thread_local std::vector<AffineCandidate> candidates;
        static thread_local std::vector<double> weights;
        candidates.clear();
        weights.clear();
        candidates.reserve(logs.size());
        weights.reserve(logs.size());

        for (const Node_log& log : logs) {
            const double w_static = static_candidate_weight(log);
            const double w_length = length_candidate_weight(log, query);
            const double w_total = w_static + w_length;
            if (w_total > 0.0) {
                candidates.push_back({log, w_static, w_length, w_total});
                weights.push_back(w_total);
            }
        }

        const size_t m = candidates.size();
        if (m == 0) return;
        if (result_index.capacity() < t) result_index.reserve(t);

        static thread_local Xoroshiro128Plus rng;
        auto emit_candidate = [&](const AffineCandidate& cand, uint32_t count) {
            if (count == 0) return;
            if (cand.static_weight <= 0.0) {
                emit_length_candidate(cand.log, query, count, rng, result_index);
                return;
            }
            if (cand.length_weight <= 0.0) {
                emit_static_candidate(cand.log, count, rng, result_index);
                return;
            }

            uint32_t static_count = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (rng.next_double() * cand.weight < cand.static_weight) {
                    ++static_count;
                }
            }
            const uint32_t length_count = count - static_count;
            emit_static_candidate(cand.log, static_count, rng, result_index);
            emit_length_candidate(cand.log, query, length_count, rng, result_index);
        };

        if (m == 1) {
            emit_candidate(candidates[0], t);
            irs::sampling::random_permute_samples(result_index, rng);
            return;
        }

        static thread_local WalkerAlias top_alias;
        static thread_local std::vector<uint32_t> counts;
        static thread_local std::vector<uint32_t> active;
        if (counts.size() < m) counts.resize(m, 0u);
        active.clear();

        if (irs::sampling::should_use_multinomial_counts(top_sampler_mode, t, weights)) {
            irs::sampling::generate_multinomial_counts(weights, t, rng, counts, active);
        } else {
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_build_time_ns);
                top_alias.rebuild(weights);
            }
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_draw_time_ns);
                for (uint32_t i = 0; i < t; ++i) {
                    const int idx = top_alias.sample(rng);
                    if (counts[idx] == 0) active.push_back(static_cast<uint32_t>(idx));
                    ++counts[idx];
                }
            }
            irs::sampling::record_alias_top_sampler_query(weights,
                                                          static_cast<uint32_t>(active.size()));
        }

        {
            irs::sampling::TopSamplerTimer local_timer(
                irs::sampling::TopSamplerProfiler::mutable_stats().local_sampling_time_ns);
            for (uint32_t idx : active) {
                const uint32_t count = counts[idx];
                counts[idx] = 0;
                emit_candidate(candidates[idx], count);
            }
        }
        irs::sampling::random_permute_samples(result_index, rng);
    }

    std::vector<unsigned int> Affine_Relevance_Independent_Range_Sampling(
        const std::pair<unsigned int, unsigned int>& query,
        unsigned int t)
    {
        std::vector<unsigned int> out;
        Affine_Relevance_Independent_Range_Sampling(query, t, out);
        return out;
    }

    std::size_t logging_only(const std::pair<unsigned int, unsigned int>& query,
                             std::uint64_t* signature = nullptr)
    {
        static thread_local std::vector<Node_log> logs;
        static thread_local std::vector<AffineCandidate> candidates;
        static thread_local std::vector<double> weights;
        static thread_local WalkerAlias top_alias;
        logs.clear();
        candidates.clear();
        weights.clear();

        if (root != -1) {
            compute_candidates(static_cast<int>(query.first),
                               static_cast<int>(query.second),
                               root,
                               logs);
        }

        candidates.reserve(logs.size());
        weights.reserve(logs.size());
        for (const Node_log& log : logs) {
            const double w_static = static_candidate_weight(log);
            const double w_length = length_candidate_weight(log, query);
            const double w_total = w_static + w_length;
            if (w_total > 0.0) {
                candidates.push_back({log, w_static, w_length, w_total});
                weights.push_back(w_total);
            }
        }

        std::size_t top_alias_size = 0;
        if (top_sampler_mode == irs::sampling::TopSamplerMode::Alias && weights.size() > 1) {
            top_alias.rebuild(weights);
            top_alias_size = top_alias.size();
        }

        if (signature != nullptr) {
            std::uint64_t sig = static_cast<std::uint64_t>(logs.size()) ^
                                (static_cast<std::uint64_t>(candidates.size()) << 32) ^
                                (static_cast<std::uint64_t>(top_alias_size) << 48);
            for (const Node_log& log : logs) {
                sig ^= static_cast<std::uint64_t>(log.node_index) +
                       (static_cast<std::uint64_t>(log._case) << 48) +
                       0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
            }
            *signature ^= sig;
        }

        return logs.size();
    }

    size_t get_byte_size() const
    {
        size_t bytes = IntervalTreeWeighted::get_byte_size();
        bytes += sizeof(IntervalTreeAffineRelevance) - sizeof(IntervalTreeWeighted);
        bytes += length_nodes.capacity() * sizeof(LengthNodeInfo);
        for (const auto& info : length_nodes) {
            if (info.left_bucket_sampler) bytes += info.left_bucket_sampler->get_byte_size();
            if (info.right_bucket_sampler) bytes += info.right_bucket_sampler->get_byte_size();
            if (info.left_interval_sampler) bytes += info.left_interval_sampler->get_byte_size();
            if (info.right_interval_sampler) bytes += info.right_interval_sampler->get_byte_size();
            if (info.left_prepared_prefix_sampler) bytes += info.left_prepared_prefix_sampler->get_byte_size();
            if (info.right_prepared_prefix_sampler) bytes += info.right_prepared_prefix_sampler->get_byte_size();
        }
        if (dfs_beta_length_sampler) bytes += dfs_beta_length_sampler->get_byte_size();
        return bytes;
    }
};

class IntervalTreeAffineRelevanceMultinomial : public IntervalTreeAffineRelevance
{
public:
    IntervalTreeAffineRelevanceMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    IntervalTreeAffineRelevanceMultinomial(const std::vector<Interval>* intervals_in,
                                           const std::vector<double>* alpha_in,
                                           const std::vector<double>* beta_in)
        : IntervalTreeAffineRelevance(intervals_in, alpha_in, beta_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }
};

class IntervalTreeAffinePreparedFenwickRelevance : public IntervalTreeAffineRelevance
{
public:
    IntervalTreeAffinePreparedFenwickRelevance() : IntervalTreeAffineRelevance() {}

    IntervalTreeAffinePreparedFenwickRelevance(const std::vector<Interval>* intervals_in,
                                               const std::vector<double>* alpha_in,
                                               const std::vector<double>* beta_in)
        : IntervalTreeAffineRelevance(intervals_in, alpha_in, beta_in, true) {}
};

class IntervalTreeAffinePreparedFenwickRelevanceMultinomial
    : public IntervalTreeAffinePreparedFenwickRelevance
{
public:
    IntervalTreeAffinePreparedFenwickRelevanceMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    IntervalTreeAffinePreparedFenwickRelevanceMultinomial(const std::vector<Interval>* intervals_in,
                                                          const std::vector<double>* alpha_in,
                                                          const std::vector<double>* beta_in)
        : IntervalTreeAffinePreparedFenwickRelevance(intervals_in, alpha_in, beta_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }
};

class IntervalTreeAffinePartialMaterializedBetaRelevance
    : public IntervalTreeAffineRelevance
{
protected:
    struct PartialBetaCandidate {
        Node_log log;
        double static_weight = 0.0;
        double beta_weight = 0.0;
        double weight = 0.0;
        std::size_t materialized_offset = 0;
        std::size_t materialized_count = 0;
    };

    static double beta_overlap_length(const Interval& interval,
                                      const std::pair<unsigned int, unsigned int>& query)
    {
        const int l = std::max(interval.first, static_cast<int>(query.first));
        const int r = std::min(interval.second, static_cast<int>(query.second));
        return (r > l) ? static_cast<double>(r - l) : 0.0;
    }

    double append_beta_interval(unsigned int id,
                                const std::pair<unsigned int, unsigned int>& query,
                                std::vector<unsigned int>& ids,
                                std::vector<double>& weights) const
    {
        const double w = positive_weight((*beta_ptr)[id]) *
                         beta_overlap_length(intervals[id], query);
        if (w <= 0.0) return 0.0;
        ids.push_back(id);
        weights.push_back(w);
        return w;
    }

    double materialize_beta_candidate(const Node_log& cand,
                                      const std::pair<unsigned int, unsigned int>& query,
                                      std::vector<unsigned int>& ids,
                                      std::vector<double>& weights,
                                      std::size_t& offset,
                                      std::size_t& count) const
    {
        offset = ids.size();
        count = 0;

        if (cand.node_index < 0) return 0.0;
        if (cand._case == 4) {
            return length_candidate_weight(cand, query);
        }

        const Node& node = nodes[cand.node_index];
        double total = 0.0;

        if (cand._case == 1) {
            const uint32_t k = std::min<uint32_t>(cand.num1, node.left_len);
            for (uint32_t i = 0; i < k; ++i) {
                total += append_beta_interval(left_id_at(node, i), query, ids, weights);
            }
        } else if (cand._case == 2) {
            const uint32_t k = std::min<uint32_t>(cand.num1, node.right_len);
            for (uint32_t i = 0; i < k; ++i) {
                total += append_beta_interval(right_id_at(node, i), query, ids, weights);
            }
        } else if (cand._case == 3) {
            const uint32_t k = std::min<uint32_t>(node.num, node.left_len);
            for (uint32_t i = 0; i < k; ++i) {
                total += append_beta_interval(left_id_at(node, i), query, ids, weights);
            }
        }

        count = ids.size() - offset;
        return total;
    }

    template <class RNG>
    void emit_materialized_beta_candidate(const PartialBetaCandidate& cand,
                                          uint32_t count,
                                          RNG& rng,
                                          const std::vector<unsigned int>& ids,
                                          const std::vector<double>& weights,
                                          std::vector<unsigned int>& out)
    {
        if (count == 0 || cand.beta_weight <= 0.0) return;
        if (cand.log._case == 4) {
            emit_length_candidate(cand.log, std::pair<unsigned int, unsigned int>{0, 0},
                                  count, rng, out);
            return;
        }
        if (cand.materialized_count == 0) return;
        if (cand.materialized_count == 1) {
            const unsigned int id = ids[cand.materialized_offset];
            for (uint32_t i = 0; i < count; ++i) out.push_back(id);
            return;
        }

        static thread_local WalkerAlias beta_alias;
        static thread_local std::vector<double> scratch_weights;
        scratch_weights.assign(weights.begin() + static_cast<std::ptrdiff_t>(cand.materialized_offset),
                               weights.begin() + static_cast<std::ptrdiff_t>(
                                   cand.materialized_offset + cand.materialized_count));
        beta_alias.rebuild(scratch_weights);
        beta_alias.sample_many(count, rng, [&](int local) {
            out.push_back(ids[cand.materialized_offset + static_cast<std::size_t>(local)]);
        });
    }

public:
    IntervalTreeAffinePartialMaterializedBetaRelevance()
        : IntervalTreeAffineRelevance() {}

    IntervalTreeAffinePartialMaterializedBetaRelevance(
        const std::vector<Interval>* intervals_in,
        const std::vector<double>* alpha_in,
        const std::vector<double>* beta_in)
        : IntervalTreeAffineRelevance(intervals_in,
                                      alpha_in,
                                      beta_in,
                                      false,
                                      BetaLocalBuildMode::PartialMaterialized) {}

    void Affine_Relevance_Independent_Range_Sampling(
        const std::pair<unsigned int, unsigned int>& query,
        unsigned int t,
        std::vector<unsigned int>& result_index)
    {
        result_index.clear();
        if (t == 0) return;
        irs::sampling::TopSamplerTimer total_timer(
            irs::sampling::TopSamplerProfiler::mutable_stats().total_sampling_time_ns);

        static thread_local std::vector<Node_log> logs;
        logs.clear();
        if (root != -1) {
            compute_candidates(static_cast<int>(query.first),
                               static_cast<int>(query.second),
                               root,
                               logs);
        }
        if (logs.empty()) return;

        static thread_local std::vector<PartialBetaCandidate> candidates;
        static thread_local std::vector<double> weights;
        static thread_local std::vector<unsigned int> beta_ids;
        static thread_local std::vector<double> beta_weights;
        candidates.clear();
        weights.clear();
        beta_ids.clear();
        beta_weights.clear();
        candidates.reserve(logs.size());
        weights.reserve(logs.size());

        for (const Node_log& log : logs) {
            std::size_t offset = 0;
            std::size_t count = 0;
            const double w_static = static_candidate_weight(log);
            const double w_beta = materialize_beta_candidate(log, query,
                                                             beta_ids, beta_weights,
                                                             offset, count);
            const double w_total = w_static + w_beta;
            if (w_total > 0.0) {
                candidates.push_back({log, w_static, w_beta, w_total, offset, count});
                weights.push_back(w_total);
            }
        }

        const size_t m = candidates.size();
        if (m == 0) return;
        if (result_index.capacity() < t) result_index.reserve(t);

        static thread_local Xoroshiro128Plus rng;
        auto emit_candidate = [&](const PartialBetaCandidate& cand, uint32_t count) {
            if (count == 0) return;
            if (cand.static_weight <= 0.0) {
                emit_materialized_beta_candidate(cand, count, rng, beta_ids, beta_weights, result_index);
                return;
            }
            if (cand.beta_weight <= 0.0) {
                emit_static_candidate(cand.log, count, rng, result_index);
                return;
            }

            uint32_t static_count = 0;
            for (uint32_t i = 0; i < count; ++i) {
                if (rng.next_double() * cand.weight < cand.static_weight) {
                    ++static_count;
                }
            }
            const uint32_t beta_count = count - static_count;
            emit_static_candidate(cand.log, static_count, rng, result_index);
            emit_materialized_beta_candidate(cand, beta_count, rng, beta_ids, beta_weights, result_index);
        };

        if (m == 1) {
            emit_candidate(candidates[0], t);
            irs::sampling::random_permute_samples(result_index, rng);
            return;
        }

        static thread_local WalkerAlias top_alias;
        static thread_local std::vector<uint32_t> counts;
        static thread_local std::vector<uint32_t> active;
        if (counts.size() < m) counts.resize(m, 0u);
        active.clear();

        if (irs::sampling::should_use_multinomial_counts(top_sampler_mode, t, weights)) {
            irs::sampling::generate_multinomial_counts(weights, t, rng, counts, active);
        } else {
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_build_time_ns);
                top_alias.rebuild(weights);
            }
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_draw_time_ns);
                for (uint32_t i = 0; i < t; ++i) {
                    const int idx = top_alias.sample(rng);
                    if (counts[idx] == 0) active.push_back(static_cast<uint32_t>(idx));
                    ++counts[idx];
                }
            }
            irs::sampling::record_alias_top_sampler_query(weights,
                                                          static_cast<uint32_t>(active.size()));
        }

        {
            irs::sampling::TopSamplerTimer local_timer(
                irs::sampling::TopSamplerProfiler::mutable_stats().local_sampling_time_ns);
            for (uint32_t idx : active) {
                const uint32_t count = counts[idx];
                counts[idx] = 0;
                emit_candidate(candidates[idx], count);
            }
        }
        irs::sampling::random_permute_samples(result_index, rng);
    }

    std::size_t logging_only(const std::pair<unsigned int, unsigned int>& query,
                             std::uint64_t* signature = nullptr)
    {
        static thread_local std::vector<Node_log> logs;
        static thread_local std::vector<PartialBetaCandidate> candidates;
        static thread_local std::vector<double> weights;
        static thread_local std::vector<unsigned int> beta_ids;
        static thread_local std::vector<double> beta_weights;
        static thread_local WalkerAlias top_alias;
        logs.clear();
        candidates.clear();
        weights.clear();
        beta_ids.clear();
        beta_weights.clear();

        if (root != -1) {
            compute_candidates(static_cast<int>(query.first),
                               static_cast<int>(query.second),
                               root,
                               logs);
        }

        for (const Node_log& log : logs) {
            std::size_t offset = 0;
            std::size_t count = 0;
            const double w_static = static_candidate_weight(log);
            const double w_beta = materialize_beta_candidate(log, query,
                                                             beta_ids, beta_weights,
                                                             offset, count);
            const double w_total = w_static + w_beta;
            if (w_total > 0.0) {
                candidates.push_back({log, w_static, w_beta, w_total, offset, count});
                weights.push_back(w_total);
            }
        }

        std::size_t top_alias_size = 0;
        if (top_sampler_mode == irs::sampling::TopSamplerMode::Alias && weights.size() > 1) {
            top_alias.rebuild(weights);
            top_alias_size = top_alias.size();
        }

        if (signature != nullptr) {
            std::uint64_t sig = static_cast<std::uint64_t>(logs.size()) ^
                                (static_cast<std::uint64_t>(beta_ids.size()) << 32) ^
                                (static_cast<std::uint64_t>(candidates.size()) << 40) ^
                                (static_cast<std::uint64_t>(top_alias_size) << 48);
            for (const Node_log& log : logs) {
                sig ^= static_cast<std::uint64_t>(log.node_index) +
                       (static_cast<std::uint64_t>(log._case) << 48) +
                       0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
            }
            // Keep materialization timing focused on the beta materialization
            // work.  A full checksum over every materialized beta id can
            // dominate this ablation's logging measurement for large answers.
            if (!beta_ids.empty()) {
                sig ^= static_cast<std::uint64_t>(beta_ids.front()) +
                       0xbf58476d1ce4e5b9ULL + (sig << 6) + (sig >> 2);
                sig ^= static_cast<std::uint64_t>(beta_ids.back()) +
                       0x94d049bb133111ebULL + (sig << 6) + (sig >> 2);
            }
            *signature ^= sig;
        }

        return logs.size() + beta_ids.size();
    }
};

class IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial
    : public IntervalTreeAffinePartialMaterializedBetaRelevance
{
public:
    IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial(
        const std::vector<Interval>* intervals_in,
        const std::vector<double>* alpha_in,
        const std::vector<double>* beta_in)
        : IntervalTreeAffinePartialMaterializedBetaRelevance(intervals_in, alpha_in, beta_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Affine_Relevance_Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP
