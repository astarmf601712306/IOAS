#ifndef IRS_INDEXES_DETAIL_INTERVAL_TREE_RELEVANCE_IMPL_HPP
#define IRS_INDEXES_DETAIL_INTERVAL_TREE_RELEVANCE_IMPL_HPP

#include <vector>
#include <algorithm>
#include <memory>
#include <iostream>
#include <cassert>

#include "interval_tree_uniform_impl.hpp"
#include "../../sampling/detail/block_weighted_range_sampler_impl.hpp"
#include "../../sampling/detail/sampler_impl.hpp"
#include "../../sampling/detail/top_sampler_impl.hpp"

namespace irs::indexes {

class IntervalTreeRelevance : public IntervalTreeUniform
{
public:
    enum class DfsSamplerKind {
        SegmentTree,
        Block
    };

    enum class LocalSamplerKind {
        SegmentTree,
        Block
    };

protected:
    // Keep relevance-specific weights in a parallel structure.
    struct RelevantNodeInfo {
        std::unique_ptr<SegmentTreeWalkerAlias> left_sampler;
        std::unique_ptr<SegmentTreeWalkerAlias> right_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> left_block_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> right_block_sampler;

        // Left and right sides use different relevance-weight formulas.
        double weight_total_left = 0.0;
        double weight_total_right = 0.0;

        double weight_dfs_total = 0.0;

        // O(1) weight lookup
        std::vector<double> left_prefix_weights;
        std::vector<double> right_suffix_weights;
    };

    std::vector<RelevantNodeInfo> relevant_nodes;
    std::unique_ptr<SegmentTreeWalkerAlias> dfs_order_sampler;
    std::unique_ptr<BlockWeightedRangeSamplerAdapter> dfs_order_block_sampler;
    DfsSamplerKind dfs_sampler_kind = DfsSamplerKind::SegmentTree;
    LocalSamplerKind local_sampler_kind = LocalSamplerKind::SegmentTree;
    uint32_t dfs_block_size = 0;
    MiddleSamplerMode dfs_middle_mode = MiddleSamplerMode::BlockAlias;
    BlockWeightedRangeSamplerOptions local_block_options;
    irs::sampling::TopSamplerMode top_sampler_mode = irs::sampling::TopSamplerMode::Alias;

    void configure_dfs_sampler(DfsSamplerKind kind,
                               uint32_t block_size,
                               MiddleSamplerMode middle_mode)
    {
        dfs_sampler_kind = kind;
        dfs_block_size = block_size;
        dfs_middle_mode = middle_mode;
    }

    void configure_local_sampler(LocalSamplerKind kind)
    {
        local_sampler_kind = kind;
        local_block_options = BlockWeightedRangeSamplerOptions{};
        local_block_options.block_size = 0;
        local_block_options.middle_mode = MiddleSamplerMode::BlockAlias;
    }

    void configure_top_sampler(irs::sampling::TopSamplerMode mode)
    {
        top_sampler_mode = mode;
    }

    // Build left/right relevance-weight metadata with post-order traversal.
    void build_relevance_structures(int node_idx)
    {
        if (node_idx == -1) return;

        const Node& node = nodes[node_idx];
        RelevantNodeInfo& rnode = relevant_nodes[node_idx];

        // Process children first so DFS subtree weights are available.
        build_relevance_structures(node.left_child);
        build_relevance_structures(node.right_child);

        // ==========================================
        // Left side: sorted by increasing left endpoint.
        // ==========================================
        if (node.left_len > 0)
        {
            size_t m = node.num;
            std::vector<double> w_left;
            w_left.reserve(m+1);
            rnode.left_prefix_weights.reserve(m+1);
            rnode.left_prefix_weights.push_back(0);
            w_left.push_back(0);

            double running_total = 0;
            for (size_t k = 1; k <= m; ++k)
            {
                unsigned int prev_idx = left_id_at(node, static_cast<unsigned int>(k - 1));
                double w = 0.0;

                if (k == m)
                {
                    w = m * (node.key - intervals[prev_idx].first);
                }
                else
                {
                    // i = k + 1
                    unsigned int curr_idx = left_id_at(node, static_cast<unsigned int>(k));
                    w = k * (intervals[curr_idx].first - intervals[prev_idx].first);
                }

                w_left.push_back(w);
                running_total += w;
                rnode.left_prefix_weights.push_back(running_total);
            }
            rnode.weight_total_left = running_total;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                rnode.left_block_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    w_left, local_block_options);
            } else {
                rnode.left_sampler = std::make_unique<SegmentTreeWalkerAlias>(w_left);
            }
        }

        // ==========================================
        // Right side: sorted by decreasing right endpoint.
        // ==========================================
        if (node.right_len > 0)
        {
            size_t m = node.num;
            std::vector<double> w_right;
            w_right.reserve(m+1);
            rnode.right_suffix_weights.reserve(m+1);
            rnode.right_suffix_weights.push_back(0);
            w_right.push_back(0);

            double running_total = 0;
            for (size_t k = 1; k <= m; ++k)
            {

                unsigned int prev_idx = right_id_at(node, static_cast<unsigned int>(k - 1));
                double w = 0.0;

                if (k == m)
                {
                    w = m * (intervals[prev_idx].second - node.key);
                }
                else
                {
                    unsigned int curr_idx = right_id_at(node, static_cast<unsigned int>(k));
                    w = k * (intervals[prev_idx].second - intervals[curr_idx].second);
                }
                w_right.push_back(w);
                running_total += w;
                rnode.right_suffix_weights.push_back(running_total);
            }
            rnode.weight_total_right = running_total;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                rnode.right_block_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    w_right, local_block_options);
            } else {
                rnode.right_sampler = std::make_unique<SegmentTreeWalkerAlias>(w_right);
            }
        }

        // ==========================================
        // Current subtree length-weight total.
        // ==========================================
        rnode.weight_dfs_total = rnode.weight_total_left + rnode.weight_total_right;

        if (node.left_child != -1) rnode.weight_dfs_total  += relevant_nodes[node.left_child].weight_dfs_total;
        if (node.right_child != -1) rnode.weight_dfs_total  += relevant_nodes[node.right_child].weight_dfs_total;
    }

public:
    IntervalTreeRelevance() : IntervalTreeUniform() {}

    // Build topology in the base class, then construct relevance metadata.
    IntervalTreeRelevance(const std::vector<Interval>* intervals_in,
                           DfsSamplerKind sampler_kind = DfsSamplerKind::SegmentTree,
                           uint32_t block_size = 0,
                           MiddleSamplerMode middle_mode = MiddleSamplerMode::BlockAlias,
                           LocalSamplerKind local_kind = LocalSamplerKind::SegmentTree)
        : IntervalTreeUniform(intervals_in ? *intervals_in : std::vector<Interval>())
    {
        configure_dfs_sampler(sampler_kind, block_size, middle_mode);
        configure_local_sampler(local_kind);
        if (!intervals_in || intervals_in->empty() || root == -1) return;

        // Allocate parallel node metadata.
        relevant_nodes.resize(node_count);

        // Build side-specific prefix/suffix weights and samplers.
        build_relevance_structures(root);

        if (!DFSorder_intervals.empty())
        {
            std::vector<double> dfs_weights;
            dfs_weights.reserve(DFSorder_intervals.size());
            for(unsigned int idx : DFSorder_intervals) dfs_weights.push_back(intervals[idx].second-intervals[idx].first);
            if (dfs_sampler_kind == DfsSamplerKind::Block) {
                BlockWeightedRangeSamplerOptions options;
                options.block_size = dfs_block_size;
                options.middle_mode = dfs_middle_mode;
                dfs_order_block_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    dfs_weights, options);
            } else {
                dfs_order_sampler = std::make_unique<SegmentTreeWalkerAlias>(dfs_weights);
            }
        }
    }

    void Relevance_Independent_Range_Sampling(const std::pair<unsigned int, unsigned int> &query,
                                             unsigned int t,
                                             std::vector<unsigned int>& result_index)
    {
        result_index.clear();
        if (t == 0) return;
        irs::sampling::TopSamplerTimer total_timer(
            irs::sampling::TopSamplerProfiler::mutable_stats().total_sampling_time_ns);
        // Relevance is overlap length:
        // relevance(x, q) = max(0, min(x.r, q.r) - max(x.l, q.l)).
        // Reuse the base candidate decomposition and sample by overlap length within each candidate.
        static thread_local std::vector<Node_log> tl_candidates;
        tl_candidates.clear();

        if (root != -1)
        {
            compute_candidates(query.first, query.second, root,
                               tl_candidates);
        }

        if (tl_candidates.empty()) return;

        const size_t m = tl_candidates.size();

        static thread_local std::vector<double> tl_weights;
        if (tl_weights.capacity() < m) tl_weights.reserve(static_cast<size_t>(m * 1.5) + 1);
        tl_weights.resize(m);

        auto positive_diff = [](unsigned int hi, unsigned int lo) -> double {
            return (hi > lo) ? static_cast<double>(hi - lo) : 0.0;
        };

        double total_top_weight = 0.0;

        for (unsigned int i = 0; i < m; ++i)
        {
            const auto& cand = tl_candidates[i];
            const auto& rnode = relevant_nodes[cand.node_index];
            const auto& now_node = nodes[cand.node_index];

            double w = 0.0;

            switch (cand._case)
            {
                case 4:
                {
                    // Fully covered subtree: each interval contributes its own length.
                    w = rnode.weight_dfs_total;
                    break;
                }

                case 3:
                {
                    // Query crosses the key; every interval at this node contains the key.
                    // The overlap length splits into left and right contributions.
                    double partL1 = rnode.left_prefix_weights[now_node.num] - rnode.left_prefix_weights[cand.num1];
                    double partL2 = 0.0;
                    if (cand.num1 == now_node.num) {
                        partL2 = static_cast<double>(cand.num1) * positive_diff(now_node.key, query.first);
                    } else {
                        partL2 = static_cast<double>(cand.num1) *
                                 positive_diff(intervals[left_id_at(now_node, cand.num1)].first, query.first);
                    }

                    double partR1 = rnode.right_suffix_weights[now_node.num] - rnode.right_suffix_weights[cand.num2];
                    double partR2 = 0.0;
                    if (cand.num2 == now_node.num) {
                        partR2 = static_cast<double>(cand.num2) * positive_diff(query.second, now_node.key);
                    } else {
                        partR2 = static_cast<double>(cand.num2) *
                                 positive_diff(query.second, intervals[right_id_at(now_node, cand.num2)].second);
                    }

                    w = partL1 + partL2 + partR1 + partR2;
                    break;
                }

                case 1:
                {
                    // Query lies left of the key; all node intervals satisfy x.r >= key > query.second.
                    // Thus overlap = query.second - max(x.l, query.first).
                    const uint32_t k = cand.num1; // count: x.l <= query.second under closed-interval semantics
                    const uint32_t p = cand.num2; // count: x.l < query.first

                    if (k > 0) {
                        if (p >= k) {
                            // All candidate intervals start before the query left boundary.
                            w = static_cast<double>(k) * positive_diff(query.second, query.first);
                        } else {
                            double part0 = 0.0;
                            if (p > 0) {
                                part0 = static_cast<double>(p) *
                                        positive_diff(intervals[left_id_at(now_node, p)].first, query.first);
                            }

                            double partMid = 0.0;
                            if (p + 1 <= k - 1) {
                                partMid = rnode.left_prefix_weights[k - 1] -
                                          rnode.left_prefix_weights[p];
                            }

                            double partLast = static_cast<double>(k) *
                                              positive_diff(query.second, intervals[left_id_at(now_node, k - 1)].first);

                            w = part0 + partMid + partLast;
                        }
                    }
                    break;
                }

                case 2:
                {
                    // Query lies right of the key; all node intervals satisfy x.l <= key < query.first.
                    // Thus overlap = min(x.r, query.second) - query.first.
                    const uint32_t k = cand.num1; // count: x.r >= query.first
                    const uint32_t p = cand.num2; // count: x.r >= query.second

                    if (k > 0) {
                        if (p >= k) {
                            // All candidate intervals cover the whole query.
                            w = static_cast<double>(k) * positive_diff(query.second, query.first);
                        } else {
                            double part0 = 0.0;
                            if (p > 0) {
                                part0 = static_cast<double>(p) *
                                        positive_diff(query.second, intervals[right_id_at(now_node, p)].second);
                            }

                            double partMid = 0.0;
                            if (p + 1 <= k - 1) {
                                partMid = rnode.right_suffix_weights[k - 1] -
                                          rnode.right_suffix_weights[p];
                            }

                            double partLast = static_cast<double>(k) *
                                              positive_diff(intervals[right_id_at(now_node, k - 1)].second, query.first);

                            w = part0 + partMid + partLast;
                        }
                    }
                    break;
                }

                default:
                    break;
            }

            tl_weights[i] = w;
            total_top_weight += w;
        }

        if (total_top_weight <= 0.0) return;

        if (result_index.capacity() < t) result_index.reserve(t);

        static thread_local WalkerAlias toplevel_alias;

        static thread_local std::vector<uint32_t> tl_counts;
        static thread_local std::vector<uint32_t> tl_active;

        if (tl_counts.size() < m) tl_counts.resize(m, 0);
        tl_active.clear();

        static thread_local Xoroshiro128Plus fast_rng;

        auto switch_left_bucket_range = [&](RelevantNodeInfo& rnode,
                                            uint32_t l,
                                            uint32_t r) -> bool {
            if (l > r) return false;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                if (!rnode.left_block_sampler) return false;
                rnode.left_block_sampler->switch_range_inclusive(l, r);
                return rnode.left_block_sampler->current_total_weight() > 0.0;
            }
            if (!rnode.left_sampler) return false;
            rnode.left_sampler->switch_range(static_cast<int>(l), static_cast<int>(r));
            return true;
        };

        auto switch_right_bucket_range = [&](RelevantNodeInfo& rnode,
                                             uint32_t l,
                                             uint32_t r) -> bool {
            if (l > r) return false;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                if (!rnode.right_block_sampler) return false;
                rnode.right_block_sampler->switch_range_inclusive(l, r);
                return rnode.right_block_sampler->current_total_weight() > 0.0;
            }
            if (!rnode.right_sampler) return false;
            rnode.right_sampler->switch_range(static_cast<int>(l), static_cast<int>(r));
            return true;
        };

        auto emit_left_bucket_samples = [&](RelevantNodeInfo& rnode,
                                            const Node& node,
                                            uint32_t sample_count) {
            if (sample_count == 0) return;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                rnode.left_block_sampler->sample_active_batch(sample_count, fast_rng, [&](uint32_t bucket_idx) {
                    assert(bucket_idx >= 1 && bucket_idx <= node.num);
                    if (bucket_idx == 0) return;
                    int pick = fast_rng.next_int(bucket_idx);
                    result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                });
            } else {
                for (uint32_t c = 0; c < sample_count; ++c) {
                    int bucket_idx = rnode.left_sampler->sample(fast_rng);
                    assert(bucket_idx >= 1 && static_cast<uint32_t>(bucket_idx) <= node.num);
                    if (bucket_idx <= 0) continue;
                    int pick = fast_rng.next_int(bucket_idx);
                    result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                }
            }
        };

        auto emit_right_bucket_samples = [&](RelevantNodeInfo& rnode,
                                             const Node& node,
                                             uint32_t sample_count) {
            if (sample_count == 0) return;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                rnode.right_block_sampler->sample_active_batch(sample_count, fast_rng, [&](uint32_t bucket_idx) {
                    assert(bucket_idx >= 1 && bucket_idx <= node.num);
                    if (bucket_idx == 0) return;
                    int pick = fast_rng.next_int(bucket_idx);
                    result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                });
            } else {
                for (uint32_t c = 0; c < sample_count; ++c) {
                    int bucket_idx = rnode.right_sampler->sample(fast_rng);
                    assert(bucket_idx >= 1 && static_cast<uint32_t>(bucket_idx) <= node.num);
                    if (bucket_idx <= 0) continue;
                    int pick = fast_rng.next_int(bucket_idx);
                    result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                }
            }
        };

        if (irs::sampling::should_use_multinomial_counts(top_sampler_mode, t, tl_weights)) {
            irs::sampling::generate_multinomial_counts(tl_weights, t, fast_rng, tl_counts, tl_active);
        } else {
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_build_time_ns);
                toplevel_alias.rebuild(tl_weights);
            }
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_draw_time_ns);
                for (unsigned int i = 0; i < t; ++i) {
                    int idx = toplevel_alias.sample(fast_rng);
                    if (tl_counts[idx] == 0) tl_active.push_back(idx);
                    tl_counts[idx]++;
                }
            }
            irs::sampling::record_alias_top_sampler_query(tl_weights,
                                                          static_cast<uint32_t>(tl_active.size()));
        }

        {
            irs::sampling::TopSamplerTimer local_timer(
                irs::sampling::TopSamplerProfiler::mutable_stats().local_sampling_time_ns);
            for (uint32_t idx : tl_active)
            {
                uint32_t count = tl_counts[idx];
                tl_counts[idx] = 0;

                if (count == 0) continue;

                const auto& cand = tl_candidates[idx];
                const auto& node = nodes[cand.node_index];
                auto& rnode = relevant_nodes[cand.node_index];

                if (cand._case == 4)
                {
                    if (dfs_sampler_kind == DfsSamplerKind::Block) {
                        if (!dfs_order_block_sampler) continue;
                        dfs_order_block_sampler->switch_range_inclusive(node.DFSorder_left,
                                                                        node.DFSorder_right);
                        if (dfs_order_block_sampler->current_total_weight() <= 0.0) continue;
                        dfs_order_block_sampler->sample_active_batch(count, fast_rng, [&](uint32_t rank) {
                            result_index.push_back(DFSorder_intervals[rank]);
                        });
                    } else {
                        if (!dfs_order_sampler) continue;
                        dfs_order_sampler->switch_range(node.DFSorder_left, node.DFSorder_right);
                        for (uint32_t c = 0; c < count; ++c) {
                            result_index.push_back(DFSorder_intervals[dfs_order_sampler->sample(fast_rng)]);
                        }
                    }
                }
                else if (cand._case == 3)
                {
                double partL1 = rnode.left_prefix_weights[node.num] - rnode.left_prefix_weights[cand.num1];
                double partL2 = 0.0;
                if (cand.num1 == node.num) {
                    partL2 = static_cast<double>(cand.num1) * positive_diff(node.key, query.first);
                } else {
                    partL2 = static_cast<double>(cand.num1) *
                             positive_diff(intervals[left_id_at(node, cand.num1)].first, query.first);
                }
                double wl = partL1 + partL2;

                double partR1 = rnode.right_suffix_weights[node.num] - rnode.right_suffix_weights[cand.num2];
                double partR2 = 0.0;
                if (cand.num2 == node.num) {
                    partR2 = static_cast<double>(cand.num2) * positive_diff(query.second, node.key);
                } else {
                    partR2 = static_cast<double>(cand.num2) *
                             positive_diff(query.second, intervals[right_id_at(node, cand.num2)].second);
                }
                double wr = partR1 + partR2;

                double total_w = wl + wr;
                if (total_w <= 0.0) continue;

                const bool left_bucket_ready =
                    (partL1 > 0.0) && switch_left_bucket_range(rnode, cand.num1 + 1, node.num);
                const bool right_bucket_ready =
                    (partR1 > 0.0) && switch_right_bucket_range(rnode, cand.num2 + 1, node.num);
                if ((partL1 > 0.0 && !left_bucket_ready) ||
                    (partR1 > 0.0 && !right_bucket_ready)) {
                    continue;
                }

                if (local_sampler_kind == LocalSamplerKind::Block) {
                    uint32_t left_bucket_count = 0;
                    uint32_t left_uniform_count = 0;
                    uint32_t right_bucket_count = 0;
                    uint32_t right_uniform_count = 0;

                    for (uint32_t c = 0; c < count; ++c) {
                        double r = fast_rng.next_double() * total_w;
                        if (left_bucket_ready && r < partL1) {
                            ++left_bucket_count;
                        } else if (partL2 > 0.0 && r < partL1 + partL2) {
                            ++left_uniform_count;
                        } else if (right_bucket_ready && r < partL1 + partL2 + partR1) {
                            ++right_bucket_count;
                        } else {
                            ++right_uniform_count;
                        }
                    }

                    emit_left_bucket_samples(rnode, node, left_bucket_count);
                    for (uint32_t c = 0; c < left_uniform_count; ++c) {
                        if (cand.num1 > 0) {
                            int pick = fast_rng.next_int(cand.num1);
                            result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                        }
                    }
                    emit_right_bucket_samples(rnode, node, right_bucket_count);
                    for (uint32_t c = 0; c < right_uniform_count; ++c) {
                        if (cand.num2 > 0) {
                            int pick = fast_rng.next_int(cand.num2);
                            result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                        }
                    }
                } else {
                    for (uint32_t c = 0; c < count; ++c)
                    {
                        // One random number chooses among the four disjoint contribution parts:
                        // left-bucket, left-uniform, right-bucket, right-uniform.
                        double r = fast_rng.next_double() * total_w;

                        if (left_bucket_ready && r < partL1) {
                            emit_left_bucket_samples(rnode, node, 1);
                        } else if (partL2 > 0.0 && r < partL1 + partL2) {
                            if (cand.num1 > 0) {
                                int pick = fast_rng.next_int(cand.num1);
                                result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                            }
                        } else if (right_bucket_ready && r < partL1 + partL2 + partR1) {
                            emit_right_bucket_samples(rnode, node, 1);
                        } else {
                            if (cand.num2 > 0) {
                                int pick = fast_rng.next_int(cand.num2);
                                result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                            }
                        }
                    }
                }
            }
            else if (cand._case == 1)
            {
                const uint32_t k = cand.num1; // x.l < query.second
                const uint32_t p = cand.num2; // x.l < query.first

                if (k == 0) continue;

                if (p >= k)
                {
                    for (uint32_t c = 0; c < count; ++c) {
                        int pick = fast_rng.next_int(k);
                        result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                    }
                }
                else
                {
                    double part0 = 0.0;
                    if (p > 0) {
                        part0 = static_cast<double>(p) *
                                positive_diff(intervals[left_id_at(node, p)].first, query.first);
                    }

                    double partMid = 0.0;
                    if (p + 1 <= k - 1) {
                        partMid = rnode.left_prefix_weights[k - 1] -
                                  rnode.left_prefix_weights[p];
                    }

                    double partLast = static_cast<double>(k) *
                                      positive_diff(query.second, intervals[left_id_at(node, k - 1)].first);

                    double total_w = part0 + partMid + partLast;
                    if (total_w <= 0.0) continue;

                    const bool mid_ready =
                        (partMid > 0.0) && switch_left_bucket_range(rnode, p + 1, k - 1);
                    if (partMid > 0.0 && !mid_ready) continue;

                    if (local_sampler_kind == LocalSamplerKind::Block) {
                        uint32_t part0_count = 0;
                        uint32_t mid_count = 0;
                        uint32_t last_count = 0;
                        for (uint32_t c = 0; c < count; ++c) {
                            double r = fast_rng.next_double() * total_w;
                            if (part0 > 0.0 && r < part0) {
                                ++part0_count;
                            } else if (mid_ready && r < part0 + partMid) {
                                ++mid_count;
                            } else {
                                ++last_count;
                            }
                        }

                        for (uint32_t c = 0; c < part0_count; ++c) {
                            int pick = fast_rng.next_int(p);
                            result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                        }
                        emit_left_bucket_samples(rnode, node, mid_count);
                        for (uint32_t c = 0; c < last_count; ++c) {
                            int pick = fast_rng.next_int(k);
                            result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                        }
                    } else {
                        for (uint32_t c = 0; c < count; ++c)
                        {
                            double r = fast_rng.next_double() * total_w;

                            if (part0 > 0.0 && r < part0)
                            {
                                int pick = fast_rng.next_int(p);
                                result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                            }
                            else if (mid_ready && r < part0 + partMid)
                            {
                                emit_left_bucket_samples(rnode, node, 1);
                            }
                            else
                            {
                                int pick = fast_rng.next_int(k);
                                result_index.push_back(left_id_at(node, static_cast<unsigned int>(pick)));
                            }
                        }
                    }
                }
            }
            else if (cand._case == 2)
            {
                const uint32_t k = cand.num1; // x.r >= query.first
                const uint32_t p = cand.num2; // x.r >= query.second

                if (k == 0) continue;

                if (p >= k)
                {
                    for (uint32_t c = 0; c < count; ++c) {
                        int pick = fast_rng.next_int(k);
                        result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                    }
                }
                else
                {
                    double part0 = 0.0;
                    if (p > 0) {
                        part0 = static_cast<double>(p) *
                                positive_diff(query.second, intervals[right_id_at(node, p)].second);
                    }

                    double partMid = 0.0;
                    if (p + 1 <= k - 1) {
                        partMid = rnode.right_suffix_weights[k - 1] -
                                  rnode.right_suffix_weights[p];
                    }

                    double partLast = static_cast<double>(k) *
                                      positive_diff(intervals[right_id_at(node, k - 1)].second, query.first);

                    double total_w = part0 + partMid + partLast;
                    if (total_w <= 0.0) continue;

                    const bool mid_ready =
                        (partMid > 0.0) && switch_right_bucket_range(rnode, p + 1, k - 1);
                    if (partMid > 0.0 && !mid_ready) continue;

                    if (local_sampler_kind == LocalSamplerKind::Block) {
                        uint32_t part0_count = 0;
                        uint32_t mid_count = 0;
                        uint32_t last_count = 0;
                        for (uint32_t c = 0; c < count; ++c) {
                            double r = fast_rng.next_double() * total_w;
                            if (part0 > 0.0 && r < part0) {
                                ++part0_count;
                            } else if (mid_ready && r < part0 + partMid) {
                                ++mid_count;
                            } else {
                                ++last_count;
                            }
                        }

                        for (uint32_t c = 0; c < part0_count; ++c) {
                            int pick = fast_rng.next_int(p);
                            result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                        }
                        emit_right_bucket_samples(rnode, node, mid_count);
                        for (uint32_t c = 0; c < last_count; ++c) {
                            int pick = fast_rng.next_int(k);
                            result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                        }
                    } else {
                        for (uint32_t c = 0; c < count; ++c)
                        {
                            double r = fast_rng.next_double() * total_w;

                            if (part0 > 0.0 && r < part0)
                            {
                                int pick = fast_rng.next_int(p);
                                result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                            }
                            else if (mid_ready && r < part0 + partMid)
                            {
                                emit_right_bucket_samples(rnode, node, 1);
                            }
                            else
                            {
                                int pick = fast_rng.next_int(k);
                                result_index.push_back(right_id_at(node, static_cast<unsigned int>(pick)));
                            }
                        }
                    }
                }
                }
            }
        }

        irs::sampling::random_permute_samples(result_index, fast_rng);
        return;
    }

	    std::vector<unsigned int> Relevance_Independent_Range_Sampling(const std::pair<unsigned int, unsigned int> &query, unsigned int t)
	    {
	        std::vector<unsigned int> result_index;
	        Relevance_Independent_Range_Sampling(query, t, result_index);
	        return result_index;
	    }

	    size_t get_byte_size() const {
        size_t bytes = IntervalTreeUniform::get_byte_size();
        // IntervalTreeUniform::get_byte_size() accounts for sizeof(IntervalTreeUniform), not the derived object.
        bytes += sizeof(IntervalTreeRelevance) - sizeof(IntervalTreeUniform);
        bytes += relevant_nodes.capacity() * sizeof(RelevantNodeInfo);
        for (const auto& rn : relevant_nodes) {
            bytes += rn.left_prefix_weights.capacity() * sizeof(double);
            bytes += rn.right_suffix_weights.capacity() * sizeof(double);
            if (rn.left_sampler) bytes += rn.left_sampler->get_byte_size();
            if (rn.right_sampler) bytes += rn.right_sampler->get_byte_size();
            if (rn.left_block_sampler) bytes += rn.left_block_sampler->get_byte_size();
            if (rn.right_block_sampler) bytes += rn.right_block_sampler->get_byte_size();
        }
        if (dfs_order_sampler) bytes += dfs_order_sampler->get_byte_size();
        if (dfs_order_block_sampler) bytes += dfs_order_block_sampler->get_byte_size();
        return bytes;
    }
};

class IntervalTreeRelevanceMultinomial : public IntervalTreeRelevance
{
public:
    IntervalTreeRelevanceMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    explicit IntervalTreeRelevanceMultinomial(const std::vector<Interval>* intervals_in)
        : IntervalTreeRelevance(intervals_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }
};

class IntervalTreeBlockLocalDfsLinearLogRelevance : public IntervalTreeRelevance
{
public:
    IntervalTreeBlockLocalDfsLinearLogRelevance() {
        configure_local_sampler(LocalSamplerKind::Block);
        configure_dfs_sampler(DfsSamplerKind::Block, 0, MiddleSamplerMode::BlockAlias);
    }

    explicit IntervalTreeBlockLocalDfsLinearLogRelevance(const std::vector<Interval>* intervals_in)
        : IntervalTreeRelevance(intervals_in,
                                DfsSamplerKind::Block,
                                0,
                                MiddleSamplerMode::BlockAlias,
                                LocalSamplerKind::Block) {}
};

class IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial
    : public IntervalTreeBlockLocalDfsLinearLogRelevance
{
public:
    IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    explicit IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial(const std::vector<Interval>* intervals_in)
        : IntervalTreeBlockLocalDfsLinearLogRelevance(intervals_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Relevance_Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_INTERVAL_TREE_RELEVANCE_IMPL_HPP
