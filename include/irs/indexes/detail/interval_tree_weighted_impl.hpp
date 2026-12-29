#ifndef IRS_INDEXES_DETAIL_INTERVAL_TREE_WEIGHTED_IMPL_HPP
#define IRS_INDEXES_DETAIL_INTERVAL_TREE_WEIGHTED_IMPL_HPP

#include <vector>
#include <algorithm>
#include <memory>
#include <iostream>
#include <random>

#include "interval_tree_uniform_impl.hpp"
#include "../../sampling/detail/block_weighted_range_sampler_impl.hpp"
#include "../../sampling/detail/sampler_impl.hpp"
#include "../../sampling/detail/top_sampler_impl.hpp"

namespace irs::indexes {

class IntervalTreeWeighted : public IntervalTreeUniform
{
public:
    enum class DfsSamplerKind {
        SegmentTree,
        Block
    };

    enum class LocalSamplerKind {
        FenwickPrefix,
        Block
    };

protected:
    struct WeightedNodeInfo {
        // Case 1 / 2 / 3 only need prefix ranges on node.left_sorted / node.right_sorted.
        // Use FenwickPrefixWalkerAlias instead of SegmentTreeWalkerAlias.
        std::unique_ptr<FenwickPrefixWalkerAlias> left_sampler;
        std::unique_ptr<FenwickPrefixWalkerAlias> right_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> left_block_sampler;
        std::unique_ptr<BlockWeightedRangeSamplerAdapter> right_block_sampler;

        double weight_total = 0.0;      // current node total weight
        double weight_dfs_total = 0.0;  // subtree total weight, used by case 4
    };

    std::vector<WeightedNodeInfo> weighted_nodes;

    // Case 4 is an arbitrary DFS-order interval [DFSorder_left, DFSorder_right],
    // so it still needs SegmentTreeWalkerAlias.
    std::unique_ptr<SegmentTreeWalkerAlias> dfs_order_sampler;
    std::unique_ptr<BlockWeightedRangeSamplerAdapter> dfs_order_block_sampler;
    const std::vector<double>* weights_ptr = nullptr;
    DfsSamplerKind dfs_sampler_kind = DfsSamplerKind::SegmentTree;
    LocalSamplerKind local_sampler_kind = LocalSamplerKind::FenwickPrefix;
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

    void build_weight_structures(int node_idx)
    {
        if (node_idx == -1) return;

        const Node& node = nodes[node_idx];
        WeightedNodeInfo& wnode = weighted_nodes[node_idx];

        build_weight_structures(node.left_child);
        build_weight_structures(node.right_child);

        if (node.left_len > 0)
        {
            std::vector<double> w_left;
            w_left.reserve(node.left_len);

            double running_total = 0.0;
            const unsigned int* ids = left_ids_data(node);
            for (unsigned int i = 0; i < node.left_len; ++i)
            {
                const unsigned int idx = ids[i];
                double w = (*weights_ptr)[idx];
                w_left.push_back(w);
                if (w > 0.0) running_total += w;
            }
            wnode.weight_total = running_total;
            if (local_sampler_kind == LocalSamplerKind::Block) {
                wnode.left_block_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    w_left, local_block_options);
            } else {
                wnode.left_sampler = std::make_unique<FenwickPrefixWalkerAlias>(w_left);
            }
        }

        if (node.right_len > 0)
        {
            std::vector<double> w_right;
            w_right.reserve(node.right_len);

            const unsigned int* ids = right_ids_data(node);
            for (unsigned int i = 0; i < node.right_len; ++i)
            {
                const unsigned int idx = ids[i];
                double w = (*weights_ptr)[idx];
                w_right.push_back(w);
            }
            if (local_sampler_kind == LocalSamplerKind::Block) {
                wnode.right_block_sampler = std::make_unique<BlockWeightedRangeSamplerAdapter>(
                    w_right, local_block_options);
            } else {
                wnode.right_sampler = std::make_unique<FenwickPrefixWalkerAlias>(w_right);
            }
        }

        wnode.weight_dfs_total = wnode.weight_total;
        if (node.left_child != -1)  wnode.weight_dfs_total += weighted_nodes[node.left_child].weight_dfs_total;
        if (node.right_child != -1) wnode.weight_dfs_total += weighted_nodes[node.right_child].weight_dfs_total;
    }

public:
    IntervalTreeWeighted() : IntervalTreeUniform() {}

    IntervalTreeWeighted(const std::vector<Interval>* intervals_in,
                           const std::vector<double>* weights_in,
                           DfsSamplerKind sampler_kind = DfsSamplerKind::SegmentTree,
                           uint32_t block_size = 0,
                           MiddleSamplerMode middle_mode = MiddleSamplerMode::BlockAlias,
                           LocalSamplerKind local_kind = LocalSamplerKind::FenwickPrefix)
        : IntervalTreeUniform(intervals_in ? *intervals_in : std::vector<Interval>()), weights_ptr(weights_in)
    {
        configure_dfs_sampler(sampler_kind, block_size, middle_mode);
        configure_local_sampler(local_kind);
        if (!intervals_in || intervals_in->empty() || !weights_in || weights_in->empty() || root == -1) return;

        weighted_nodes.resize(node_count);
        build_weight_structures(root);

        if (!DFSorder_intervals.empty()) {
            std::vector<double> dfs_weights;
            dfs_weights.reserve(DFSorder_intervals.size());
            for (unsigned int idx : DFSorder_intervals) {
                dfs_weights.push_back((*weights_ptr)[idx]);
            }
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
        weighted_nodes.shrink_to_fit();
    }

    void Weighted_Independent_Range_Sampling(const std::pair<unsigned int, unsigned int>& query,
                                             unsigned int t,
                                             std::vector<unsigned int>& result_index)
    {
        result_index.clear();
        if (t == 0) return;
        irs::sampling::TopSamplerTimer total_timer(
            irs::sampling::TopSamplerProfiler::mutable_stats().total_sampling_time_ns);

        static thread_local std::vector<Node_log> tl_candidates;
        tl_candidates.clear();

        if (root != -1)
        {
            compute_candidates(query.first, query.second, root,
                               tl_candidates);
        }

        if (tl_candidates.empty()) return;
        if (result_index.capacity() < t) result_index.reserve(t);

        const size_t m = tl_candidates.size();

        static thread_local std::vector<double> tl_weights;
        if (tl_weights.capacity() < m) tl_weights.reserve(static_cast<size_t>(m * 1.5) + 1);
        tl_weights.resize(m);

        double total_top_weight = 0.0;
        for (unsigned int i = 0; i < m; ++i)
        {
            const auto& cand = tl_candidates[i];
            const auto& wnode = weighted_nodes[cand.node_index];
            double w = 0.0;

            switch (cand._case)
            {
                case 4:
                    w = wnode.weight_dfs_total;
                    break;
                case 3:
                    w = wnode.weight_total;
                    break;
                case 1:
                    if (cand.num1 > 0) {
                        if (local_sampler_kind == LocalSamplerKind::Block && wnode.left_block_sampler) {
                            w = wnode.left_block_sampler->range_weight_half_open(0, cand.num1);
                        } else if (wnode.left_sampler) {
                            w = wnode.left_sampler->get_prefix_weight(static_cast<int>(cand.num1));
                        }
                    }
                    break;
                case 2:
                    if (cand.num1 > 0) {
                        if (local_sampler_kind == LocalSamplerKind::Block && wnode.right_block_sampler) {
                            w = wnode.right_block_sampler->range_weight_half_open(0, cand.num1);
                        } else if (wnode.right_sampler) {
                            w = wnode.right_sampler->get_prefix_weight(static_cast<int>(cand.num1));
                        }
                    }
                    break;
                default:
                    break;
            }

            tl_weights[i] = w;
            total_top_weight += w;
        }

        if (total_top_weight <= 0.0) return;

        static thread_local Xoroshiro128Plus fast_rng;

        auto sample_weighted_candidate = [&](const Node_log& cand, uint32_t count) {
            if (count == 0) return;
            const auto& node = nodes[cand.node_index];
            const auto& wnode = weighted_nodes[cand.node_index];

            if (cand._case == 4)
            {
                if (dfs_sampler_kind == DfsSamplerKind::Block) {
                    if (!dfs_order_block_sampler) return;
                    dfs_order_block_sampler->switch_range_inclusive(node.DFSorder_left,
                                                                    node.DFSorder_right);
                    if (dfs_order_block_sampler->current_total_weight() <= 0.0) return;
                    dfs_order_block_sampler->sample_active_batch(count, fast_rng, [&](uint32_t rank) {
                        result_index.push_back(DFSorder_intervals[rank]);
                    });
                } else {
                    if (!dfs_order_sampler) return;
                    dfs_order_sampler->switch_range(node.DFSorder_left, node.DFSorder_right);
                    for (uint32_t c = 0; c < count; ++c) {
                        result_index.push_back(DFSorder_intervals[dfs_order_sampler->sample(fast_rng)]);
                    }
                }
            }
            else if (cand._case == 3)
            {
                if (local_sampler_kind == LocalSamplerKind::Block && wnode.left_block_sampler) {
                    wnode.left_block_sampler->switch_range_half_open(0, node.left_len);
                    if (wnode.left_block_sampler->get_current_total_weight() <= 0.0) return;
                    wnode.left_block_sampler->sample_active_batch(count, fast_rng, [&](uint32_t rank) {
                        result_index.push_back(left_id_at(node, rank));
                    });
                } else if (wnode.left_sampler) {
                    wnode.left_sampler->switch_prefix(static_cast<int>(node.left_len));
                    for (uint32_t c = 0; c < count; ++c) {
                        result_index.push_back(left_id_at(node, wnode.left_sampler->sample(fast_rng)));
                    }
                }
            }
            else if (cand._case == 1)
            {
                if (cand.num1 > 0) {
                    if (local_sampler_kind == LocalSamplerKind::Block && wnode.left_block_sampler) {
                        wnode.left_block_sampler->switch_range_half_open(0, cand.num1);
                        if (wnode.left_block_sampler->get_current_total_weight() <= 0.0) return;
                        wnode.left_block_sampler->sample_active_batch(count, fast_rng, [&](uint32_t rank) {
                            result_index.push_back(left_id_at(node, rank));
                        });
                    } else if (wnode.left_sampler) {
                        wnode.left_sampler->switch_prefix(static_cast<int>(cand.num1));
                        for (uint32_t c = 0; c < count; ++c) {
                            result_index.push_back(left_id_at(node, wnode.left_sampler->sample(fast_rng)));
                        }
                    }
                }
            }
            else if (cand._case == 2)
            {
                if (cand.num1 > 0) {
                    if (local_sampler_kind == LocalSamplerKind::Block && wnode.right_block_sampler) {
                        wnode.right_block_sampler->switch_range_half_open(0, cand.num1);
                        if (wnode.right_block_sampler->get_current_total_weight() <= 0.0) return;
                        wnode.right_block_sampler->sample_active_batch(count, fast_rng, [&](uint32_t rank) {
                            result_index.push_back(right_id_at(node, rank));
                        });
                    } else if (wnode.right_sampler) {
                        wnode.right_sampler->switch_prefix(static_cast<int>(cand.num1));
                        for (uint32_t c = 0; c < count; ++c) {
                            result_index.push_back(right_id_at(node, wnode.right_sampler->sample(fast_rng)));
                        }
                    }
                }
            }
        };

        // Fast path: avoid top-level alias/count arrays if all probability mass is one component.
        if (m == 1) {
            sample_weighted_candidate(tl_candidates[0], t);
            irs::sampling::random_permute_samples(result_index, fast_rng);
            return;
        }

        static thread_local WalkerAlias toplevel_alias;

        static thread_local std::vector<uint32_t> tl_counts;
        static thread_local std::vector<uint32_t> tl_active;
        if (tl_counts.size() < m) tl_counts.resize(m, 0);
        tl_active.clear();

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
                sample_weighted_candidate(tl_candidates[idx], count);
            }
        }
        irs::sampling::random_permute_samples(result_index, fast_rng);
    }

	    std::vector<unsigned int> Weighted_Independent_Range_Sampling(const std::pair<unsigned int, unsigned int>& query, unsigned int t)
	    {
	        std::vector<unsigned int> result_index;
	        Weighted_Independent_Range_Sampling(query, t, result_index);
	        return result_index;
	    }

	    size_t get_byte_size() const
    {
        size_t bytes = IntervalTreeUniform::get_byte_size();
        // IntervalTreeUniform::get_byte_size() accounts for sizeof(IntervalTreeUniform), not the derived object.
        bytes += sizeof(IntervalTreeWeighted) - sizeof(IntervalTreeUniform);
        bytes += weighted_nodes.capacity() * sizeof(WeightedNodeInfo);
        for (const auto& wn : weighted_nodes) {
            if (wn.left_sampler)  bytes += wn.left_sampler->get_byte_size();
            if (wn.right_sampler) bytes += wn.right_sampler->get_byte_size();
            if (wn.left_block_sampler)  bytes += wn.left_block_sampler->get_byte_size();
            if (wn.right_block_sampler) bytes += wn.right_block_sampler->get_byte_size();
        }
        if (dfs_order_sampler) bytes += dfs_order_sampler->get_byte_size();
        if (dfs_order_block_sampler) bytes += dfs_order_block_sampler->get_byte_size();
        return bytes;
    }
};

class IntervalTreeWeightedMultinomial : public IntervalTreeWeighted
{
public:
    IntervalTreeWeightedMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    IntervalTreeWeightedMultinomial(const std::vector<Interval>* intervals_in,
                                    const std::vector<double>* weights_in)
        : IntervalTreeWeighted(intervals_in, weights_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }
};

class IntervalTreeBlockLocalDfsLinearLogWeighted : public IntervalTreeWeighted
{
public:
    IntervalTreeBlockLocalDfsLinearLogWeighted() {
        configure_local_sampler(LocalSamplerKind::Block);
        configure_dfs_sampler(DfsSamplerKind::Block, 0, MiddleSamplerMode::BlockAlias);
    }

    IntervalTreeBlockLocalDfsLinearLogWeighted(const std::vector<Interval>* intervals_in,
                                                 const std::vector<double>* weights_in)
        : IntervalTreeWeighted(intervals_in,
                               weights_in,
                               DfsSamplerKind::Block,
                               0,
                               MiddleSamplerMode::BlockAlias,
                               LocalSamplerKind::Block) {}
};

class IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial
    : public IntervalTreeBlockLocalDfsLinearLogWeighted
{
public:
    IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial(const std::vector<Interval>* intervals_in,
                                                            const std::vector<double>* weights_in)
        : IntervalTreeBlockLocalDfsLinearLogWeighted(intervals_in, weights_in) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Weighted_Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_INTERVAL_TREE_WEIGHTED_IMPL_HPP
