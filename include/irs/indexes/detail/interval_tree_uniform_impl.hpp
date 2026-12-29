#ifndef IRS_INDEXES_DETAIL_INTERVAL_TREE_UNIFORM_IMPL_HPP
#define IRS_INDEXES_DETAIL_INTERVAL_TREE_UNIFORM_IMPL_HPP

#include <vector>
#include <algorithm>
#include <memory>
#include <iostream>
#include <cmath>
#include <tuple>
#include <chrono>
#include <random>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cassert>

#include "../../common/detail/profiler_impl.hpp"
#include "../../sampling/detail/sampler_impl.hpp"
#include "../../sampling/detail/top_sampler_impl.hpp"
#include "../../common/detail/my_utils_impl.hpp"

namespace irs::indexes {

class IntervalTreeUniform
{
public:
    struct LoggingProfileStats {
        uint64_t visited_nodes = 0;
        uint64_t full_cover_count = 0;
        uint64_t no_overlap_prune_count = 0;
        uint64_t child_full_cover_shortcut_count = 0;
        uint64_t case1_count = 0;
        uint64_t case2_count = 0;
        uint64_t case3_count = 0;
        uint64_t case4_count = 0;
        uint64_t candidate_count = 0;
        uint32_t max_depth = 0;
    };

    static void set_logging_profile_enabled(bool enabled) {
        logging_profile_enabled() = enabled;
    }

    static void reset_logging_profile() {
        logging_profile_stats() = LoggingProfileStats{};
    }

    static LoggingProfileStats get_logging_profile_stats() {
        return logging_profile_stats();
    }

protected:
    int root = -1;
    int N = 0;
    int node_count = 0;
    int dep_count = 0;
    int tt_count = 0;

    std::vector<unsigned int> DFSorder_intervals;
    unsigned int DFSorder_counter = 0;

    std::vector<Node> nodes;
    std::vector<unsigned int> left_ids_pool;
    std::vector<unsigned int> right_ids_pool;
    std::vector<Interval> intervals;

    std::vector<Node_log> candidates_cache;
    irs::sampling::TopSamplerMode top_sampler_mode = irs::sampling::TopSamplerMode::Alias;

    static bool& logging_profile_enabled()
    {
        static bool enabled = false;
        return enabled;
    }

    static LoggingProfileStats& logging_profile_stats()
    {
        static LoggingProfileStats stats;
        return stats;
    }

    static bool should_profile_logging()
    {
        return logging_profile_enabled();
    }

    static void profile_candidate(unsigned int case_type, int depth)
    {
        if (!should_profile_logging()) return;
        auto& stats = logging_profile_stats();
        ++stats.candidate_count;
        stats.max_depth = std::max(stats.max_depth, static_cast<uint32_t>(std::max(0, depth)));
        if (case_type == 1) ++stats.case1_count;
        else if (case_type == 2) ++stats.case2_count;
        else if (case_type == 3) ++stats.case3_count;
        else if (case_type == 4) {
            ++stats.case4_count;
            ++stats.full_cover_count;
        }
    }

    static unsigned int checked_pool_size(size_t value)
    {
        if (value > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error("IntervalTreeUniform id pool exceeds unsigned int offset range");
        }
        return static_cast<unsigned int>(value);
    }

    void append_node_ids(std::vector<unsigned int>& pool,
                         unsigned int& offset,
                         unsigned int& len,
                         const std::vector<unsigned int>& ids)
    {
        offset = checked_pool_size(pool.size());
        len = checked_pool_size(ids.size());
        if (len == 0) return;
        if (pool.size() + ids.size() > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
            throw std::overflow_error("IntervalTreeUniform id pool exceeds unsigned int offset range");
        }
        pool.insert(pool.end(), ids.begin(), ids.end());
    }

    inline const unsigned int* left_ids_data(const Node& node) const
    {
        if (node.left_len == 0) return nullptr;
        return left_ids_pool.data() + node.left_offset;
    }

    inline const unsigned int* right_ids_data(const Node& node) const
    {
        if (node.right_len == 0) return nullptr;
        return right_ids_pool.data() + node.right_offset;
    }

    inline unsigned int left_id_at(const Node& node, unsigned int pos) const
    {
        return left_ids_pool[node.left_offset + pos];
    }

    inline unsigned int right_id_at(const Node& node, unsigned int pos) const
    {
        return right_ids_pool[node.right_offset + pos];
    }

    // Select endpoints[n] where endpoints is the sorted merge of all left and right endpoints.
    // left_order is sorted by interval.l ascending.
    // right_order_desc is sorted by interval.r descending; we scan it backwards for ascending r.
    inline unsigned int select_median_endpoint(const std::vector<unsigned int>& left_order,
                                               const std::vector<unsigned int>& right_order_desc) const
    {
        const size_t n = left_order.size();
        size_t i = 0;
        size_t jr = right_order_desc.size(); // next ascending right endpoint is right_order_desc[jr - 1]
        unsigned int value = 0;

        for (size_t cnt = 0; cnt <= n; ++cnt)
        {
            const bool has_left = (i < n);
            const bool has_right = (jr > 0);

            if (has_left && (!has_right || intervals[left_order[i]].first <= intervals[right_order_desc[jr - 1]].second))
            {
                value = intervals[left_order[i]].first;
                ++i;
            }
            else
            {
                value = intervals[right_order_desc[jr - 1]].second;
                --jr;
            }
        }
        return value;
    }

    int build_tree_sorted(std::vector<unsigned int> left_order,
                          std::vector<unsigned int> right_order_desc,
                          int dep)
    {
        if (left_order.empty()) return -1;

        Node node;
        nodes.push_back(node);
        const int node_index = node_count++;

        const unsigned int n_now = static_cast<unsigned int>(left_order.size());
        nodes[node_index].dep = dep;
        if (dep > dep_count) dep_count = dep;

        nodes[node_index].key = select_median_endpoint(left_order, right_order_desc);
        nodes[node_index].left_margin  = intervals[left_order.front()].first;
        nodes[node_index].right_margin = intervals[right_order_desc.front()].second;

        std::vector<unsigned int> left_left_order;
        std::vector<unsigned int> right_left_order;
        std::vector<unsigned int> left_sorted_tmp;
        left_left_order.reserve(n_now >> 1);
        right_left_order.reserve(n_now >> 1);
        left_sorted_tmp.reserve(n_now);

        nodes[node_index].DFSorder_left = DFSorder_counter;
        nodes[node_index].num = 0;

        // Partition while preserving left-endpoint order.
        for (unsigned int idx : left_order)
        {
            const auto& iv = intervals[idx];
            if (iv.second < nodes[node_index].key)
            {
                left_left_order.push_back(idx);
            }
            else if (iv.first > nodes[node_index].key)
            {
                right_left_order.push_back(idx);
            }
            else
            {
                left_sorted_tmp.push_back(idx); // already sorted by left endpoint
                DFSorder_intervals.push_back(idx);
                ++DFSorder_counter;
                ++nodes[node_index].num;
            }
        }

        std::vector<unsigned int> left_right_order_desc;
        std::vector<unsigned int> right_right_order_desc;
        std::vector<unsigned int> right_sorted_tmp;
        left_right_order_desc.reserve(left_left_order.size());
        right_right_order_desc.reserve(right_left_order.size());
        right_sorted_tmp.reserve(left_sorted_tmp.size());

        // Partition while preserving right-endpoint descending order.
        for (unsigned int idx : right_order_desc)
        {
            const auto& iv = intervals[idx];
            if (iv.second < nodes[node_index].key)
            {
                left_right_order_desc.push_back(idx);
            }
            else if (iv.first > nodes[node_index].key)
            {
                right_right_order_desc.push_back(idx);
            }
            else
            {
                right_sorted_tmp.push_back(idx); // already sorted by right desc
            }
        }

        append_node_ids(left_ids_pool, nodes[node_index].left_offset,
                        nodes[node_index].left_len, left_sorted_tmp);
        append_node_ids(right_ids_pool, nodes[node_index].right_offset,
                        nodes[node_index].right_len, right_sorted_tmp);

        if (!left_left_order.empty()) {
            nodes[node_index].left_child = build_tree_sorted(std::move(left_left_order),
                                                             std::move(left_right_order_desc),
                                                             dep + 1);
        }
        if (!right_left_order.empty()) {
            nodes[node_index].right_child = build_tree_sorted(std::move(right_left_order),
                                                              std::move(right_right_order_desc),
                                                              dep + 1);
        }

        nodes[node_index].DFSorder_right = DFSorder_counter - 1;
        return node_index;
    }

    unsigned int node_left_upper_bound(const Node& node, int value) const
    {
        if (node.left_len == 0) return 0;
        const unsigned int* begin = left_ids_data(node);
        const unsigned int* end = begin + node.left_len;
        return static_cast<unsigned int>(
            std::upper_bound(begin, end, value,
                [&](int v, unsigned int id) {
                    return v < intervals[id].first;
                }) - begin);
    }

    unsigned int node_left_lower_bound(const Node& node, int value) const
    {
        if (node.left_len == 0) return 0;
        const unsigned int* begin = left_ids_data(node);
        const unsigned int* end = begin + node.left_len;
        return static_cast<unsigned int>(
            std::lower_bound(begin, end, value,
                [&](unsigned int id, int v) {
                    return intervals[id].first < v;
                }) - begin);
    }

    unsigned int node_right_count_ge(const Node& node, int value) const
    {
        if (node.right_len == 0) return 0;
        const unsigned int* begin = right_ids_data(node);
        const unsigned int* end = begin + node.right_len;
        return static_cast<unsigned int>(
            std::lower_bound(begin, end, value,
                [&](unsigned int id, int v) {
                    return intervals[id].second >= v;
                }) - begin);
    }

    void compute_candidates(int query_a, int query_b, int node_idx,
                            std::vector<Node_log>& candidate)
    {
        if (node_idx == -1 || node_idx >= node_count) return;

        const Node& node = nodes[node_idx];
        if (should_profile_logging()) {
            auto& stats = logging_profile_stats();
            ++stats.visited_nodes;
            stats.max_depth = std::max(stats.max_depth, static_cast<uint32_t>(std::max(0, node.dep)));
        }

        if (query_b < node.left_margin || query_a > node.right_margin) {
            if (should_profile_logging()) ++logging_profile_stats().no_overlap_prune_count;
            return;
        }

        if (query_a <= static_cast<int>(node.left_margin) &&
            query_b >= static_cast<int>(node.right_margin)) {
            candidate.push_back({node_idx, 4, 0, 0});
            profile_candidate(4, node.dep);
            return;
        }

        if (query_b < static_cast<int>(node.key)) {
            const unsigned int k = node_left_upper_bound(node, query_b);
            if (k > 0) {
                const unsigned int p = node_left_lower_bound(node, query_a);
                candidate.push_back(Node_log(node_idx, 1, k, p));
                profile_candidate(1, node.dep);
            }
            compute_candidates(query_a, query_b, node.left_child, candidate);
            return;
        }

        if (query_a > static_cast<int>(node.key)) {
            const unsigned int k = node_right_count_ge(node, query_a);
            if (k > 0) {
                const unsigned int p = node_right_count_ge(node, query_b);
                candidate.push_back(Node_log(node_idx, 2, k, p));
                profile_candidate(2, node.dep);
            }
            compute_candidates(query_a, query_b, node.right_child, candidate);
            return;
        }

        if (node.left_len > 0) {
            const unsigned int left_p = node_left_lower_bound(node, query_a);
            const unsigned int right_p = node_right_count_ge(node, query_b);
            candidate.push_back(Node_log(node_idx, 3, left_p, right_p));
            profile_candidate(3, node.dep);
        }
        compute_candidates(query_a, query_b, node.left_child, candidate);
        compute_candidates(query_a, query_b, node.right_child, candidate);
    }

public:
    IntervalTreeUniform() : node_count(0) {}
    virtual ~IntervalTreeUniform() = default;

    IntervalTreeUniform(const std::vector<Interval>& intervals) : node_count(0)
    {
        if (intervals.empty()) { root = -1; return; }

        this->intervals = intervals;
        N = static_cast<int>(intervals.size());

        std::vector<unsigned int> left_order(intervals.size());
        std::vector<unsigned int> right_order_desc(intervals.size());

        for (unsigned int i = 0; i < intervals.size(); ++i)
        {
            left_order[i] = i;
            right_order_desc[i] = i;
        }

        std::sort(left_order.begin(), left_order.end(), [this](unsigned int a, unsigned int b) {
            if (this->intervals[a].first != this->intervals[b].first) return this->intervals[a].first < this->intervals[b].first;
            return a < b;
        });
        std::sort(right_order_desc.begin(), right_order_desc.end(), [this](unsigned int a, unsigned int b) {
            if (this->intervals[a].second != this->intervals[b].second) return this->intervals[a].second > this->intervals[b].second;
            return a < b;
        });

        DFSorder_counter = 0;
        DFSorder_intervals.clear();
        DFSorder_intervals.reserve(intervals.size());

        nodes.reserve(intervals.size());
        left_ids_pool.clear();
        right_ids_pool.clear();
        left_ids_pool.reserve(intervals.size());
        right_ids_pool.reserve(intervals.size());

        root = build_tree_sorted(std::move(left_order), std::move(right_order_desc), 0);

        // The tree uses integer child indices rather than pointers, so shrinking is safe.
        // This makes get_byte_size() reflect actual node storage instead of the initial n reserve.
        nodes.shrink_to_fit();
        left_ids_pool.shrink_to_fit();
        right_ids_pool.shrink_to_fit();
        DFSorder_intervals.shrink_to_fit();

        candidates_cache.reserve(static_cast<size_t>(4.0 * std::max(1, dep_count)));
    }

protected:
    void configure_top_sampler(irs::sampling::TopSamplerMode mode)
    {
        top_sampler_mode = mode;
    }

public:

    inline uint32_t fast_rand_range(uint32_t range, std::mt19937& gen) { return (uint64_t(gen()) * range) >> 32; }

    void Independent_Range_Sampling(const std::pair<unsigned int, unsigned int> &query,
                                    unsigned int t,
                                    std::vector<unsigned int>& result_index)
    {
        tt_count++;
        result_index.clear();
        if (t == 0) return;
        irs::sampling::TopSamplerTimer total_timer(
            irs::sampling::TopSamplerProfiler::mutable_stats().total_sampling_time_ns);

        candidates_cache.clear();

        if (root != -1)
        {
            compute_candidates(static_cast<int>(query.first),
                               static_cast<int>(query.second),
                               root,
                               candidates_cache);
        }

        const std::vector<Node_log>& Candidates = candidates_cache;
        if (Candidates.empty()) return;

        if (result_index.capacity() < t) result_index.reserve(t);

        static thread_local Xoroshiro128Plus rng;

        auto sample_uniform_many = [&](const unsigned int* data,
                                       uint32_t len,
                                       uint32_t count) {
            if (count == 0 || data == nullptr || len == 0) return;
            const size_t old_size = result_index.size();
            result_index.resize(old_size + count);
            unsigned int* dst = result_index.data() + old_size;

            if (len == 1) {
                const unsigned int value = data[0];
                for (uint32_t i = 0; i < count; ++i) dst[i] = value;
                return;
            }

            if ((len & (len - 1)) == 0) {
                const uint32_t mask = len - 1;
                for (uint32_t i = 0; i < count; ++i) {
                    dst[i] = data[rng.next_u32() & mask];
                }
            } else {
                const uint32_t threshold = uint32_t(-len) % len;
                for (uint32_t i = 0; i < count; ++i) {
                    dst[i] = data[rng.bounded_u32_precomputed(len, threshold)];
                }
            }
        };

        auto sample_uniform_candidate = [&](const Node_log& cand, uint32_t count) {
            const Node& node = nodes[cand.node_index];
            const unsigned int* data_ptr = nullptr;
            unsigned int range_size = 0;

            switch (cand._case)
            {
                case 1:
                    data_ptr = left_ids_data(node);
                    range_size = cand.num1;
                    break;
                case 2:
                    data_ptr = right_ids_data(node);
                    range_size = cand.num1;
                    break;
                case 3:
                    data_ptr = left_ids_data(node);
                    range_size = node.left_len;
                    break;
                case 4:
                    data_ptr = DFSorder_intervals.data() + node.DFSorder_left;
                    range_size = node.DFSorder_right - node.DFSorder_left + 1;
                    break;
                default:
                    return;
            }

            sample_uniform_many(data_ptr, range_size, count);
        };

        const size_t m = Candidates.size();

        // Fast path: no top-level alias/counting is needed if there is only one component.
        if (m == 1) {
            sample_uniform_candidate(Candidates[0], t);
            irs::sampling::random_permute_samples(result_index, rng);
            return;
        }

        static thread_local std::vector<double> weights;
        if (weights.capacity() < m) weights.reserve(static_cast<size_t>(m * 1.5) + 1);
        weights.resize(m);

        for (unsigned int i = 0; i < m; ++i)
        {
                const auto& cand = Candidates[i];
                const auto& node = nodes[cand.node_index];
                switch (cand._case)
                {
                    case 4: weights[i] = node.DFSorder_right - node.DFSorder_left + 1; break;
                case 3: weights[i] = node.left_len; break;
                case 1: weights[i] = cand.num1; break;
                case 2: weights[i] = cand.num1; break;
                default: weights[i] = 0; break;
            }
        }

        static thread_local WalkerAlias toplevel_alias;

        static thread_local std::vector<uint32_t> candidate_counts;
        static thread_local std::vector<uint32_t> active_candidates;

        if (candidate_counts.size() < m) candidate_counts.resize(m, 0);
        active_candidates.clear();

        if (irs::sampling::should_use_multinomial_counts(top_sampler_mode, t, weights)) {
            irs::sampling::generate_multinomial_counts(weights, t, rng, candidate_counts, active_candidates);
        } else {
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_build_time_ns);
                toplevel_alias.rebuild(weights);
            }
            {
                irs::sampling::TopSamplerTimer timer(
                    irs::sampling::TopSamplerProfiler::mutable_stats().top_alias_draw_time_ns);
                toplevel_alias.sample_many(t, rng, [&](int idx) {
                    if (candidate_counts[idx]++ == 0) active_candidates.push_back(static_cast<uint32_t>(idx));
                });
            }
            irs::sampling::record_alias_top_sampler_query(weights,
                                                          static_cast<uint32_t>(active_candidates.size()));
        }

	        {
	            irs::sampling::TopSamplerTimer local_timer(
	                irs::sampling::TopSamplerProfiler::mutable_stats().local_sampling_time_ns);
	            for (uint32_t idx : active_candidates)
	            {
                uint32_t count = candidate_counts[idx];
                candidate_counts[idx] = 0;
                sample_uniform_candidate(Candidates[idx], count);
	            }
	        }
            irs::sampling::random_permute_samples(result_index, rng);
	    }

	    std::vector<unsigned int> Independent_Range_Sampling(const std::pair<unsigned int, unsigned int> &query, unsigned int t)
	    {
	        std::vector<unsigned int> result_index;
	        Independent_Range_Sampling(query, t, result_index);
        return result_index;
    }


    size_t size() const { return intervals.size(); }
    bool empty() const { return intervals.empty(); }

    std::size_t logging_only(
    const std::pair<unsigned int, unsigned int>& query,
    std::uint64_t* signature = nullptr)
    {
        candidates_cache.clear();

        if (root != -1)
        {
            compute_candidates(
                static_cast<int>(query.first),
                static_cast<int>(query.second),
                root,
                candidates_cache
            );
        }

        if (signature != nullptr) {
            std::uint64_t local =
                static_cast<std::uint64_t>(candidates_cache.size());

            for (const auto& c : candidates_cache) {
                local ^= (static_cast<std::uint64_t>(
                            static_cast<unsigned int>(c.node_index)) << 32)
                    ^ (static_cast<std::uint64_t>(c._case) << 24)
                    ^ (static_cast<std::uint64_t>(c.num1) << 12)
                    ^ static_cast<std::uint64_t>(c.num2);

                local = (local ^ (local >> 30)) * 0xbf58476d1ce4e5b9ULL;
                local = (local ^ (local >> 27)) * 0x94d049bb133111ebULL;
                local = local ^ (local >> 31);
            }

            *signature ^= local;
        }

        return candidates_cache.size();
    }

    size_t get_byte_size() const
    {
        size_t bytes = sizeof(*this);
        bytes += DFSorder_intervals.capacity() * sizeof(unsigned int);
        bytes += left_ids_pool.capacity() * sizeof(unsigned int);
        bytes += right_ids_pool.capacity() * sizeof(unsigned int);
        // Index-only memory accounting: do not count the raw interval copy.
        // Global input intervals are excluded because they are shared benchmark data.
        // bytes += intervals.capacity() * sizeof(Interval);
        bytes += candidates_cache.capacity() * sizeof(Node_log);
        bytes += nodes.capacity() * sizeof(Node);
        return bytes;
    }
};

class IntervalTreeUniformMultinomial : public IntervalTreeUniform
{
public:
    IntervalTreeUniformMultinomial() {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    explicit IntervalTreeUniformMultinomial(const std::vector<Interval>& intervals)
        : IntervalTreeUniform(intervals) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_INTERVAL_TREE_UNIFORM_IMPL_HPP
