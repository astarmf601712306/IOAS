#ifndef IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_HYBRID_BLOCK_IMPL_HPP
#define IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_HYBRID_BLOCK_IMPL_HPP

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../common/types.hpp"
#include "../../sampling/detail/block_weighted_range_sampler_impl.hpp"
#include "../../sampling/detail/sampler_impl.hpp"
#include "../../sampling/detail/top_sampler_impl.hpp"

namespace irs::indexes {

namespace detail {

enum class AffineHybridFullComponent : uint8_t {
    Static,
    Length
};

struct AffineHybridFullCandidate {
    int node_idx = -1;
    AffineHybridFullComponent component = AffineHybridFullComponent::Static;
};

struct AffineHybridBlockNode {
    int median = 0;
    int left_child = -1;
    int right_child = -1;

    int subtree_min_left = std::numeric_limits<int>::max();
    int subtree_max_right = std::numeric_limits<int>::min();
    double subtree_static_weight = 0.0;
    double subtree_length_weight = 0.0;

    std::vector<std::pair<int, unsigned int>> left_sorted;
    std::vector<std::pair<int, unsigned int>> right_sorted_desc;

    std::vector<unsigned int> subtree_ids;
    std::unique_ptr<BlockWeightedRangeSamplerAdapter> subtree_static_sampler;
    std::unique_ptr<BlockWeightedRangeSamplerAdapter> subtree_length_sampler;
};

} // namespace detail

// Exact affine ablation implementation:
//   full-cover subtrees are sampled by two block samplers, one for alpha(I) and
//   one for beta(I) * |I|;
//   partial-cover parts are materialized and sampled by a query-time alias over
//       alpha(I) + beta(I) * |I cap q|.
class IntervalTreeAffineHybridBlock {
public:
    struct AblationProfileStats {
        uint64_t partial_candidates;
        uint64_t materialized_intervals;
        uint64_t materialization_time_ns;
        uint64_t weight_evaluation_time_ns;
        uint64_t temporary_alias_time_ns;
    };

private:
    std::vector<Interval> intervals_;
    std::vector<double> alpha_weights_;
    std::vector<double> beta_weights_;
    std::vector<detail::AffineHybridBlockNode> nodes_;

    mutable std::vector<detail::AffineHybridFullCandidate> full_candidates_;
    mutable std::vector<double> top_weights_;
    mutable std::vector<unsigned int> partial_ids_;
    mutable std::vector<double> partial_weights_;
    mutable std::vector<uint32_t> top_counts_;
    mutable std::vector<uint32_t> top_active_;
    mutable WalkerAlias top_alias_;
    mutable WalkerAlias partial_alias_;
    mutable Xoroshiro128Plus rng_;
    irs::sampling::TopSamplerMode top_sampler_mode_ = irs::sampling::TopSamplerMode::Alias;

    static inline bool profile_ablation_enabled_ = false;
    static inline AblationProfileStats profile_stats_{};

    static uint64_t elapsed_ns(std::chrono::high_resolution_clock::time_point begin,
                               std::chrono::high_resolution_clock::time_point end) {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
    }

    static double positive_weight(double w) {
        return (w > 0.0) ? w : 0.0;
    }

    static double relevance_weight(const Interval& interval,
                                   const std::pair<unsigned int, unsigned int>& query) {
        // Keep the same continuous length convention as IntervalTreeRelevance.
        const int l = std::max(interval.first, static_cast<int>(query.first));
        const int r = std::min(interval.second, static_cast<int>(query.second));
        return (r > l) ? static_cast<double>(r - l) : 0.0;
    }

    bool subtree_disjoint(const detail::AffineHybridBlockNode& node,
                          const std::pair<unsigned int, unsigned int>& query) const {
        return node.subtree_max_right < static_cast<int>(query.first) ||
               node.subtree_min_left > static_cast<int>(query.second);
    }

    bool subtree_fully_covered(const detail::AffineHybridBlockNode& node,
                               const std::pair<unsigned int, unsigned int>& query) const {
        return static_cast<int>(query.first) <= node.subtree_min_left &&
               node.subtree_max_right <= static_cast<int>(query.second);
    }

    int build_node(const std::vector<unsigned int>& ids) {
        const int node_idx = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        auto& node = nodes_.back();

        std::vector<int> endpoints;
        endpoints.reserve(ids.size() * 2);
        for (unsigned int id : ids) {
            const auto& in = intervals_[id];
            endpoints.push_back(in.first);
            endpoints.push_back(in.second);
            node.subtree_min_left = std::min(node.subtree_min_left, in.first);
            node.subtree_max_right = std::max(node.subtree_max_right, in.second);
        }
        std::sort(endpoints.begin(), endpoints.end());
        node.median = endpoints[ids.size()];

        std::vector<unsigned int> left_ids;
        std::vector<unsigned int> right_ids;
        left_ids.reserve(ids.size() / 2);
        right_ids.reserve(ids.size() / 2);
        node.subtree_ids.reserve(ids.size());

        std::vector<double> static_subtree_weights;
        std::vector<double> length_subtree_weights;
        static_subtree_weights.reserve(ids.size());
        length_subtree_weights.reserve(ids.size());

        for (unsigned int id : ids) {
            const auto& in = intervals_[id];
            if (in.second < node.median) {
                left_ids.push_back(id);
            } else if (in.first > node.median) {
                right_ids.push_back(id);
            } else {
                node.left_sorted.emplace_back(in.first, id);
                node.right_sorted_desc.emplace_back(in.second, id);
            }

            const double w_static = positive_weight(alpha_weights_[id]);
            const double len = (in.second > in.first)
                ? static_cast<double>(in.second - in.first)
                : 0.0;
            const double w_length = positive_weight(beta_weights_[id]) * len;
            node.subtree_ids.push_back(id);
            static_subtree_weights.push_back(w_static);
            length_subtree_weights.push_back(w_length);
            node.subtree_static_weight += w_static;
            node.subtree_length_weight += w_length;
        }

        std::sort(node.left_sorted.begin(), node.left_sorted.end(),
                  [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first < b.first;
                      return a.second < b.second;
                  });
        std::sort(node.right_sorted_desc.begin(), node.right_sorted_desc.end(),
                  [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                  });

        const BlockWeightedRangeSamplerOptions block_options{};
        if (node.subtree_static_weight > 0.0) {
            node.subtree_static_sampler =
                std::make_unique<BlockWeightedRangeSamplerAdapter>(static_subtree_weights, block_options);
            node.subtree_static_sampler->switch_range_half_open(0, static_cast<uint32_t>(node.subtree_ids.size()));
        }
        if (node.subtree_length_weight > 0.0) {
            node.subtree_length_sampler =
                std::make_unique<BlockWeightedRangeSamplerAdapter>(length_subtree_weights, block_options);
            node.subtree_length_sampler->switch_range_half_open(0, static_cast<uint32_t>(node.subtree_ids.size()));
        }

        if (!left_ids.empty()) {
            const int child = build_node(left_ids);
            nodes_[node_idx].left_child = child;
        }
        if (!right_ids.empty()) {
            const int child = build_node(right_ids);
            nodes_[node_idx].right_child = child;
        }

        return node_idx;
    }

    void add_partial(unsigned int id,
                     const std::pair<unsigned int, unsigned int>& query) const {
        const auto begin = std::chrono::high_resolution_clock::now();
        const double w = positive_weight(alpha_weights_[id]) +
                         positive_weight(beta_weights_[id]) *
                             relevance_weight(intervals_[id], query);
        if (profile_ablation_enabled_) {
            profile_stats_.weight_evaluation_time_ns +=
                elapsed_ns(begin, std::chrono::high_resolution_clock::now());
        }
        if (w <= 0.0) return;
        partial_ids_.push_back(id);
        partial_weights_.push_back(w);
    }

    void collect_query(int node_idx,
                       const std::pair<unsigned int, unsigned int>& query) const {
        if (node_idx < 0) return;
        const auto& node = nodes_[node_idx];
        if (subtree_disjoint(node, query)) return;

        if (subtree_fully_covered(node, query)) {
            if (node.subtree_static_weight > 0.0) {
                full_candidates_.push_back({node_idx, detail::AffineHybridFullComponent::Static});
                top_weights_.push_back(node.subtree_static_weight);
            }
            if (node.subtree_length_weight > 0.0) {
                full_candidates_.push_back({node_idx, detail::AffineHybridFullComponent::Length});
                top_weights_.push_back(node.subtree_length_weight);
            }
            return;
        }

        if (static_cast<int>(query.second) < node.median) {
            for (const auto& item : node.left_sorted) {
                if (item.first <= static_cast<int>(query.second)) {
                    add_partial(item.second, query);
                } else {
                    break;
                }
            }
            collect_query(node.left_child, query);
        } else if (static_cast<int>(query.first) > node.median) {
            for (const auto& item : node.right_sorted_desc) {
                if (item.first >= static_cast<int>(query.first)) {
                    add_partial(item.second, query);
                } else {
                    break;
                }
            }
            collect_query(node.right_child, query);
        } else {
            for (const auto& item : node.left_sorted) {
                add_partial(item.second, query);
            }
            collect_query(node.left_child, query);
            collect_query(node.right_child, query);
        }
    }

    void prepare_query(const std::pair<unsigned int, unsigned int>& query) const {
        full_candidates_.clear();
        top_weights_.clear();
        partial_ids_.clear();
        partial_weights_.clear();

        if (query.first > query.second || nodes_.empty()) return;
        const auto materialize_begin = std::chrono::high_resolution_clock::now();
        collect_query(0, query);
        if (profile_ablation_enabled_) {
            profile_stats_.materialization_time_ns +=
                elapsed_ns(materialize_begin, std::chrono::high_resolution_clock::now());
            if (!partial_ids_.empty()) ++profile_stats_.partial_candidates;
            profile_stats_.materialized_intervals += partial_ids_.size();
        }

        double partial_total = 0.0;
        for (double w : partial_weights_) partial_total += w;
        if (partial_total > 0.0) {
            top_weights_.push_back(partial_total);
        }
    }

    bool has_partial_candidate() const {
        return !partial_weights_.empty();
    }

    unsigned int sample_full_candidate(const detail::AffineHybridFullCandidate& cand) const {
        const auto& node = nodes_[cand.node_idx];
        const BlockWeightedRangeSamplerAdapter* sampler =
            (cand.component == detail::AffineHybridFullComponent::Static)
                ? node.subtree_static_sampler.get()
                : node.subtree_length_sampler.get();
        const uint32_t local = sampler->sample_active(rng_);
        return node.subtree_ids[static_cast<std::size_t>(local)];
    }

    template <class Emit>
    void sample_full_candidate_many(const detail::AffineHybridFullCandidate& cand,
                                    unsigned int count,
                                    Emit&& emit) const {
        const auto& node = nodes_[cand.node_idx];
        const BlockWeightedRangeSamplerAdapter* sampler =
            (cand.component == detail::AffineHybridFullComponent::Static)
                ? node.subtree_static_sampler.get()
                : node.subtree_length_sampler.get();
        sampler->sample_active_batch(count, rng_, [&](uint32_t local) {
            emit(node.subtree_ids[static_cast<std::size_t>(local)]);
        });
    }

    unsigned int sample_partial() const {
        const int local = partial_alias_.sample(rng_);
        return partial_ids_[static_cast<std::size_t>(local)];
    }

public:
    static void reset_ablation_profile() {
        profile_stats_ = AblationProfileStats{};
    }

    static void set_ablation_profile_enabled(bool enabled) {
        profile_ablation_enabled_ = enabled;
    }

    static AblationProfileStats get_ablation_profile_stats() {
        return profile_stats_;
    }

    void configure_top_sampler(irs::sampling::TopSamplerMode mode) {
        top_sampler_mode_ = mode;
    }

    IntervalTreeAffineHybridBlock(const std::vector<Interval>& intervals,
                                  const std::vector<double>& alpha,
                                  const std::vector<double>& beta)
        : intervals_(intervals),
          alpha_weights_(alpha),
          beta_weights_(beta),
          rng_(0x4146465f4859424cULL) {
        if (alpha_weights_.size() != intervals_.size() ||
            beta_weights_.size() != intervals_.size()) {
            throw std::runtime_error("IntervalTreeAffineHybridBlock weight count does not match interval count");
        }

        for (std::size_t i = 0; i < intervals_.size(); ++i) {
            if (intervals_[i].first > intervals_[i].second) {
                throw std::runtime_error("IntervalTreeAffineHybridBlock received interval with left > right");
            }
        }

        if (!intervals_.empty()) {
            nodes_.reserve(intervals_.size());
            std::vector<unsigned int> ids(intervals_.size());
            for (unsigned int i = 0; i < ids.size(); ++i) ids[i] = i;
            build_node(ids);
            nodes_.shrink_to_fit();
        }
    }

    void Affine_Relevance_Independent_Range_Sampling(const std::pair<unsigned int, unsigned int>& query,
                                                     unsigned int t,
                                                     std::vector<unsigned int>& out) const {
        out.clear();
        if (t == 0) return;

        prepare_query(query);
        const bool partial_candidate = has_partial_candidate();
        if (top_weights_.empty()) return;
        if (partial_candidate) {
            const auto alias_begin = std::chrono::high_resolution_clock::now();
            partial_alias_.rebuild(partial_weights_);
            if (profile_ablation_enabled_) {
                profile_stats_.temporary_alias_time_ns +=
                    elapsed_ns(alias_begin, std::chrono::high_resolution_clock::now());
            }
        }

        out.reserve(t);

        if (irs::sampling::should_use_multinomial_counts(top_sampler_mode_, t, top_weights_)) {
            irs::sampling::generate_multinomial_counts(top_weights_, t, rng_, top_counts_, top_active_);
            for (uint32_t idx_u32 : top_active_) {
                const std::size_t idx = static_cast<std::size_t>(idx_u32);
                const uint32_t count = top_counts_[idx];
                if (count == 0) continue;
                if (partial_candidate && idx == full_candidates_.size()) {
                    partial_alias_.sample_many(count, rng_, [&](int local) {
                        out.push_back(partial_ids_[static_cast<std::size_t>(local)]);
                    });
                } else {
                    sample_full_candidate_many(full_candidates_[idx], count, [&](unsigned int id) {
                        out.push_back(id);
                    });
                }
            }
            irs::sampling::random_permute_samples(out, rng_);
            return;
        }

        if (top_weights_.size() == 1) {
            if (partial_candidate && full_candidates_.empty()) {
                partial_alias_.sample_many(t, rng_, [&](int local) {
                    out.push_back(partial_ids_[static_cast<std::size_t>(local)]);
                });
                irs::sampling::random_permute_samples(out, rng_);
                return;
            }

            sample_full_candidate_many(full_candidates_[0], t, [&](unsigned int id) {
                out.push_back(id);
            });
            irs::sampling::random_permute_samples(out, rng_);
            return;
        }

        top_alias_.rebuild(top_weights_);
        top_alias_.sample_many(t, rng_, [&](int candidate_idx) {
            const std::size_t idx = static_cast<std::size_t>(candidate_idx);
            if (partial_candidate && idx == full_candidates_.size()) {
                out.push_back(sample_partial());
            } else {
                out.push_back(sample_full_candidate(full_candidates_[idx]));
            }
        });
        irs::sampling::random_permute_samples(out, rng_);
    }

    std::size_t logging_only(const std::pair<unsigned int, unsigned int>& query,
                             std::uint64_t* signature = nullptr) const {
        prepare_query(query);
        const bool partial_candidate = has_partial_candidate();
        if (partial_candidate) {
            partial_alias_.rebuild(partial_weights_);
        }
        std::size_t top_alias_size = 0;
        if (top_sampler_mode_ == irs::sampling::TopSamplerMode::Alias && top_weights_.size() > 1) {
            top_alias_.rebuild(top_weights_);
            top_alias_size = top_alias_.size();
        }
        if (signature != nullptr) {
            std::uint64_t sig = static_cast<std::uint64_t>(full_candidates_.size()) ^
                                (static_cast<std::uint64_t>(partial_ids_.size()) << 32) ^
                                (static_cast<std::uint64_t>(top_alias_size) << 48);
            for (const auto& cand : full_candidates_) {
                sig ^= static_cast<std::uint64_t>(cand.node_idx) +
                       (static_cast<std::uint64_t>(cand.component == detail::AffineHybridFullComponent::Length) << 48) +
                       0x9e3779b97f4a7c15ULL +
                       (sig << 6) + (sig >> 2);
            }
            // Keep materialization timing focused on the report-all work.  A
            // full checksum over every partial id can dominate this ablation's
            // logging measurement for large answers.
            if (!partial_ids_.empty()) {
                sig ^= static_cast<std::uint64_t>(partial_ids_.front()) +
                       0xbf58476d1ce4e5b9ULL + (sig << 6) + (sig >> 2);
                sig ^= static_cast<std::uint64_t>(partial_ids_.back()) +
                       0x94d049bb133111ebULL + (sig << 6) + (sig >> 2);
            }
            *signature ^= sig;
        }
        return full_candidates_.size() + partial_ids_.size();
    }

    std::size_t get_byte_size() const {
        std::size_t bytes = sizeof(*this);
        bytes += intervals_.capacity() * sizeof(Interval);
        bytes += alpha_weights_.capacity() * sizeof(double);
        bytes += beta_weights_.capacity() * sizeof(double);
        bytes += nodes_.capacity() * sizeof(detail::AffineHybridBlockNode);
        for (const auto& node : nodes_) {
            bytes += node.left_sorted.capacity() * sizeof(std::pair<int, unsigned int>);
            bytes += node.right_sorted_desc.capacity() * sizeof(std::pair<int, unsigned int>);
            bytes += node.subtree_ids.capacity() * sizeof(unsigned int);
            if (node.subtree_static_sampler) {
                bytes += node.subtree_static_sampler->get_byte_size();
            }
            if (node.subtree_length_sampler) {
                bytes += node.subtree_length_sampler->get_byte_size();
            }
        }
        bytes += full_candidates_.capacity() * sizeof(detail::AffineHybridFullCandidate);
        bytes += top_weights_.capacity() * sizeof(double);
        bytes += partial_ids_.capacity() * sizeof(unsigned int);
        bytes += partial_weights_.capacity() * sizeof(double);
        bytes += top_counts_.capacity() * sizeof(uint32_t);
        bytes += top_active_.capacity() * sizeof(uint32_t);
        bytes += top_alias_.get_byte_size() - sizeof(WalkerAlias);
        bytes += partial_alias_.get_byte_size() - sizeof(WalkerAlias);
        return bytes;
    }
};

class IntervalTreeAffineHybridBlockMultinomial : public IntervalTreeAffineHybridBlock {
public:
    IntervalTreeAffineHybridBlockMultinomial(const std::vector<Interval>& intervals,
                                             const std::vector<double>& alpha,
                                             const std::vector<double>& beta)
        : IntervalTreeAffineHybridBlock(intervals, alpha, beta) {
        configure_top_sampler(irs::sampling::TopSamplerMode::MultinomialCounts);
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Affine_Relevance_Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_INTERVAL_TREE_AFFINE_HYBRID_BLOCK_IMPL_HPP
