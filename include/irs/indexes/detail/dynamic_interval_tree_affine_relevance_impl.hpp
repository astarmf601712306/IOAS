#ifndef IRS_INDEXES_DETAIL_DYNAMIC_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP
#define IRS_INDEXES_DETAIL_DYNAMIC_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP

#include <algorithm>
#include <cassert>
#if defined(IOAS_REBUILD_PROFILE) || defined(IOAS_DYNAMIC_PROFILE)
#include <chrono>
#endif
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dynamic_bucket_avl.hpp"
#include "dynamic_brute_segment_vector.hpp"
#include "dynamic_dfs_weighted_sequence.hpp"
#include "dynamic_endpoint_avl.hpp"
#include "../../sampling/detail/sampler_impl.hpp"
#include "../../sampling/detail/top_sampler_impl.hpp"

namespace irs::indexes {

template <bool Enabled>
struct DynamicDfsOuterFields {};

template <>
struct DynamicDfsOuterFields<true> {
    using DfsNodeHandle = detail::DynamicDfsWeightedSequence::NodeHandle;
    DfsNodeHandle dfs_begin = nullptr;
    DfsNodeHandle dfs_end = nullptr;
};

template <bool Enabled>
struct DynamicDfsHandleFields {};

template <>
struct DynamicDfsHandleFields<true> {
    using DfsNodeHandle = detail::DynamicDfsWeightedSequence::NodeHandle;
    DfsNodeHandle dfs_entry = nullptr;
};

template <bool Enabled>
struct DynamicDfsState {
    std::size_t byte_size() const { return 0; }
};

template <>
struct DynamicDfsState<true> {
    detail::DynamicDfsWeightedSequence sequence;
    std::vector<detail::DynamicDfsWeightedSequence::BuildPayload> payloads;
    mutable std::vector<long double> target_scratch;

    std::size_t byte_size() const {
        return sequence.get_byte_size()
             + payloads.capacity() * sizeof(detail::DynamicDfsWeightedSequence::BuildPayload)
             + target_scratch.capacity() * sizeof(long double);
    }
};

template <bool EnableDfsCanonicalSampling = false,
          bool UseBruteSegmentBuckets = false>
class DynamicIntervalTreeAffineRelevanceImpl {
public:
    struct DynamicIntervalRecord {
        std::uint32_t id = 0;
        double left = 0.0;
        double right = 0.0;
        double alpha = 0.0;
        double beta = 0.0;
    };

    struct DynamicProfileSnapshot {
        std::uint64_t query_calls = 0;
        std::uint64_t requested_samples = 0;
        std::uint64_t candidate_count_total = 0;
        std::uint64_t positive_candidate_count_total = 0;
        std::uint64_t active_candidate_count_total = 0;
        std::uint64_t max_candidate_count = 0;
        std::uint64_t max_active_candidate_count = 0;
        std::uint64_t boundary_left_candidates = 0;
        std::uint64_t boundary_right_candidates = 0;
        std::uint64_t local_whole_candidates = 0;
        std::uint64_t canonical_subtree_candidates = 0;
        std::uint64_t alias_count_queries = 0;
        std::uint64_t multinomial_count_queries = 0;
        std::uint64_t alpha_component_samples = 0;
        std::uint64_t beta_component_samples = 0;
        std::uint64_t boundary_left_samples = 0;
        std::uint64_t boundary_right_samples = 0;
        std::uint64_t local_whole_samples = 0;
        std::uint64_t canonical_subtree_samples = 0;
        std::uint64_t discover_ns = 0;
        std::uint64_t weight_ns = 0;
        std::uint64_t top_sampler_ns = 0;
        std::uint64_t local_sampling_ns = 0;
        std::uint64_t alpha_sampling_ns = 0;
        std::uint64_t beta_sampling_ns = 0;
        std::uint64_t shuffle_ns = 0;
        std::uint64_t total_ns = 0;
    };

private:
    struct DynamicOuterNode;

    struct DynamicIntervalHandle : DynamicDfsHandleFields<EnableDfsCanonicalSampling> {
        DynamicOuterNode* owner = nullptr;
        double left = 0.0;
        double right = 0.0;
        double alpha = 0.0;
        double beta = 0.0;
    };

    struct CountingAllocationStats {
        std::size_t current_bytes = 0;
        std::size_t peak_bytes = 0;

        void add(std::size_t bytes) {
            current_bytes += bytes;
            peak_bytes = std::max(peak_bytes, current_bytes);
        }

        void sub(std::size_t bytes) {
            if (bytes > current_bytes) {
                current_bytes = 0;
            } else {
                current_bytes -= bytes;
            }
        }
    };

    template <typename T>
    struct CountingAllocator {
        using value_type = T;

        std::shared_ptr<CountingAllocationStats> stats;

        CountingAllocator() noexcept
            : stats(std::make_shared<CountingAllocationStats>()) {}

        explicit CountingAllocator(std::shared_ptr<CountingAllocationStats> s) noexcept
            : stats(std::move(s)) {}

        template <typename U>
        CountingAllocator(const CountingAllocator<U>& other) noexcept
            : stats(other.stats) {}

        T* allocate(std::size_t n) {
            const std::size_t bytes = n * sizeof(T);
            if (stats) stats->add(bytes);
            return std::allocator<T>{}.allocate(n);
        }

        void deallocate(T* p, std::size_t n) noexcept {
            const std::size_t bytes = n * sizeof(T);
            if (stats) stats->sub(bytes);
            std::allocator<T>{}.deallocate(p, n);
        }

        template <typename U>
        bool operator==(const CountingAllocator<U>& other) const noexcept {
            return stats == other.stats;
        }

        template <typename U>
        bool operator!=(const CountingAllocator<U>& other) const noexcept {
            return !(*this == other);
        }
    };

    using DirectoryValue = std::pair<const std::uint32_t, DynamicIntervalHandle>;
    using DirectoryAllocator = CountingAllocator<DirectoryValue>;
    using DirectoryMap = std::unordered_map<std::uint32_t,
                                            DynamicIntervalHandle,
                                            std::hash<std::uint32_t>,
                                            std::equal_to<std::uint32_t>,
                                            DirectoryAllocator>;

    using EndpointAvl = detail::DynamicEndpointAvl;
    using BucketAvl = std::conditional_t<UseBruteSegmentBuckets,
                                         detail::DynamicBruteSegmentVector,
                                         detail::DynamicBucketAvl>;
    using EndpointPayload = detail::DynamicEndpointPayload;
    using DfsSequence = detail::DynamicDfsWeightedSequence;
    using DfsPayload = DfsSequence::BuildPayload;
    using DfsDetachedSegment = DfsSequence::DetachedSegment;
    using DfsNodeHandle = DfsSequence::NodeHandle;

    struct DynamicOuterNode : DynamicDfsOuterFields<EnableDfsCanonicalSampling> {
        double center = 0.0;
        std::unique_ptr<DynamicOuterNode> left_child;
        std::unique_ptr<DynamicOuterNode> right_child;

        EndpointAvl left_endpoint;
        EndpointAvl right_endpoint;
        BucketAvl left_bucket;
        BucketAvl right_bucket;

        std::size_t local_count = 0;
        long double local_alpha_mass = 0.0L;
        long double local_beta_length_mass = 0.0L;

        std::size_t subtree_interval_count = 0;
        std::size_t subtree_physical_node_count = 1;
        long double subtree_alpha_mass = 0.0L;
        long double subtree_beta_length_mass = 0.0L;
        double subtree_min_left = std::numeric_limits<double>::infinity();
        double subtree_max_right = -std::numeric_limits<double>::infinity();

        explicit DynamicOuterNode(double c)
            : center(c), left_bucket(c), right_bucket(-c) {}
    };

    struct PreparedSideView {
        const EndpointAvl* endpoint = nullptr;
        const BucketAvl* bucket = nullptr;

        long double first_mass = 0.0L;
        double first_prefix_coordinate = 0.0;
        long double first_prefix_beta = 0.0L;

        long double middle_mass = 0.0L;
        double middle_begin_coordinate = 0.0;
        double middle_end_coordinate = 0.0;
        detail::DynamicPreparedBucketRange middle_range;

        long double last_mass = 0.0L;
        double last_prefix_coordinate = 0.0;
        long double last_prefix_beta = 0.0L;

        long double total_mass = 0.0L;

        template <typename RNG>
        std::uint32_t sample(RNG& rng) const {
            long double z = detail::draw_dynamic_mass_target(total_mass, rng);
            if (z < first_mass) {
                return endpoint->sample_prefix_beta_prepared(first_prefix_coordinate,
                                                             first_prefix_beta,
                                                             rng);
            }
            z -= first_mass;
            if (z < middle_mass) {
                const auto selection = bucket->sample_prepared_range(middle_range, rng);
                return endpoint->sample_prefix_beta_prepared(selection.coordinate,
                                                             selection.active_prefix_beta,
                                                             rng);
            }
            return endpoint->sample_prefix_beta_prepared(last_prefix_coordinate,
                                                         last_prefix_beta,
                                                         rng);
        }
    };

    enum class DynamicCandidateKind {
        BoundaryLeft,
        BoundaryRight,
        LocalWhole,
        CanonicalSubtree
    };

    struct DynamicCandidate {
        DynamicCandidateKind kind = DynamicCandidateKind::LocalWhole;
        const DynamicOuterNode* node = nullptr;
        PreparedSideView left_view;
        PreparedSideView right_view;
        long double alpha_mass = 0.0L;
        long double beta_mass = 0.0L;
        double alpha_prefix_coordinate = 0.0;

        long double total_mass() const {
            return alpha_mass + beta_mass;
        }
    };

    struct QueryScratch {
        std::vector<DynamicCandidate> candidates;
        std::vector<double> weights;
        std::vector<std::uint32_t> counts;
        std::vector<std::uint32_t> active;
        WalkerAlias top_alias;
    };

    struct RebuildWorkspace {
        std::vector<DynamicIntervalRecord> records;
        std::vector<const DynamicIntervalRecord*> left_a;
        std::vector<const DynamicIntervalRecord*> right_a;
        std::vector<const DynamicIntervalRecord*> left_b;
        std::vector<const DynamicIntervalRecord*> right_b;
        std::vector<EndpointPayload> left_payloads;
        std::vector<EndpointPayload> right_payloads;
        std::vector<detail::DynamicBucketPayload> left_bucket_payloads;
        std::vector<detail::DynamicBucketPayload> right_bucket_payloads;

        std::size_t byte_size() const {
            std::size_t bytes = 0;
            bytes += records.capacity() * sizeof(DynamicIntervalRecord);
            bytes += left_a.capacity() * sizeof(const DynamicIntervalRecord*);
            bytes += right_a.capacity() * sizeof(const DynamicIntervalRecord*);
            bytes += left_b.capacity() * sizeof(const DynamicIntervalRecord*);
            bytes += right_b.capacity() * sizeof(const DynamicIntervalRecord*);
            bytes += left_payloads.capacity() * sizeof(EndpointPayload);
            bytes += right_payloads.capacity() * sizeof(EndpointPayload);
            bytes += left_bucket_payloads.capacity() * sizeof(detail::DynamicBucketPayload);
            bytes += right_bucket_payloads.capacity() * sizeof(detail::DynamicBucketPayload);
            return bytes;
        }
    };

public:
    DynamicIntervalTreeAffineRelevanceImpl()
        : directory_alloc_stats_(std::make_shared<CountingAllocationStats>()),
          directory_(0,
                     std::hash<std::uint32_t>(),
                     std::equal_to<std::uint32_t>(),
                     DirectoryAllocator(directory_alloc_stats_)) {
        directory_.max_load_factor(0.7f);
    }

    explicit DynamicIntervalTreeAffineRelevanceImpl(const std::vector<DynamicIntervalRecord>& records)
        : DynamicIntervalTreeAffineRelevanceImpl() {
        bulk_load(records);
    }

    void bulk_load(const std::vector<DynamicIntervalRecord>& records) {
        root_.reset();
        directory_.clear();
        directory_.reserve(records.size());
        default_scratch_ = QueryScratch{};
        batch_scratch_ = QueryScratch{};
        profile_ = DynamicProfileSnapshot{};
        rebuild_workspace_ = RebuildWorkspace{};
        if constexpr (EnableDfsCanonicalSampling) {
            dfs_state_.sequence.clear();
            dfs_state_.payloads.clear();
            dfs_state_.target_scratch.clear();
        }
        rebuild_count_ = 0;
        rebuilt_interval_count_ = 0;
        pointer_fallback_count_ = 0;
        balance_rebuild_count_ = 0;
        density_rebuild_count_ = 0;
        max_rebuild_size_ = 0;
#ifdef IOAS_REBUILD_PROFILE
        rebuild_time_ns_ = 0;
#endif

        for (const auto& r : records) {
            if (!valid_record(r.left, r.right, r.alpha, r.beta) ||
                directory_.find(r.id) != directory_.end()) {
                throw std::invalid_argument("invalid or duplicate dynamic interval record");
            }
            directory_.emplace(r.id, make_handle(nullptr, r.left, r.right, r.alpha, r.beta));
        }
        root_ = build_subtree(records);
        dfs_rebuild_full_sequence();
#ifndef NDEBUG
        std::string error;
        if (!validate_invariants(&error)) {
            throw std::logic_error("bulk dynamic interval tree build violated invariants: " + error);
        }
#endif
    }

    bool insert(std::uint32_t id,
                double left,
                double right,
                double alpha,
                double beta) {
        if (!valid_record(left, right, alpha, beta)) return false;
        if (directory_.find(id) != directory_.end()) return false;

        DynamicIntervalRecord rec{id, left, right, alpha, beta};
        std::vector<std::unique_ptr<DynamicOuterNode>*> path;

        if (!root_) {
            root_ = make_leaf(rec);
            directory_[id] = make_handle(root_.get(), left, right, alpha, beta);
            dfs_rebuild_full_sequence();
            return true;
        }

        auto* link = &root_;
        while (*link) {
            path.push_back(link);
            DynamicOuterNode* node = link->get();
            if (right < node->center) {
                link = &node->left_child;
            } else if (node->center < left) {
                link = &node->right_child;
            } else {
                std::size_t dfs_insert_rank = 0;
                if constexpr (EnableDfsCanonicalSampling) {
                    dfs_insert_rank = dfs_local_begin_rank(node) + node->left_endpoint.rank_of_key(left, id);
                }
                insert_local_no_pull(node, rec);
                auto [dir_it, dir_inserted] = directory_.emplace(id, make_handle(node, left, right, alpha, beta));
                assert(dir_inserted);
                (void)dir_inserted;
                if constexpr (EnableDfsCanonicalSampling) {
                    auto dfs_node = dfs_state_.sequence.make_interval_node(
                        id, alpha, static_cast<double>(beta_length_mass(rec)), &dir_it->second.dfs_entry);
                    dfs_state_.sequence.insert_at_rank(dfs_insert_rank, std::move(dfs_node));
                }
                pull_path(path);
                rebuild_highest_violation(path);
                return true;
            }
        }

        *link = make_leaf(rec);
        auto [dir_it, dir_inserted] = directory_.emplace(id, make_handle(link->get(), left, right, alpha, beta));
        assert(dir_inserted);
        (void)dir_it;
        (void)dir_inserted;
        if constexpr (EnableDfsCanonicalSampling) {
            DynamicOuterNode* parent = path.empty() ? nullptr : path.back()->get();
            assert(parent != nullptr);
            const bool is_left_child = (link == &parent->left_child);
            auto segment = dfs_build_segment(link->get());
            dfs_state_.sequence.insert_segment_at_rank(
                dfs_child_insert_rank(parent, is_left_child), std::move(segment));
        }
        pull_path(path);
        rebuild_highest_violation(path);
        return true;
    }

    bool erase(std::uint32_t id) {
        auto it = directory_.find(id);
        if (it == directory_.end()) return false;

        const DynamicIntervalRecord rec{
            id, it->second.left, it->second.right, it->second.alpha, it->second.beta};
        DynamicOuterNode* owner = it->second.owner;

        std::vector<std::unique_ptr<DynamicOuterNode>*> path;
        if (!find_path_for_record(rec, owner, path)) {
            ++pointer_fallback_count_;
            path.clear();
            if (!find_path_by_pointer(&root_, owner, path)) return false;
        }

        auto* owner_link = path.back();
        DynamicOuterNode* node = owner_link->get();
        if (!node || !remove_local_no_pull(node, rec)) return false;
        if constexpr (EnableDfsCanonicalSampling) {
            dfs_state_.sequence.erase(it->second.dfs_entry);
            it->second.dfs_entry = nullptr;
        }
        directory_.erase(it);

        normalize_empty_node(owner_link);
        pull_path(path);
        rebuild_highest_violation(path);
        return true;
    }

    void Affine_Relevance_Independent_Range_Sampling(
        const std::pair<double, double>& query,
        unsigned int sample_size,
        std::vector<unsigned int>& output) const {
        output.clear();
        if (sample_size == 0 || !root_ || query.first > query.second) return;
        if (output.capacity() < sample_size) output.reserve(sample_size);

        QueryScratch& scratch = default_scratch_;
        auto& candidates = scratch.candidates;
        auto& weights = scratch.weights;
        auto& top_alias = scratch.top_alias;

        candidates.clear();
        discover_candidates(root_.get(), query.first, query.second, candidates);
        if (candidates.empty()) return;

        if (candidates.size() == 1) {
            for (unsigned int i = 0; i < sample_size; ++i) {
                output.push_back(sample_candidate(candidates[0], rng_));
            }
            return;
        }

        weights.resize(candidates.size());
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            weights[i] = static_cast<double>(candidates[i].total_mass());
        }
        top_alias.rebuild(weights);

        top_alias.sample_many(sample_size, rng_, [&](int idx) {
            output.push_back(sample_candidate(candidates[static_cast<std::size_t>(idx)], rng_));
        });
    }

    void Affine_Relevance_Independent_Range_Sampling_Batch_Shuffle(
        const std::pair<double, double>& query,
        unsigned int sample_size,
        std::vector<unsigned int>& output) const {
#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_total_begin = DynamicProfileClock::now();
        ++profile_.query_calls;
        profile_.requested_samples += sample_size;
#endif
        output.clear();
        if (sample_size == 0 || !root_ || query.first > query.second) return;
        output.reserve(sample_size);

        QueryScratch& scratch = batch_scratch_;
        auto& candidates = scratch.candidates;
        auto& weights = scratch.weights;
        auto& counts = scratch.counts;
        auto& active = scratch.active;
        auto& top_alias = scratch.top_alias;

        candidates.clear();
#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_discover_begin = DynamicProfileClock::now();
#endif
        discover_candidates(root_.get(), query.first, query.second, candidates);
#ifdef IOAS_DYNAMIC_PROFILE
        profile_.discover_ns += profile_elapsed_ns(profile_discover_begin);
        profile_.candidate_count_total += candidates.size();
        profile_.max_candidate_count = std::max<std::uint64_t>(profile_.max_candidate_count, candidates.size());
        for (const auto& cand : candidates) {
            switch (cand.kind) {
                case DynamicCandidateKind::BoundaryLeft: ++profile_.boundary_left_candidates; break;
                case DynamicCandidateKind::BoundaryRight: ++profile_.boundary_right_candidates; break;
                case DynamicCandidateKind::LocalWhole: ++profile_.local_whole_candidates; break;
                case DynamicCandidateKind::CanonicalSubtree: ++profile_.canonical_subtree_candidates; break;
            }
        }
#endif
        if (candidates.empty()) {
#ifdef IOAS_DYNAMIC_PROFILE
            profile_.total_ns += profile_elapsed_ns(profile_total_begin);
#endif
            return;
        }

#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_weight_begin = DynamicProfileClock::now();
#endif
        weights.assign(candidates.size(), 0.0);
        long double total_weight = 0.0L;
        std::uint32_t positive_count = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const long double w = candidates[i].total_mass();
            if (w > 0.0L) {
                weights[i] = static_cast<double>(w);
                total_weight += w;
                ++positive_count;
            }
        }
#ifdef IOAS_DYNAMIC_PROFILE
        profile_.weight_ns += profile_elapsed_ns(profile_weight_begin);
        profile_.positive_candidate_count_total += positive_count;
#endif
        if (!(total_weight > 0.0L) || positive_count == 0) {
#ifdef IOAS_DYNAMIC_PROFILE
            profile_.total_ns += profile_elapsed_ns(profile_total_begin);
#endif
            return;
        }

        counts.assign(candidates.size(), 0u);
        active.clear();
#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_top_begin = DynamicProfileClock::now();
#endif
        if (irs::sampling::should_use_multinomial_counts(
                irs::sampling::TopSamplerMode::MultinomialCounts,
                sample_size,
                positive_count)) {
#ifdef IOAS_DYNAMIC_PROFILE
            ++profile_.multinomial_count_queries;
#endif
            irs::sampling::generate_multinomial_counts(weights, sample_size, rng_, counts, active);
        } else {
#ifdef IOAS_DYNAMIC_PROFILE
            ++profile_.alias_count_queries;
#endif
            top_alias.rebuild(weights);
            top_alias.sample_many(sample_size, rng_, [&](int idx) {
                const auto pos = static_cast<std::uint32_t>(idx);
                if (counts[pos] == 0) active.push_back(pos);
                ++counts[pos];
            });
        }
#ifdef IOAS_DYNAMIC_PROFILE
        profile_.top_sampler_ns += profile_elapsed_ns(profile_top_begin);
        profile_.active_candidate_count_total += active.size();
        profile_.max_active_candidate_count = std::max<std::uint64_t>(profile_.max_active_candidate_count, active.size());
#endif

        auto emit_component_samples = [&](const DynamicCandidate& cand,
                                          std::uint32_t count,
                                          bool alpha_component) {
#ifdef IOAS_DYNAMIC_PROFILE
            const auto component_begin = DynamicProfileClock::now();
#endif
            if (cand.kind == DynamicCandidateKind::CanonicalSubtree) {
                if constexpr (EnableDfsCanonicalSampling) {
                    sample_canonical_subtree_dfs_component_batch(cand, count, alpha_component, rng_, output);
                } else {
                    sample_subtree_component_batch(cand.node, count, alpha_component, rng_, output);
                }
            } else {
                for (std::uint32_t i = 0; i < count; ++i) {
                    output.push_back(alpha_component
                        ? sample_candidate_alpha(cand, rng_)
                        : sample_candidate_beta(cand, rng_));
                }
            }
#ifdef IOAS_DYNAMIC_PROFILE
            const std::uint64_t elapsed = profile_elapsed_ns(component_begin);
            if (alpha_component) profile_.alpha_sampling_ns += elapsed;
            else profile_.beta_sampling_ns += elapsed;
#endif
        };

#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_local_begin = DynamicProfileClock::now();
#endif
        for (std::uint32_t idx : active) {
            const DynamicCandidate& cand = candidates[idx];
            const std::uint32_t count = counts[idx];
            if (count == 0) continue;
#ifdef IOAS_DYNAMIC_PROFILE
            switch (cand.kind) {
                case DynamicCandidateKind::BoundaryLeft: profile_.boundary_left_samples += count; break;
                case DynamicCandidateKind::BoundaryRight: profile_.boundary_right_samples += count; break;
                case DynamicCandidateKind::LocalWhole: profile_.local_whole_samples += count; break;
                case DynamicCandidateKind::CanonicalSubtree: profile_.canonical_subtree_samples += count; break;
            }
#endif
            if (!(cand.alpha_mass > 0.0L)) {
#ifdef IOAS_DYNAMIC_PROFILE
                profile_.beta_component_samples += count;
#endif
                emit_component_samples(cand, count, false);
                continue;
            }
            if (!(cand.beta_mass > 0.0L)) {
#ifdef IOAS_DYNAMIC_PROFILE
                profile_.alpha_component_samples += count;
#endif
                emit_component_samples(cand, count, true);
                continue;
            }

            const long double p_alpha = cand.alpha_mass / cand.total_mass();
            const std::uint32_t alpha_count = irs::sampling::draw_binomial(count, p_alpha, rng_);
            const std::uint32_t beta_count = count - alpha_count;
#ifdef IOAS_DYNAMIC_PROFILE
            profile_.alpha_component_samples += alpha_count;
            profile_.beta_component_samples += beta_count;
#endif
            emit_component_samples(cand, alpha_count, true);
            emit_component_samples(cand, beta_count, false);
        }
#ifdef IOAS_DYNAMIC_PROFILE
        profile_.local_sampling_ns += profile_elapsed_ns(profile_local_begin);
#endif

        assert(output.size() == sample_size);
#ifdef IOAS_DYNAMIC_PROFILE
        const auto profile_shuffle_begin = DynamicProfileClock::now();
#endif
        for (std::size_t i = output.size(); i > 1; --i) {
            const std::size_t j = static_cast<std::size_t>(
                rng_.bounded_u64(static_cast<std::uint64_t>(i)));
            std::swap(output[i - 1], output[j]);
        }
#ifdef IOAS_DYNAMIC_PROFILE
        profile_.shuffle_ns += profile_elapsed_ns(profile_shuffle_begin);
        profile_.total_ns += profile_elapsed_ns(profile_total_begin);
#endif
    }

    std::vector<unsigned int> Affine_Relevance_Independent_Range_Sampling(
        const std::pair<double, double>& query,
        unsigned int sample_size) const {
        std::vector<unsigned int> out;
        Affine_Relevance_Independent_Range_Sampling(query, sample_size, out);
        return out;
    }

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) const {
        Affine_Relevance_Independent_Range_Sampling_Batch_Shuffle(
            {static_cast<double>(query.first), static_cast<double>(query.second)},
            sample_size,
            output);
    }

    std::size_t size() const {
        return root_ ? root_->subtree_interval_count : 0;
    }

    bool empty() const {
        return size() == 0;
    }

    std::size_t Count_Overlaps(const std::pair<double, double>& query) const {
        if (!root_ || query.first > query.second) return 0;
        return count_overlaps(root_.get(), query.first, query.second);
    }

    std::size_t rebuild_count() const {
        return rebuild_count_;
    }

    std::size_t rebuilt_interval_count() const {
        return rebuilt_interval_count_;
    }

    std::size_t pointer_fallback_count() const {
        return pointer_fallback_count_;
    }

    std::size_t balance_rebuild_count() const {
        return balance_rebuild_count_;
    }

    std::size_t density_rebuild_count() const {
        return density_rebuild_count_;
    }

    std::size_t max_rebuild_size() const {
        return max_rebuild_size_;
    }

    std::uint64_t rebuild_time_ns() const {
#ifdef IOAS_REBUILD_PROFILE
        return rebuild_time_ns_;
#else
        return 0;
#endif
    }

    std::size_t outer_tree_height() const {
        return outer_height(root_.get());
    }

    std::size_t get_byte_size() const {
        return get_index_byte_size();
    }

    std::size_t get_index_byte_size() const {
        std::size_t bytes = sizeof(*this);
        bytes += directory_alloc_stats_ ? directory_alloc_stats_->current_bytes : 0;
        bytes += rebuild_workspace_.byte_size();
        bytes += dfs_state_.byte_size();
        bytes += byte_size(root_.get());
        return bytes;
    }

    std::size_t directory_current_allocated_bytes() const {
        return directory_alloc_stats_ ? directory_alloc_stats_->current_bytes : 0;
    }

    std::size_t directory_peak_allocated_bytes() const {
        return directory_alloc_stats_ ? directory_alloc_stats_->peak_bytes : 0;
    }

    void reset_sampling_seed(std::uint64_t seed) const {
        rng_ = Xoroshiro128Plus(seed);
    }

    void reset_dynamic_profile() const {
        profile_ = DynamicProfileSnapshot{};
    }

    DynamicProfileSnapshot dynamic_profile_snapshot() const {
        return profile_;
    }

    bool validate_invariants() const {
        std::string error;
        return validate_invariants(&error);
    }

    bool validate_invariants(std::string* error) const {
        std::size_t counted = 0;
        std::set<std::uint32_t> seen_ids;
        const bool ok = validate_node(root_.get(), nullptr, nullptr, counted, seen_ids, error);
        if (!ok) return false;
        if (counted != directory_.size()) {
            if (error) *error = "dynamic directory size mismatch";
            return false;
        }
        if (seen_ids.size() != directory_.size()) {
            if (error) *error = "dynamic active ID set size mismatch";
            return false;
        }
        for (const auto& kv : directory_) {
            const auto& h = kv.second;
            if (h.owner == nullptr) {
                if (error) *error = "dynamic directory null owner";
                return false;
            }
            if (seen_ids.find(kv.first) == seen_ids.end()) {
                if (error) *error = "dynamic directory ID missing from endpoint set";
                return false;
            }
            const EndpointPayload* payload = h.owner->left_endpoint.find(h.left, kv.first);
            if (payload == nullptr) {
                if (error) *error = "dynamic directory owner missing left endpoint";
                return false;
            }
            if (payload->right != h.right ||
                payload->alpha != h.alpha ||
                payload->beta != h.beta) {
                if (error) *error = "dynamic directory payload mismatch";
                return false;
            }
            if constexpr (EnableDfsCanonicalSampling) {
                if (h.dfs_entry == nullptr) {
                    if (error) *error = "dynamic DFS directory entry missing";
                    return false;
                }
            }
        }
        if constexpr (EnableDfsCanonicalSampling) {
            if (!validate_dfs_sequence(error)) return false;
        }
        return true;
    }

private:
    std::unique_ptr<DynamicOuterNode> root_;
    std::shared_ptr<CountingAllocationStats> directory_alloc_stats_;
    DirectoryMap directory_;
    mutable QueryScratch default_scratch_;
    mutable QueryScratch batch_scratch_;
    mutable DynamicProfileSnapshot profile_;
    RebuildWorkspace rebuild_workspace_;
    DynamicDfsState<EnableDfsCanonicalSampling> dfs_state_;
    mutable Xoroshiro128Plus rng_{0xD17A91C5ULL};
    std::size_t rebuild_count_ = 0;
    std::size_t rebuilt_interval_count_ = 0;
    std::size_t pointer_fallback_count_ = 0;
    std::size_t balance_rebuild_count_ = 0;
    std::size_t density_rebuild_count_ = 0;
    std::size_t max_rebuild_size_ = 0;
#ifdef IOAS_REBUILD_PROFILE
    std::uint64_t rebuild_time_ns_ = 0;
#endif

    static constexpr double kBalanceRho = 0.75;
    static constexpr std::size_t kDensityKappa = 3;

    enum class RebuildReason {
        None,
        Balance,
        Density
    };

    static DynamicIntervalHandle make_handle(DynamicOuterNode* owner,
                                             double left,
                                             double right,
                                             double alpha,
                                             double beta) {
        DynamicIntervalHandle h;
        h.owner = owner;
        h.left = left;
        h.right = right;
        h.alpha = alpha;
        h.beta = beta;
        return h;
    }

    void dfs_append_subtree_payloads(DynamicOuterNode* node, std::vector<DfsPayload>& out) {
        if constexpr (EnableDfsCanonicalSampling) {
            if (!node) return;
            out.push_back(DfsPayload{DfsSequence::NodeKind::BeginAnchor, 0, 0.0, 0.0, &node->dfs_begin});
            dfs_append_subtree_payloads(node->left_child.get(), out);
            node->left_endpoint.for_each_payload([&](const EndpointPayload& p) {
                auto it = directory_.find(p.id);
                assert(it != directory_.end());
                if (it != directory_.end()) {
                    out.push_back(DfsPayload{DfsSequence::NodeKind::Interval,
                                             p.id,
                                             p.alpha,
                                             p.beta_length,
                                             &it->second.dfs_entry});
                }
            });
            dfs_append_subtree_payloads(node->right_child.get(), out);
            out.push_back(DfsPayload{DfsSequence::NodeKind::EndAnchor, 0, 0.0, 0.0, &node->dfs_end});
        } else {
            (void)node;
            (void)out;
        }
    }

    DfsDetachedSegment dfs_build_segment(DynamicOuterNode* node) {
        DfsDetachedSegment segment;
        if constexpr (EnableDfsCanonicalSampling) {
            auto& payloads = dfs_state_.payloads;
            payloads.clear();
            dfs_append_subtree_payloads(node, payloads);
            segment = dfs_state_.sequence.bulk_build(payloads);
        } else {
            (void)node;
        }
        return segment;
    }

    void dfs_rebuild_full_sequence() {
        if constexpr (EnableDfsCanonicalSampling) {
            auto segment = dfs_build_segment(root_.get());
            dfs_state_.sequence.set_root(std::move(segment));
        }
    }

    std::size_t dfs_local_begin_rank(const DynamicOuterNode* node) const {
        if constexpr (EnableDfsCanonicalSampling) {
            assert(node != nullptr);
            if (node->left_child) {
                return dfs_state_.sequence.rank(node->left_child->dfs_end) + 1;
            }
            return dfs_state_.sequence.rank(node->dfs_begin) + 1;
        } else {
            (void)node;
            return 0;
        }
    }

    std::size_t dfs_child_insert_rank(const DynamicOuterNode* parent, bool left_child) const {
        if constexpr (EnableDfsCanonicalSampling) {
            assert(parent != nullptr);
            return left_child
                ? dfs_state_.sequence.rank(parent->dfs_begin) + 1
                : dfs_state_.sequence.rank(parent->dfs_end);
        } else {
            (void)parent;
            (void)left_child;
            return 0;
        }
    }

    static bool valid_record(double left, double right, double alpha, double beta) {
        return std::isfinite(left) && std::isfinite(right) &&
               std::isfinite(alpha) && std::isfinite(beta) &&
               left <= right && alpha >= 0.0 && beta >= 0.0;
    }

#ifdef IOAS_DYNAMIC_PROFILE
    using DynamicProfileClock = std::chrono::steady_clock;

    static std::uint64_t profile_elapsed_ns(DynamicProfileClock::time_point begin) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                DynamicProfileClock::now() - begin).count());
    }
#endif

    static long double beta_length_mass(const DynamicIntervalRecord& rec) {
        return static_cast<long double>(rec.beta) *
               std::max(0.0L, static_cast<long double>(rec.right) - static_cast<long double>(rec.left));
    }

    static bool nearly_equal(long double a, long double b) {
        const long double scale = std::max({1.0L, std::fabs(a), std::fabs(b)});
        return std::fabs(a - b) <= 1e-12L * scale;
    }

    static std::unique_ptr<DynamicOuterNode> make_node(double center) {
        return std::make_unique<DynamicOuterNode>(center);
    }

    std::unique_ptr<DynamicOuterNode> make_leaf(const DynamicIntervalRecord& rec) {
        const double center = 0.5 * rec.left + 0.5 * rec.right;
        auto node = make_node(center);
        insert_local_no_pull(node.get(), rec);
        pull(node.get());
        return node;
    }

    static EndpointPayload make_left_payload(const DynamicIntervalRecord& rec) {
        const double length = std::max(0.0, rec.right - rec.left);
        const double beta_len = rec.beta * length;

        EndpointPayload left_payload;
        left_payload.id = rec.id;
        left_payload.coordinate = rec.left;
        left_payload.right = rec.right;
        left_payload.alpha = rec.alpha;
        left_payload.beta = rec.beta;
        left_payload.beta_length = beta_len;
        return left_payload;
    }

    static EndpointPayload make_right_payload(const DynamicIntervalRecord& rec) {
        EndpointPayload right_payload = make_left_payload(rec);
        right_payload.coordinate = -rec.right;
        return right_payload;
    }

    void insert_local_no_pull(DynamicOuterNode* node, const DynamicIntervalRecord& rec) {
        assert(node != nullptr);
        assert(rec.left <= node->center && node->center <= rec.right);
        EndpointPayload left_payload = make_left_payload(rec);
        EndpointPayload right_payload = left_payload;
        right_payload.coordinate = -rec.right;

        assert(node->left_endpoint.find(rec.left, rec.id) == nullptr);
        assert(node->right_endpoint.find(-rec.right, rec.id) == nullptr);

        const bool left_inserted = node->left_endpoint.insert(left_payload);
        const bool right_inserted = node->right_endpoint.insert(right_payload);
        const bool left_bucket_ok = node->left_bucket.add_endpoint(rec.left, rec.beta);
        const bool right_bucket_ok = node->right_bucket.add_endpoint(-rec.right, rec.beta);
        assert(left_inserted);
        assert(right_inserted);
        assert(left_bucket_ok);
        assert(right_bucket_ok);
        (void)left_inserted;
        (void)right_inserted;
        (void)left_bucket_ok;
        (void)right_bucket_ok;
    }

    bool remove_local_no_pull(DynamicOuterNode* node, const DynamicIntervalRecord& rec) {
        if (!node) return false;
        const EndpointPayload* left_payload = node->left_endpoint.find(rec.left, rec.id);
        const EndpointPayload* right_payload = node->right_endpoint.find(-rec.right, rec.id);
        if (left_payload == nullptr || right_payload == nullptr) return false;
        assert(left_payload->right == rec.right);
        assert(right_payload->right == rec.right);

#ifndef NDEBUG
        if (rec.left < node->center) {
            const auto* p = node->left_bucket.find_payload(rec.left);
            assert(p != nullptr);
            assert(p->endpoint_count > 0);
        }
        if (-rec.right < -node->center) {
            const auto* p = node->right_bucket.find_payload(-rec.right);
            assert(p != nullptr);
            assert(p->endpoint_count > 0);
        }
#endif

        const bool left_erased = node->left_endpoint.erase(rec.left, rec.id);
        const bool right_erased = node->right_endpoint.erase(-rec.right, rec.id);
        const bool left_bucket_ok = node->left_bucket.remove_endpoint(rec.left, rec.beta);
        const bool right_bucket_ok = node->right_bucket.remove_endpoint(-rec.right, rec.beta);
        assert(left_erased);
        assert(right_erased);
        assert(left_bucket_ok);
        assert(right_bucket_ok);
        if (!left_erased || !right_erased || !left_bucket_ok || !right_bucket_ok) return false;
        return true;
    }

    static void pull(DynamicOuterNode* node) {
        if (!node) return;
        assert(node->left_endpoint.size() == node->right_endpoint.size());
        node->local_count = node->left_endpoint.size();
        node->local_alpha_mass = node->left_endpoint.total_alpha();
        node->local_beta_length_mass = node->left_endpoint.total_beta_length();
        assert(node->left_endpoint.size() == node->local_count);

        node->subtree_interval_count = node->local_count;
        node->subtree_physical_node_count = 1;
        node->subtree_alpha_mass = node->local_alpha_mass;
        node->subtree_beta_length_mass = node->local_beta_length_mass;

        node->subtree_min_left = std::numeric_limits<double>::infinity();
        node->subtree_max_right = -std::numeric_limits<double>::infinity();
        if (node->local_count > 0) {
            node->subtree_min_left = node->left_endpoint.min_coordinate();
            node->subtree_max_right = -node->right_endpoint.min_coordinate();
        }

        auto absorb = [&](const std::unique_ptr<DynamicOuterNode>& child) {
            if (!child) return;
            node->subtree_interval_count += child->subtree_interval_count;
            node->subtree_physical_node_count += child->subtree_physical_node_count;
            node->subtree_alpha_mass += child->subtree_alpha_mass;
            node->subtree_beta_length_mass += child->subtree_beta_length_mass;
            node->subtree_min_left = std::min(node->subtree_min_left, child->subtree_min_left);
            node->subtree_max_right = std::max(node->subtree_max_right, child->subtree_max_right);
        };
        absorb(node->left_child);
        absorb(node->right_child);
    }

    static void pull_path(const std::vector<std::unique_ptr<DynamicOuterNode>*>& path) {
        for (auto it = path.rbegin(); it != path.rend(); ++it) {
            if (**it) pull((*it)->get());
        }
    }

    bool find_path_for_record(const DynamicIntervalRecord& rec,
                              const DynamicOuterNode* expected,
                              std::vector<std::unique_ptr<DynamicOuterNode>*>& path) {
        auto* link = &root_;
        while (*link) {
            path.push_back(link);
            DynamicOuterNode* node = link->get();
            if (node == expected) return true;
            if (rec.right < node->center) {
                link = &node->left_child;
            } else if (node->center < rec.left) {
                link = &node->right_child;
            } else {
                return false;
            }
        }
        path.clear();
        return false;
    }

    static bool find_path_by_pointer(std::unique_ptr<DynamicOuterNode>* link,
                                     const DynamicOuterNode* target,
                                     std::vector<std::unique_ptr<DynamicOuterNode>*>& path) {
        if (!link || !*link) return false;
        path.push_back(link);
        if (link->get() == target) return true;
        if (find_path_by_pointer(&(*link)->left_child, target, path)) return true;
        if (find_path_by_pointer(&(*link)->right_child, target, path)) return true;
        path.pop_back();
        return false;
    }

    void normalize_empty_node(std::unique_ptr<DynamicOuterNode>* link) {
        if (!link || !*link) return;
        DynamicOuterNode* node = link->get();
        const bool local_empty = node->left_endpoint.empty();
        assert(local_empty == node->right_endpoint.empty());
        if (!local_empty) return;
        if (!node->left_child && !node->right_child) {
            if constexpr (EnableDfsCanonicalSampling) {
                dfs_state_.sequence.replace_closed_segment(node->dfs_begin, node->dfs_end, DfsDetachedSegment{});
            }
            link->reset();
        } else if (node->left_child && !node->right_child) {
            if constexpr (EnableDfsCanonicalSampling) {
                dfs_state_.sequence.erase(node->dfs_begin);
                dfs_state_.sequence.erase(node->dfs_end);
            }
            *link = std::move(node->left_child);
        } else if (!node->left_child && node->right_child) {
            if constexpr (EnableDfsCanonicalSampling) {
                dfs_state_.sequence.erase(node->dfs_begin);
                dfs_state_.sequence.erase(node->dfs_end);
            }
            *link = std::move(node->right_child);
        }
    }

    RebuildReason violation_reason(const DynamicOuterNode* node) const {
        if (!node) return RebuildReason::None;
        const std::size_t n = node->subtree_interval_count;
        const std::size_t left_n = node->left_child ? node->left_child->subtree_interval_count : 0;
        const std::size_t right_n = node->right_child ? node->right_child->subtree_interval_count : 0;
        if (n > 0) {
            if (static_cast<long double>(left_n) > kBalanceRho * static_cast<long double>(n)) return RebuildReason::Balance;
            if (static_cast<long double>(right_n) > kBalanceRho * static_cast<long double>(n)) return RebuildReason::Balance;
        }
        if (node->subtree_physical_node_count > kDensityKappa * std::max<std::size_t>(1, n)) {
            return RebuildReason::Density;
        }
        return RebuildReason::None;
    }

    void rebuild_highest_violation(std::vector<std::unique_ptr<DynamicOuterNode>*>& path) {
        for (std::size_t i = 0; i < path.size(); ++i) {
            const RebuildReason reason = *(path[i]) ? violation_reason(path[i]->get()) : RebuildReason::None;
            if (reason != RebuildReason::None) {
                rebuild_at(path[i], reason);
                for (std::size_t j = i; j > 0; --j) {
                    if (*(path[j - 1])) pull(path[j - 1]->get());
                }
                return;
            }
        }
    }

    void rebuild_at(std::unique_ptr<DynamicOuterNode>* link, RebuildReason reason) {
        if (!link || !*link) return;
        DfsNodeHandle old_dfs_begin = nullptr;
        DfsNodeHandle old_dfs_end = nullptr;
        if constexpr (EnableDfsCanonicalSampling) {
            old_dfs_begin = (*link)->dfs_begin;
            old_dfs_end = (*link)->dfs_end;
        }
#ifdef IOAS_REBUILD_PROFILE
        const auto begin = std::chrono::steady_clock::now();
#endif
        auto& records = rebuild_workspace_.records;
        records.clear();
        records.reserve((*link)->subtree_interval_count);
        collect_records(link->get(), records);
        max_rebuild_size_ = std::max(max_rebuild_size_, records.size());
        rebuilt_interval_count_ += records.size();
        ++rebuild_count_;
        if (reason == RebuildReason::Balance) ++balance_rebuild_count_;
        if (reason == RebuildReason::Density) ++density_rebuild_count_;
        auto replacement = build_subtree(records);
        if constexpr (EnableDfsCanonicalSampling) {
            auto segment = dfs_build_segment(replacement.get());
            dfs_state_.sequence.replace_closed_segment(old_dfs_begin, old_dfs_end, std::move(segment));
        }
        *link = std::move(replacement);
#ifdef IOAS_REBUILD_PROFILE
        const auto end = std::chrono::steady_clock::now();
        rebuild_time_ns_ += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
#endif
    }

    static void collect_records(const DynamicOuterNode* node,
                                std::vector<DynamicIntervalRecord>& out) {
        if (!node) return;
        collect_records(node->left_child.get(), out);
        node->left_endpoint.for_each_payload([&](const EndpointPayload& p) {
            out.push_back(DynamicIntervalRecord{
                p.id,
                p.coordinate,
                p.right,
                p.alpha,
                p.beta
            });
        });
        collect_records(node->right_child.get(), out);
    }

    std::unique_ptr<DynamicOuterNode> build_subtree(const std::vector<DynamicIntervalRecord>& records) {
        if (records.empty()) return nullptr;

        auto& left_order = rebuild_workspace_.left_a;
        auto& right_order = rebuild_workspace_.right_a;
        auto& left_scratch = rebuild_workspace_.left_b;
        auto& right_scratch = rebuild_workspace_.right_b;

        left_order.clear();
        right_order.clear();
        left_order.reserve(records.size());
        right_order.reserve(records.size());
        for (const auto& r : records) {
            left_order.push_back(&r);
            right_order.push_back(&r);
        }
        std::sort(left_order.begin(), left_order.end(), [](const auto* a, const auto* b) {
            if (a->left != b->left) return a->left < b->left;
            return a->id < b->id;
        });
        std::sort(right_order.begin(), right_order.end(), [](const auto* a, const auto* b) {
            if (a->right != b->right) return a->right < b->right;
            return a->id < b->id;
        });

        left_scratch.resize(records.size());
        right_scratch.resize(records.size());
        return build_subtree_ordered(left_order.data(), right_order.data(), records.size(),
                                     left_scratch.data(), right_scratch.data());
    }

    std::unique_ptr<DynamicOuterNode> build_subtree_ordered(
        const DynamicIntervalRecord** left_order,
        const DynamicIntervalRecord** right_order,
        std::size_t count,
        const DynamicIntervalRecord** left_scratch,
        const DynamicIntervalRecord** right_scratch) {
        if (count == 0) return nullptr;
        const double center = choose_upper_endpoint_median(left_order, right_order, count);

        auto route = [&](const DynamicIntervalRecord* r) {
            if (r->right < center) return -1;
            if (center < r->left) return 1;
            return 0;
        };

        std::size_t left_count = 0;
        std::size_t local_count = 0;
        std::size_t right_count = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const int side = route(left_order[i]);
            if (side < 0) ++left_count;
            else if (side > 0) ++right_count;
            else ++local_count;
        }
        const std::size_t right_offset = left_count + local_count;
        assert(right_offset + right_count == count);

        std::size_t out_left = 0;
        std::size_t out_local = left_count;
        std::size_t out_right = right_offset;
        for (std::size_t i = 0; i < count; ++i) {
            const DynamicIntervalRecord* r = left_order[i];
            const int side = route(r);
            if (side < 0) left_scratch[out_left++] = r;
            else if (side > 0) left_scratch[out_right++] = r;
            else left_scratch[out_local++] = r;
        }
        assert(out_left == left_count);
        assert(out_local == right_offset);
        assert(out_right == count);

        out_left = 0;
        out_local = left_count;
        out_right = right_offset;
        for (std::size_t i = 0; i < count; ++i) {
            const DynamicIntervalRecord* r = right_order[i];
            const int side = route(r);
            if (side < 0) right_scratch[out_left++] = r;
            else if (side > 0) right_scratch[out_right++] = r;
            else right_scratch[out_local++] = r;
        }
        assert(out_left == left_count);
        assert(out_local == right_offset);
        assert(out_right == count);

        auto node = make_node(center);
        build_local_structures_bulk_sorted(node.get(),
                                           left_scratch + left_count,
                                           right_scratch + left_count,
                                           local_count);
        node->left_child = build_subtree_ordered(left_scratch, right_scratch, left_count,
                                                 left_order, right_order);
        node->right_child = build_subtree_ordered(left_scratch + right_offset,
                                                  right_scratch + right_offset,
                                                  right_count,
                                                  left_order + right_offset,
                                                  right_order + right_offset);
        pull(node.get());
        return node;
    }

    void build_local_structures_bulk_sorted(
        DynamicOuterNode* node,
        const DynamicIntervalRecord* const* left_local_order,
        const DynamicIntervalRecord* const* right_local_order,
        std::size_t local_count) {
        auto& left_payloads = rebuild_workspace_.left_payloads;
        auto& right_payloads = rebuild_workspace_.right_payloads;
        auto& left_bucket_payloads = rebuild_workspace_.left_bucket_payloads;
        auto& right_bucket_payloads = rebuild_workspace_.right_bucket_payloads;
        left_payloads.clear();
        right_payloads.clear();
        left_bucket_payloads.clear();
        right_bucket_payloads.clear();
        left_payloads.reserve(local_count);
        right_payloads.reserve(local_count);
        left_bucket_payloads.reserve(local_count);
        right_bucket_payloads.reserve(local_count);

        for (std::size_t i = 0; i < local_count;) {
            const double left = left_local_order[i]->left;
            std::size_t endpoint_count = 0;
            long double delta_beta = 0.0L;
            do {
                const DynamicIntervalRecord* r = left_local_order[i];
                assert(r->left == left);
                assert(r->left <= node->center && node->center <= r->right);
                left_payloads.push_back(make_left_payload(*r));
                auto it = directory_.find(r->id);
                assert(it != directory_.end());
                if (it != directory_.end()) it->second.owner = node;
                ++endpoint_count;
                delta_beta += static_cast<long double>(r->beta);
                ++i;
            } while (i < local_count && left_local_order[i]->left == left);

            if (left < node->center) {
                detail::DynamicBucketPayload p;
                p.coordinate = left;
                p.endpoint_count = endpoint_count;
                p.delta_beta = delta_beta;
                p.gap_to_successor = 0.0;
                left_bucket_payloads.push_back(p);
            }
        }

        for (std::size_t run_end = local_count; run_end > 0;) {
            const double right = right_local_order[run_end - 1]->right;
            std::size_t run_begin = run_end - 1;
            while (run_begin > 0 && right_local_order[run_begin - 1]->right == right) {
                --run_begin;
            }

            std::size_t endpoint_count = 0;
            long double delta_beta = 0.0L;
            for (std::size_t i = run_begin; i < run_end; ++i) {
                const DynamicIntervalRecord* r = right_local_order[i];
                assert(r->right == right);
                assert(r->left <= node->center && node->center <= r->right);
                right_payloads.push_back(make_right_payload(*r));
                ++endpoint_count;
                delta_beta += static_cast<long double>(r->beta);
            }

            const double right_coordinate = -right;
            if (right_coordinate < -node->center) {
                detail::DynamicBucketPayload p;
                p.coordinate = right_coordinate;
                p.endpoint_count = endpoint_count;
                p.delta_beta = delta_beta;
                p.gap_to_successor = 0.0;
                right_bucket_payloads.push_back(p);
            }
            run_end = run_begin;
        }

        node->left_endpoint.bulk_build_sorted(left_payloads);
        node->right_endpoint.bulk_build_sorted(right_payloads);
        node->left_bucket.bulk_build_sorted(left_bucket_payloads);
        node->right_bucket.bulk_build_sorted(right_bucket_payloads);
    }

    static double choose_upper_endpoint_median(
        const DynamicIntervalRecord* const* left_order,
        const DynamicIntervalRecord* const* right_order,
        std::size_t m) {
        const std::size_t target = m; // upper median among 2m endpoints
        std::size_t i = 0;
        std::size_t j = 0;
        double value = 0.0;
        for (std::size_t k = 0; k <= target; ++k) {
            const bool take_left =
                (j >= m) ||
                (i < m && left_order[i]->left <= right_order[j]->right);
            if (take_left) {
                value = left_order[i]->left;
                ++i;
            } else {
                value = right_order[j]->right;
                ++j;
            }
        }
        return value;
    }

    static PreparedSideView prepare_side_view(const EndpointAvl& endpoint,
                                              const BucketAvl& bucket,
                                              double L,
                                              double R,
                                              double sentinel) {
        PreparedSideView view;
        view.endpoint = &endpoint;
        view.bucket = &bucket;
        if (!(L < R)) return view;

        double first = 0.0;
        if (!bucket.first_coordinate(first)) return view;

        const double start = std::max(L, first);
        const double end = std::min(R, sentinel);
        if (!(start < end)) return view;

        double i = 0.0;
        double j = 0.0;
        if (!bucket.predecessor_or_equal(start, i)) return view;
        if (!bucket.strict_predecessor(end, j)) return view;

        auto add_clipped = [&](long double& mass_slot,
                               double& coord_slot,
                               long double& prefix_beta_slot,
                               double a, double b, double prefix_coord) {
            if (!(a < b)) return;
            const long double active = endpoint.prefix_beta(prefix_coord);
            const long double mass = (static_cast<long double>(b) - static_cast<long double>(a)) * active;
            if (mass > 0.0L) {
                mass_slot += mass;
                coord_slot = prefix_coord;
                prefix_beta_slot = active;
                view.total_mass += mass;
            }
        };

        if (i == j) {
            add_clipped(view.first_mass, view.first_prefix_coordinate, view.first_prefix_beta, start, end, i);
            return view;
        }

        double succ_i = sentinel;
        bucket.successor_coordinate(i, succ_i);
        const double first_end = std::min(succ_i, end);
        add_clipped(view.first_mass, view.first_prefix_coordinate, view.first_prefix_beta, start, first_end, i);

        if (succ_i < j) {
            view.middle_begin_coordinate = succ_i;
            view.middle_end_coordinate = j;
            view.middle_range = bucket.prepare_range(succ_i, j);
            view.middle_mass = view.middle_range.total_mass;
            if (view.middle_mass > 0.0L) view.total_mass += view.middle_mass;
        }

        add_clipped(view.last_mass, view.last_prefix_coordinate, view.last_prefix_beta, j, end, j);
        return view;
    }

    void emit_candidate_if_positive(DynamicCandidate&& cand,
                                    std::vector<DynamicCandidate>& out) const {
        if (cand.total_mass() > 0.0L) out.push_back(std::move(cand));
    }

    void discover_candidates(const DynamicOuterNode* node,
                             double a,
                             double b,
                             std::vector<DynamicCandidate>& out) const {
        if (!node || node->subtree_interval_count == 0) return;
        if (b < node->subtree_min_left || node->subtree_max_right < a) return;

        if (a <= node->subtree_min_left && node->subtree_max_right <= b) {
            DynamicCandidate cand;
            cand.kind = DynamicCandidateKind::CanonicalSubtree;
            cand.node = node;
            cand.alpha_mass = node->subtree_alpha_mass;
            cand.beta_mass = node->subtree_beta_length_mass;
            emit_candidate_if_positive(std::move(cand), out);
            return;
        }

        if (b < node->center) {
            if (node->local_count > 0) {
                DynamicCandidate cand;
                cand.kind = DynamicCandidateKind::BoundaryLeft;
                cand.node = node;
                if (node->left_endpoint.total_alpha() > 0.0L) {
                    cand.alpha_mass = node->left_endpoint.prefix_alpha(b);
                    cand.alpha_prefix_coordinate = b;
                }
                if (node->left_endpoint.total_beta() > 0.0L) {
                    cand.left_view = prepare_side_view(node->left_endpoint, node->left_bucket, a, b, node->center);
                }
                cand.beta_mass = cand.left_view.total_mass;
                emit_candidate_if_positive(std::move(cand), out);
            }
            discover_candidates(node->left_child.get(), a, b, out);
            return;
        }

        if (a > node->center) {
            if (node->local_count > 0) {
                DynamicCandidate cand;
                cand.kind = DynamicCandidateKind::BoundaryRight;
                cand.node = node;
                if (node->right_endpoint.total_alpha() > 0.0L) {
                    cand.alpha_mass = node->right_endpoint.prefix_alpha(-a);
                    cand.alpha_prefix_coordinate = -a;
                }
                if (node->right_endpoint.total_beta() > 0.0L) {
                    cand.right_view = prepare_side_view(node->right_endpoint, node->right_bucket, -b, -a, -node->center);
                }
                cand.beta_mass = cand.right_view.total_mass;
                emit_candidate_if_positive(std::move(cand), out);
            }
            discover_candidates(node->right_child.get(), a, b, out);
            return;
        }

        if (node->local_count > 0) {
            DynamicCandidate cand;
            cand.kind = DynamicCandidateKind::LocalWhole;
            cand.node = node;
            if (node->local_alpha_mass > 0.0L) {
                cand.alpha_mass = node->local_alpha_mass;
            }
            if (node->left_endpoint.total_beta() > 0.0L) {
                cand.left_view = prepare_side_view(node->left_endpoint, node->left_bucket, a, node->center, node->center);
            }
            if (node->right_endpoint.total_beta() > 0.0L) {
                cand.right_view = prepare_side_view(node->right_endpoint, node->right_bucket, -b, -node->center, -node->center);
            }
            cand.beta_mass = cand.left_view.total_mass + cand.right_view.total_mass;
            emit_candidate_if_positive(std::move(cand), out);
        }

        discover_candidates(node->left_child.get(), a, b, out);
        discover_candidates(node->right_child.get(), a, b, out);
    }

    static std::size_t count_overlaps(const DynamicOuterNode* node, double a, double b) {
        if (!node || node->subtree_interval_count == 0) return 0;
        if (b < node->subtree_min_left || node->subtree_max_right < a) return 0;

        if (a <= node->subtree_min_left && node->subtree_max_right <= b) {
            return node->subtree_interval_count;
        }

        if (b < node->center) {
            std::size_t total = node->left_endpoint.prefix_count(b);
            total += count_overlaps(node->left_child.get(), a, b);
            return total;
        }

        if (a > node->center) {
            std::size_t total = node->right_endpoint.prefix_count(-a);
            total += count_overlaps(node->right_child.get(), a, b);
            return total;
        }

        std::size_t total = node->local_count;
        total += count_overlaps(node->left_child.get(), a, b);
        total += count_overlaps(node->right_child.get(), a, b);
        return total;
    }

    template <typename RNG>
    std::uint32_t sample_candidate(const DynamicCandidate& cand, RNG& rng) const {
        const long double total = cand.total_mass();
        const long double z = detail::draw_dynamic_mass_target(total, rng);
        if (z < cand.alpha_mass) {
            return sample_candidate_alpha(cand, rng);
        }
        return sample_candidate_beta(cand, rng);
    }

    template <typename RNG>
    std::uint32_t sample_candidate_alpha(const DynamicCandidate& cand, RNG& rng) const {
        switch (cand.kind) {
            case DynamicCandidateKind::CanonicalSubtree:
                if constexpr (EnableDfsCanonicalSampling) {
                    auto range = dfs_state_.sequence.prepare_range(
                        cand.node->dfs_begin, cand.node->dfs_end, cand.alpha_mass, cand.beta_mass);
                    return dfs_state_.sequence.sample_one_alpha(range, rng);
                } else {
                    return sample_subtree_alpha(cand.node, rng);
                }
            case DynamicCandidateKind::BoundaryLeft:
                return cand.node->left_endpoint.sample_prefix_alpha_prepared(
                    cand.alpha_prefix_coordinate, cand.alpha_mass, rng);
            case DynamicCandidateKind::BoundaryRight:
                return cand.node->right_endpoint.sample_prefix_alpha_prepared(
                    cand.alpha_prefix_coordinate, cand.alpha_mass, rng);
            case DynamicCandidateKind::LocalWhole:
                return cand.node->left_endpoint.sample_all_alpha(rng);
        }
        return 0;
    }

    template <typename RNG>
    std::uint32_t sample_candidate_beta(const DynamicCandidate& cand, RNG& rng) const {
        switch (cand.kind) {
            case DynamicCandidateKind::CanonicalSubtree:
                if constexpr (EnableDfsCanonicalSampling) {
                    auto range = dfs_state_.sequence.prepare_range(
                        cand.node->dfs_begin, cand.node->dfs_end, cand.alpha_mass, cand.beta_mass);
                    return dfs_state_.sequence.sample_one_beta_length(range, rng);
                } else {
                    return sample_subtree_beta_length(cand.node, rng);
                }
            case DynamicCandidateKind::BoundaryLeft:
                return cand.left_view.sample(rng);
            case DynamicCandidateKind::BoundaryRight:
                return cand.right_view.sample(rng);
            case DynamicCandidateKind::LocalWhole: {
                const long double total = cand.left_view.total_mass + cand.right_view.total_mass;
                const long double z = detail::draw_dynamic_mass_target(total, rng);
                if (z < cand.left_view.total_mass) return cand.left_view.sample(rng);
                return cand.right_view.sample(rng);
            }
        }
        return 0;
    }

    template <typename RNG>
    std::uint32_t sample_subtree_alpha(const DynamicOuterNode* node, RNG& rng) const {
        long double z = detail::draw_dynamic_mass_target(node->subtree_alpha_mass, rng);
        return sample_subtree_component(node, z, true, rng);
    }

    template <typename RNG>
    std::uint32_t sample_subtree_beta_length(const DynamicOuterNode* node, RNG& rng) const {
        long double z = detail::draw_dynamic_mass_target(node->subtree_beta_length_mass, rng);
        return sample_subtree_component(node, z, false, rng);
    }

    template <typename RNG>
    std::uint32_t sample_subtree_component(const DynamicOuterNode* node,
                                           long double& z,
                                           bool alpha,
                                           RNG& rng) const {
        const long double left_mass = node->left_child
            ? (alpha ? node->left_child->subtree_alpha_mass
                     : node->left_child->subtree_beta_length_mass)
            : 0.0L;
        if (z < left_mass) return sample_subtree_component(node->left_child.get(), z, alpha, rng);
        z -= left_mass;

        const long double local_mass = alpha ? node->local_alpha_mass : node->local_beta_length_mass;
        if (z < local_mass) {
            return alpha ? node->left_endpoint.sample_all_alpha(rng)
                         : node->left_endpoint.sample_all_beta_length(rng);
        }
        z -= local_mass;
        return sample_subtree_component(node->right_child.get(), z, alpha, rng);
    }

    template <typename RNG>
    void sample_canonical_subtree_dfs_component_batch(const DynamicCandidate& cand,
                                                      std::uint32_t count,
                                                      bool alpha,
                                                      RNG& rng,
                                                      std::vector<unsigned int>& output) const {
        if (count == 0) return;
        assert(cand.kind == DynamicCandidateKind::CanonicalSubtree);
        assert(cand.node != nullptr);
        const auto range = dfs_state_.sequence.prepare_range(
            cand.node->dfs_begin, cand.node->dfs_end, cand.alpha_mass, cand.beta_mass);
        auto emit = [&](std::uint32_t id) {
            output.push_back(id);
        };
        if (alpha) {
            dfs_state_.sequence.sample_many_alpha(range, count, rng, dfs_state_.target_scratch, emit);
        } else {
            dfs_state_.sequence.sample_many_beta_length(range, count, rng, dfs_state_.target_scratch, emit);
        }
    }

    template <typename RNG>
    void sample_subtree_component_batch(const DynamicOuterNode* node,
                                        std::uint32_t count,
                                        bool alpha,
                                        RNG& rng,
                                        std::vector<unsigned int>& output) const {
        if (count == 0) return;
        assert(node != nullptr);

        const long double left_mass = node->left_child
            ? (alpha ? node->left_child->subtree_alpha_mass
                     : node->left_child->subtree_beta_length_mass)
            : 0.0L;
        const long double local_mass = alpha ? node->local_alpha_mass : node->local_beta_length_mass;
        const long double right_mass = node->right_child
            ? (alpha ? node->right_child->subtree_alpha_mass
                     : node->right_child->subtree_beta_length_mass)
            : 0.0L;
        const long double masses[3] = {left_mass, local_mass, right_mass};
        const long double total = left_mass + local_mass + right_mass;
        assert(total > 0.0L);

        int last_positive = -1;
        for (int i = 0; i < 3; ++i) {
            if (masses[i] > 0.0L) last_positive = i;
        }
        assert(last_positive >= 0);

        std::uint32_t part_counts[3] = {0u, 0u, 0u};
        std::uint32_t remaining_count = count;
        long double remaining_mass = total;
        for (int i = 0; i < 3 && remaining_count > 0; ++i) {
            const long double mass = masses[i];
            if (!(mass > 0.0L)) continue;
            if (i == last_positive) {
                part_counts[i] = remaining_count;
                remaining_count = 0;
                break;
            }
            long double p = mass / remaining_mass;
            if (p < 0.0L) p = 0.0L;
            if (p > 1.0L) p = 1.0L;
            const std::uint32_t c = irs::sampling::draw_binomial(remaining_count, p, rng);
            part_counts[i] = c;
            remaining_count -= c;
            remaining_mass -= mass;
            if (!(remaining_mass > 0.0L)) remaining_mass = 0.0L;
        }

        if (part_counts[0] != 0) {
            sample_subtree_component_batch(node->left_child.get(), part_counts[0], alpha, rng, output);
        }
        if (part_counts[1] != 0) {
            for (std::uint32_t i = 0; i < part_counts[1]; ++i) {
                output.push_back(alpha ? node->left_endpoint.sample_all_alpha(rng)
                                       : node->left_endpoint.sample_all_beta_length(rng));
            }
        }
        if (part_counts[2] != 0) {
            sample_subtree_component_batch(node->right_child.get(), part_counts[2], alpha, rng, output);
        }
    }

    static std::size_t outer_height(const DynamicOuterNode* node) {
        if (!node) return 0;
        return 1 + std::max(outer_height(node->left_child.get()),
                            outer_height(node->right_child.get()));
    }

    static std::size_t byte_size(const DynamicOuterNode* node) {
        if (!node) return 0;
        std::size_t bytes = sizeof(DynamicOuterNode);
        bytes += node->left_endpoint.get_byte_size() - sizeof(EndpointAvl);
        bytes += node->right_endpoint.get_byte_size() - sizeof(EndpointAvl);
        bytes += node->left_bucket.get_byte_size() - sizeof(BucketAvl);
        bytes += node->right_bucket.get_byte_size() - sizeof(BucketAvl);
        bytes += byte_size(node->left_child.get());
        bytes += byte_size(node->right_child.get());
        return bytes;
    }

    bool validate_dfs_sequence(std::string* error) const {
        if constexpr (EnableDfsCanonicalSampling) {
            if (!root_) {
                if (!dfs_state_.sequence.empty()) {
                    if (error) *error = "dynamic DFS sequence nonempty for empty tree";
                    return false;
                }
                return true;
            }
            if (dfs_state_.sequence.empty()) {
                if (error) *error = "dynamic DFS sequence empty for nonempty tree";
                return false;
            }
            if (!nearly_equal(dfs_state_.sequence.total_alpha(), root_->subtree_alpha_mass) ||
                !nearly_equal(dfs_state_.sequence.total_beta_length(), root_->subtree_beta_length_mass)) {
                if (error) *error = "dynamic DFS sequence mass mismatch";
                return false;
            }
            return validate_dfs_node_anchors(root_.get(), error);
        } else {
            (void)error;
            return true;
        }
    }

    bool validate_dfs_node_anchors(const DynamicOuterNode* node, std::string* error) const {
        if constexpr (EnableDfsCanonicalSampling) {
            if (!node) return true;
            if (node->dfs_begin == nullptr || node->dfs_end == nullptr) {
                if (error) *error = "dynamic DFS node anchor missing";
                return false;
            }
            if (!(dfs_state_.sequence.rank(node->dfs_begin) < dfs_state_.sequence.rank(node->dfs_end))) {
                if (error) *error = "dynamic DFS node anchor order failed";
                return false;
            }
            const auto range = dfs_state_.sequence.prepare_range(
                node->dfs_begin, node->dfs_end, node->subtree_alpha_mass, node->subtree_beta_length_mass);
            if (!nearly_equal(range.alpha_mass, node->subtree_alpha_mass) ||
                !nearly_equal(range.beta_mass, node->subtree_beta_length_mass)) {
                if (error) *error = "dynamic DFS node range mass mismatch";
                return false;
            }
            return validate_dfs_node_anchors(node->left_child.get(), error) &&
                   validate_dfs_node_anchors(node->right_child.get(), error);
        } else {
            (void)node;
            (void)error;
            return true;
        }
    }

    static bool validate_node(const DynamicOuterNode* node,
                              const double* lower_center,
                              const double* upper_center,
                              std::size_t& counted,
                              std::set<std::uint32_t>& seen_ids,
                              std::string* error) {
        if (!node) return true;
        if ((lower_center && !(node->center > *lower_center)) ||
            (upper_center && !(node->center < *upper_center))) {
            if (error) *error = "dynamic outer center ordering failed";
            return false;
        }
        if (!node->left_endpoint.validate(error) ||
            !node->right_endpoint.validate(error) ||
            !node->left_bucket.validate(error) ||
            !node->right_bucket.validate(error)) {
            return false;
        }

        if (node->left_endpoint.size() != node->right_endpoint.size()) {
            if (error) *error = "dynamic left/right endpoint size mismatch";
            return false;
        }

        std::size_t local_count = 0;
        long double local_alpha = 0.0L;
        long double local_beta_len = 0.0L;
        double min_left = std::numeric_limits<double>::infinity();
        double max_right = -std::numeric_limits<double>::infinity();

        std::map<double, std::pair<std::size_t, long double>> expected_left_bucket;
        std::map<double, std::pair<std::size_t, long double>> expected_right_bucket;
        bool local_cross_ok = true;
        bool mirror_ok = true;
        bool duplicate_ok = true;

        node->left_endpoint.for_each_payload([&](const EndpointPayload& p) {
            const double left = p.coordinate;
            const double right = p.right;
            if (!(left <= node->center && node->center <= right)) {
                local_cross_ok = false;
                return;
            }
            const EndpointPayload* rp = node->right_endpoint.find(-right, p.id);
            if (rp == nullptr ||
                rp->right != p.right ||
                rp->alpha != p.alpha ||
                rp->beta != p.beta ||
                rp->beta_length != p.beta_length) {
                mirror_ok = false;
                return;
            }
            if (!seen_ids.insert(p.id).second) {
                duplicate_ok = false;
                return;
            }
            ++local_count;
            local_alpha += static_cast<long double>(p.alpha);
            local_beta_len += static_cast<long double>(p.beta_length);
            min_left = std::min(min_left, left);
            max_right = std::max(max_right, right);
            if (left < node->center) {
                auto& slot = expected_left_bucket[left];
                ++slot.first;
                slot.second += static_cast<long double>(p.beta);
            }
            const double right_coordinate = -right;
            if (right_coordinate < -node->center) {
                auto& slot = expected_right_bucket[right_coordinate];
                ++slot.first;
                slot.second += static_cast<long double>(p.beta);
            }
        });

        if (!local_cross_ok) {
            if (error) *error = "dynamic local interval does not cross owner center";
            return false;
        }
        if (!mirror_ok) {
            if (error) *error = "dynamic left/right endpoint mirror mismatch";
            return false;
        }
        if (!duplicate_ok) {
            if (error) *error = "dynamic duplicate active ID";
            return false;
        }

        auto validate_bucket_summary = [&](const BucketAvl& bucket,
                                           const std::map<double, std::pair<std::size_t, long double>>& expected,
                                           const char* side) {
            auto it = expected.begin();
            bool ok = true;
            bucket.for_each_payload([&](const detail::DynamicBucketPayload& p) {
                if (!ok) return;
                if (it == expected.end() || p.coordinate != it->first) {
                    ok = false;
                    return;
                }
                if (p.endpoint_count != it->second.first ||
                    !nearly_equal(p.delta_beta, it->second.second)) {
                    ok = false;
                    return;
                }
                ++it;
            });
            if (!ok || it != expected.end()) {
                if (error) *error = std::string("dynamic bucket summary mismatch: ") + side;
                return false;
            }
            return true;
        };

        if (!validate_bucket_summary(node->left_bucket, expected_left_bucket, "left")) return false;
        if (!validate_bucket_summary(node->right_bucket, expected_right_bucket, "right")) return false;

        if (local_count != node->left_endpoint.size()) {
            if (error) *error = "dynamic endpoint traversal count mismatch";
            return false;
        }
        if (local_count != node->local_count) {
            if (error) *error = "dynamic local count mismatch";
            return false;
        }
        if (!nearly_equal(local_alpha, node->local_alpha_mass) ||
            !nearly_equal(local_beta_len, node->local_beta_length_mass)) {
            if (error) *error = "dynamic local mass mismatch";
            return false;
        }
        if (local_count > 0 &&
            (min_left != node->left_endpoint.min_coordinate() ||
             max_right != -node->right_endpoint.min_coordinate())) {
            if (error) *error = "dynamic local endpoint envelope mismatch";
            return false;
        }

        std::size_t before = counted;
        counted += local_count;
        if (!validate_node(node->left_child.get(), lower_center, &node->center, counted, seen_ids, error)) return false;
        if (!validate_node(node->right_child.get(), &node->center, upper_center, counted, seen_ids, error)) return false;

        const std::size_t subtree_count = counted - before;
        long double subtree_alpha = local_alpha;
        long double subtree_beta_len = local_beta_len;
        std::size_t physical = 1;
        if (node->left_child) {
            subtree_alpha += node->left_child->subtree_alpha_mass;
            subtree_beta_len += node->left_child->subtree_beta_length_mass;
            physical += node->left_child->subtree_physical_node_count;
            min_left = std::min(min_left, node->left_child->subtree_min_left);
            max_right = std::max(max_right, node->left_child->subtree_max_right);
        }
        if (node->right_child) {
            subtree_alpha += node->right_child->subtree_alpha_mass;
            subtree_beta_len += node->right_child->subtree_beta_length_mass;
            physical += node->right_child->subtree_physical_node_count;
            min_left = std::min(min_left, node->right_child->subtree_min_left);
            max_right = std::max(max_right, node->right_child->subtree_max_right);
        }

        if (subtree_count != node->subtree_interval_count ||
            physical != node->subtree_physical_node_count ||
            !nearly_equal(subtree_alpha, node->subtree_alpha_mass) ||
            !nearly_equal(subtree_beta_len, node->subtree_beta_length_mass)) {
            if (error) *error = "dynamic subtree aggregate mismatch";
            return false;
        }
        if (subtree_count > 0 &&
            (min_left != node->subtree_min_left || max_right != node->subtree_max_right)) {
            if (error) *error = "dynamic subtree envelope mismatch";
            return false;
        }
        const std::size_t left_n = node->left_child ? node->left_child->subtree_interval_count : 0;
        const std::size_t right_n = node->right_child ? node->right_child->subtree_interval_count : 0;
        if (subtree_count > 0 &&
            (static_cast<long double>(left_n) > kBalanceRho * static_cast<long double>(subtree_count) ||
             static_cast<long double>(right_n) > kBalanceRho * static_cast<long double>(subtree_count))) {
            if (error) *error = "dynamic active-count balance invariant failed";
            return false;
        }
        if (physical > kDensityKappa * std::max<std::size_t>(1, subtree_count)) {
            if (error) *error = "dynamic physical-node density invariant failed";
            return false;
        }
        return true;
    }
};

using DynamicIntervalTreeAffineRelevance = DynamicIntervalTreeAffineRelevanceImpl<false, false>;

} // namespace irs::indexes

#endif // IRS_INDEXES_DETAIL_DYNAMIC_INTERVAL_TREE_AFFINE_RELEVANCE_IMPL_HPP
