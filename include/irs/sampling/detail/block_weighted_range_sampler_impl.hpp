#ifndef BLOCK_WEIGHTED_RANGE_SAMPLER_HPP
#define BLOCK_WEIGHTED_RANGE_SAMPLER_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "sampler_impl.hpp"

enum class MiddleSamplerMode {
    PrefixBinary,
    BlockAlias
};

struct BlockWeightedRangeSamplerOptions {
    // 0 means adaptive: next_power_of_two(ceil(32 * log2(weights.size()))).
    uint32_t block_size = 0;
    bool enable_partial_alias = true;
    MiddleSamplerMode middle_mode = MiddleSamplerMode::BlockAlias;
};

// Practical weighted sampler for rank-space half-open ranges [L, R).
// It keeps O(n) per-block prefix/alias data and samples an active range by
// splitting it into left partial block, middle full blocks, and right partial block.
class BlockWeightedRangeSampler {
private:
    struct Block {
        uint32_t start = 0;
        uint32_t end = 0;       // exclusive rank index
        double total_weight = 0.0;
        std::vector<double> prefix;  // prefix[k] = sum of local weights [0, k)
        WalkerAlias alias;           // full-block weighted sampler
    };

    // 0 means adaptive: next_power_of_two(ceil(32 * log2(n))).
    static constexpr uint32_t DEFAULT_BLOCK_SIZE = 0;
    static constexpr uint32_t MIDDLE_ALIAS_THRESHOLD = 128;
    static constexpr uint32_t MIDDLE_ALIAS_MAX_SPAN = 4096;
    uint32_t block_size_ = DEFAULT_BLOCK_SIZE;
    uint32_t data_size_ = 0;
    MiddleSamplerMode mode_ = MiddleSamplerMode::BlockAlias;
    bool enable_partial_alias_ = true;

    std::vector<Block> blocks_;
    std::vector<double> block_weights_;
    std::vector<double> block_prefix_; // block_prefix_[b] = sum full blocks [0, b)
    std::unique_ptr<SegmentTreeWalkerAlias> block_range_sampler_;

    uint32_t active_l_ = 0;
    uint32_t active_r_ = 0;
    uint32_t active_lb_ = 0;
    uint32_t active_rb_ = 0;
    uint32_t active_left_local_l_ = 0;
    uint32_t active_left_local_r_ = 0;
    uint32_t active_right_local_l_ = 0;
    uint32_t active_right_local_r_ = 0;
    uint32_t active_middle_l_ = 0;
    uint32_t active_middle_r_ = 0; // exclusive block index
    double active_w_left_ = 0.0;
    double active_w_mid_ = 0.0;
    double active_w_right_ = 0.0;
    double active_w_total_ = 0.0;
    bool active_same_block_ = true;
    bool active_same_block_full_ = false;
    bool active_left_partial_ = false;
    bool active_right_partial_ = false;
    bool active_middle_nonempty_ = false;
    bool active_middle_single_block_ = false;

    static uint32_t ceil_log2_u32(uint32_t x) {
        assert(x > 0);
        if (x <= 1) return 0;

        uint32_t result = 0;
        --x;
        while (x > 0) {
            ++result;
            x >>= 1;
        }
        return result;
    }

public:
    struct ProfileStats {
        uint64_t total_switch_calls = 0;
        uint64_t total_sample_active_calls = 0;
        uint64_t total_sample_batch_calls = 0;
        uint64_t total_batch_requested_samples = 0;
        uint64_t total_middle_samples = 0;
        uint64_t total_left_partial_samples = 0;
        uint64_t total_right_partial_samples = 0;
        uint64_t total_same_block_samples = 0;
        uint64_t total_full_block_samples = 0;
        uint64_t partial_alias_build_count = 0;
        uint64_t partial_alias_total_len = 0;
        uint64_t partial_alias_total_samples = 0;
        uint64_t partial_prefix_sample_count = 0;
        uint64_t partial_prefix_binary_samples = 0;
        uint64_t same_block_sample_count = 0;
        uint64_t middle_sample_count = 0;
        uint64_t middle_block_sample_calls = 0;
        uint64_t active_middle_blocks_total = 0;
        uint64_t max_active_middle_blocks = 0;
        uint64_t middle_temp_alias_build_count = 0;
        uint64_t middle_temp_alias_total_len = 0;
        uint64_t middle_temp_alias_total_samples = 0;
        uint64_t sampler_build_count = 0;
        uint64_t adaptive_sampler_build_count = 0;
        uint64_t total_block_size = 0;
        uint32_t last_block_size = 0;
        uint32_t min_block_size = std::numeric_limits<uint32_t>::max();
        uint32_t max_block_size = 0;
    };

    static void set_profile_enabled(bool enabled) {
        profile_enabled() = enabled;
    }

    static void reset_profile() {
        profile_stats() = ProfileStats{};
    }

    static ProfileStats get_profile_stats() {
        return profile_stats();
    }

private:
    static bool& profile_enabled() {
        static bool enabled = false;
        return enabled;
    }

    static ProfileStats& profile_stats() {
        static ProfileStats stats;
        return stats;
    }

    static bool should_profile() {
        return profile_enabled();
    }

    static uint32_t checked_u32(size_t value) {
        if (value > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("BlockWeightedRangeSampler size exceeds uint32_t range");
        }
        return static_cast<uint32_t>(value);
    }

    static uint32_t next_power_of_two_u32(uint32_t x) {
        if (x <= 1) return 1;
        --x;
        x |= x >> 1;
        x |= x >> 2;
        x |= x >> 4;
        x |= x >> 8;
        x |= x >> 16;
        return x + 1;
    }

    static double positive_weight(double w) {
        return (w > 0.0) ? w : 0.0;
    }

    template <class RNG>
    static uint32_t sample_prefix_range(const Block& block,
                                        uint32_t local_l,
                                        uint32_t local_r,
                                        double total,
                                        RNG& rng) {
        if (local_l >= local_r || total <= 0.0) return local_l;

        const double base = block.prefix[local_l];
        const double target = base + rng.next_double() * total;
        auto begin_it = block.prefix.begin() + static_cast<std::ptrdiff_t>(local_l + 1);
        auto end_it = block.prefix.begin() + static_cast<std::ptrdiff_t>(local_r + 1);
        auto it = std::upper_bound(begin_it, end_it, target);

        uint32_t pos = static_cast<uint32_t>(it - block.prefix.begin() - 1);
        if (pos < local_l) pos = local_l;
        if (pos >= local_r) pos = local_r - 1;
        return pos;
    }

    double block_range_weight(uint32_t block_l, uint32_t block_r) const {
        if (block_l >= block_r || block_l >= block_prefix_.size()) return 0.0;
        if (block_r >= block_prefix_.size()) block_r = checked_u32(block_prefix_.size() - 1);
        return block_prefix_[block_r] - block_prefix_[block_l];
    }

    template <class RNG>
    uint32_t sample_middle_block(RNG& rng) const {
        if (active_middle_single_block_) return active_middle_l_;

        if (mode_ == MiddleSamplerMode::BlockAlias) {
            return static_cast<uint32_t>(block_range_sampler_->sample(rng));
        }

        const double target = block_prefix_[active_middle_l_] + rng.next_double() * active_w_mid_;
        auto begin_it = block_prefix_.begin() + static_cast<std::ptrdiff_t>(active_middle_l_ + 1);
        auto end_it = block_prefix_.begin() + static_cast<std::ptrdiff_t>(active_middle_r_ + 1);
        auto it = std::upper_bound(begin_it, end_it, target);
        uint32_t block_idx = static_cast<uint32_t>(it - block_prefix_.begin() - 1);
        if (block_idx < active_middle_l_) block_idx = active_middle_l_;
        if (block_idx >= active_middle_r_) block_idx = active_middle_r_ - 1;
        return block_idx;
    }

    template <class RNG, class EmitRank>
    static void emit_full_block_samples(const Block& block,
                                        uint32_t count,
                                        RNG& rng,
                                        EmitRank& emit_rank) {
        if (count == 0 || block.total_weight <= 0.0) return;
        for (uint32_t i = 0; i < count; ++i) {
            emit_rank(block.start + static_cast<uint32_t>(block.alias.sample(rng)));
        }
    }

    template <class RNG, class EmitRank>
    void emit_partial_block_samples(const Block& block,
                                    uint32_t local_l,
                                    uint32_t local_r,
                                    double total,
                                    uint32_t count,
                                    RNG& rng,
                                    EmitRank& emit_rank) const {
        if (count == 0 || local_l >= local_r || total <= 0.0) return;

        const uint32_t len = local_r - local_l;
        if (len == block.end - block.start) {
            if (should_profile()) {
                auto& ps = profile_stats();
                ps.total_full_block_samples += count;
            }
            emit_full_block_samples(block, count, rng, emit_rank);
            return;
        }

        const uint64_t binary_work =
            static_cast<uint64_t>(count) * ceil_log2_u32(len);
        const uint64_t alias_work = static_cast<uint64_t>(len) + count;
        const bool use_partial_alias =
            enable_partial_alias_ &&
            len > 1 &&
            binary_work > 2 * alias_work;

        if (use_partial_alias) {
            static thread_local std::vector<double> partial_weights;
            static thread_local WalkerAlias partial_alias;

            if (should_profile()) {
                auto& ps = profile_stats();
                ++ps.partial_alias_build_count;
                ps.partial_alias_total_len += len;
                ps.partial_alias_total_samples += count;
            }

            partial_weights.resize(len);
            for (uint32_t i = 0; i < len; ++i) {
                partial_weights[i] = block.prefix[local_l + i + 1] -
                                     block.prefix[local_l + i];
            }

            partial_alias.rebuild(partial_weights);
            for (uint32_t i = 0; i < count; ++i) {
                emit_rank(block.start + local_l + static_cast<uint32_t>(partial_alias.sample(rng)));
            }
            return;
        }

        if (should_profile()) {
            profile_stats().partial_prefix_sample_count += count;
            profile_stats().partial_prefix_binary_samples += count;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t local = sample_prefix_range(block, local_l, local_r, total, rng);
            emit_rank(block.start + local);
        }
    }

public:
    BlockWeightedRangeSampler() = default;

    static uint32_t choose_adaptive_block_size(uint64_t n) {
        if (n <= 1) return 1;

        const double lg = std::log2(static_cast<double>(n));
        const double raw_double = 32.0 * lg;
        uint64_t raw = static_cast<uint64_t>(std::ceil(raw_double));
        if (raw < 1) raw = 1;

        const uint64_t max_u32 =
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (raw > max_u32) raw = max_u32;

        return next_power_of_two_u32(static_cast<uint32_t>(raw));
    }

    BlockWeightedRangeSampler(const std::vector<double>& weights,
                              uint32_t block_size = DEFAULT_BLOCK_SIZE,
                              MiddleSamplerMode mode = MiddleSamplerMode::BlockAlias) {
        build(weights, block_size, mode);
    }

    BlockWeightedRangeSampler(const std::vector<double>& weights,
                              const BlockWeightedRangeSamplerOptions& options) {
        build(weights, options);
    }

    void build(const std::vector<double>& weights,
               uint32_t block_size = DEFAULT_BLOCK_SIZE,
               MiddleSamplerMode mode = MiddleSamplerMode::BlockAlias) {
        BlockWeightedRangeSamplerOptions options;
        options.block_size = block_size;
        options.middle_mode = mode;
        build(weights, options);
    }

    void build(const std::vector<double>& weights,
               const BlockWeightedRangeSamplerOptions& options) {
        const uint32_t block_size = options.block_size;
        const MiddleSamplerMode mode = options.middle_mode;
        const bool adaptive_block_size = (block_size == 0);
        block_size_ = adaptive_block_size
            ? choose_adaptive_block_size(weights.size())
            : block_size;
        data_size_ = checked_u32(weights.size());
        mode_ = mode;
        enable_partial_alias_ = options.enable_partial_alias;
        blocks_.clear();
        block_weights_.clear();
        block_prefix_.clear();
        block_range_sampler_.reset();
        active_w_total_ = 0.0;
        active_same_block_full_ = false;
        active_left_partial_ = false;
        active_right_partial_ = false;
        active_middle_nonempty_ = false;
        active_middle_single_block_ = false;

        if (should_profile()) {
            auto& ps = profile_stats();
            ++ps.sampler_build_count;
            if (adaptive_block_size) ++ps.adaptive_sampler_build_count;
            ps.total_block_size += block_size_;
            ps.last_block_size = block_size_;
            ps.min_block_size = std::min(ps.min_block_size, block_size_);
            ps.max_block_size = std::max(ps.max_block_size, block_size_);
        }

        if (data_size_ == 0) return;

        const uint32_t block_count = (data_size_ + block_size_ - 1) / block_size_;
        blocks_.reserve(block_count);
        block_weights_.reserve(block_count);
        block_prefix_.reserve(static_cast<size_t>(block_count) + 1);
        block_prefix_.push_back(0.0);

        for (uint32_t b = 0; b < block_count; ++b) {
            Block block;
            block.start = b * block_size_;
            block.end = std::min<uint32_t>(data_size_, block.start + block_size_);
            const uint32_t len = block.end - block.start;

            block.prefix.reserve(static_cast<size_t>(len) + 1);
            block.prefix.push_back(0.0);

            std::vector<double> local_weights;
            local_weights.reserve(len);

            double total = 0.0;
            for (uint32_t i = block.start; i < block.end; ++i) {
                const double w = positive_weight(weights[i]);
                total += w;
                block.prefix.push_back(total);
                local_weights.push_back(w);
            }

            block.total_weight = total;
            if (total > 0.0) {
                block.alias.rebuild(local_weights);
                block.alias.release_build_storage();
            }
            block.prefix.shrink_to_fit();

            block_weights_.push_back(total);
            block_prefix_.push_back(block_prefix_.back() + total);
            blocks_.push_back(std::move(block));
        }

        if (mode_ == MiddleSamplerMode::BlockAlias && !block_weights_.empty()) {
            block_range_sampler_ = std::make_unique<SegmentTreeWalkerAlias>(block_weights_);
        }

        blocks_.shrink_to_fit();
        block_weights_.shrink_to_fit();
        block_prefix_.shrink_to_fit();
    }

    double range_weight(uint32_t l, uint32_t r_exclusive) const {
        if (l >= r_exclusive || data_size_ == 0) return 0.0;
        if (r_exclusive > data_size_) r_exclusive = data_size_;
        if (l >= r_exclusive) return 0.0;

        const uint32_t lb = l / block_size_;
        const uint32_t rb = (r_exclusive - 1) / block_size_;

        if (lb == rb) {
            const Block& block = blocks_[lb];
            const uint32_t local_l = l - block.start;
            const uint32_t local_r = r_exclusive - block.start;
            return block.prefix[local_r] - block.prefix[local_l];
        }

        const Block& left_block = blocks_[lb];
        const Block& right_block = blocks_[rb];
        const double w_left = left_block.prefix[left_block.end - left_block.start] -
                              left_block.prefix[l - left_block.start];
        const double w_mid = block_range_weight(lb + 1, rb);
        const double w_right = right_block.prefix[r_exclusive - right_block.start] -
                               right_block.prefix[0];
        return w_left + w_mid + w_right;
    }

    void switch_range(uint32_t l, uint32_t r_exclusive) {
        active_l_ = l;
        active_r_ = r_exclusive;
        active_w_left_ = active_w_mid_ = active_w_right_ = active_w_total_ = 0.0;
        active_same_block_ = true;
        active_same_block_full_ = false;
        active_left_partial_ = false;
        active_right_partial_ = false;
        active_middle_nonempty_ = false;
        active_middle_single_block_ = false;

        if (should_profile()) {
            ++profile_stats().total_switch_calls;
        }

        if (l >= r_exclusive || data_size_ == 0) return;
        if (r_exclusive > data_size_) {
            throw std::invalid_argument("BlockWeightedRangeSampler range exceeds data size");
        }

        active_lb_ = l / block_size_;
        active_rb_ = (r_exclusive - 1) / block_size_;

        if (active_lb_ == active_rb_) {
            const Block& block = blocks_[active_lb_];
            active_left_local_l_ = l - block.start;
            active_left_local_r_ = r_exclusive - block.start;
            active_same_block_full_ = (active_left_local_l_ == 0 &&
                                       active_left_local_r_ == block.end - block.start);
            active_w_total_ = block.prefix[active_left_local_r_] -
                              block.prefix[active_left_local_l_];
            return;
        }

        active_same_block_ = false;

        const Block& left_block = blocks_[active_lb_];
        uint32_t middle_l = active_lb_;
        if (l > left_block.start) {
            active_left_partial_ = true;
            active_left_local_l_ = l - left_block.start;
            active_left_local_r_ = left_block.end - left_block.start;
            active_w_left_ = left_block.prefix[active_left_local_r_] -
                             left_block.prefix[active_left_local_l_];
            middle_l = active_lb_ + 1;
        }

        const Block& right_block = blocks_[active_rb_];
        uint32_t middle_r = active_rb_ + 1;
        if (r_exclusive < right_block.end) {
            active_right_partial_ = true;
            active_right_local_l_ = 0;
            active_right_local_r_ = r_exclusive - right_block.start;
            active_w_right_ = right_block.prefix[active_right_local_r_] -
                              right_block.prefix[active_right_local_l_];
            middle_r = active_rb_;
        }

        active_middle_l_ = middle_l;
        active_middle_r_ = middle_r;
        active_w_mid_ = block_range_weight(active_middle_l_, active_middle_r_);
        active_middle_nonempty_ = (active_middle_l_ < active_middle_r_) && (active_w_mid_ > 0.0);
        active_middle_single_block_ = active_middle_nonempty_ &&
                                      (active_middle_r_ == active_middle_l_ + 1);

        if (active_middle_single_block_) {
            // Avoid SegmentTreeWalkerAlias switch/sample overhead when the middle
            // section is exactly one full block.
            active_w_mid_ = blocks_[active_middle_l_].total_weight;
        }

        active_w_total_ = active_w_left_ + active_w_mid_ + active_w_right_;

        if (mode_ == MiddleSamplerMode::BlockAlias &&
            active_middle_nonempty_ &&
            !active_middle_single_block_) {
            if (!block_range_sampler_) {
                throw std::runtime_error("BlockWeightedRangeSampler missing block-level sampler");
            }
            block_range_sampler_->switch_range(static_cast<int>(active_middle_l_),
                                               static_cast<int>(active_middle_r_ - 1));
        }
    }

    double current_total_weight() const {
        return active_w_total_;
    }

    uint32_t get_block_size() const {
        return block_size_;
    }

    uint32_t size() const {
        return data_size_;
    }

    template <class RNG>
    uint32_t sample_active(RNG& rng) const {
        assert(active_w_total_ > 0.0 && "sample_active called on zero-weight range");
        if (active_w_total_ <= 0.0) return active_l_;

        if (should_profile()) {
            ++profile_stats().total_sample_active_calls;
        }

        if (active_same_block_) {
            if (should_profile()) {
                auto& ps = profile_stats();
                ++ps.total_same_block_samples;
                ++ps.same_block_sample_count;
                if (active_same_block_full_) ++ps.total_full_block_samples;
            }
            const Block& block = blocks_[active_lb_];
            if (active_same_block_full_) {
                return block.start + static_cast<uint32_t>(block.alias.sample(rng));
            }
            const uint32_t local = sample_prefix_range(block,
                                                       active_left_local_l_,
                                                       active_left_local_r_,
                                                       active_w_total_,
                                                       rng);
            return block.start + local;
        }

        double z = rng.next_double() * active_w_total_;
        if (active_left_partial_ && active_w_left_ > 0.0 && z < active_w_left_) {
            if (should_profile()) ++profile_stats().total_left_partial_samples;
            const Block& block = blocks_[active_lb_];
            const uint32_t local = sample_prefix_range(block,
                                                       active_left_local_l_,
                                                       active_left_local_r_,
                                                       active_w_left_,
                                                       rng);
            return block.start + local;
        }

        z -= active_w_left_;
        if (active_w_mid_ > 0.0 && z < active_w_mid_) {
            if (should_profile()) {
                auto& ps = profile_stats();
                ++ps.total_middle_samples;
                ++ps.middle_sample_count;
                ++ps.middle_block_sample_calls;
            }
            const uint32_t block_idx = sample_middle_block(rng);
            const Block& block = blocks_[block_idx];
            const uint32_t local = static_cast<uint32_t>(block.alias.sample(rng));
            return block.start + local;
        }

        if (should_profile()) ++profile_stats().total_right_partial_samples;
        const Block& block = blocks_[active_rb_];
        const uint32_t local = sample_prefix_range(block,
                                                   active_right_local_l_,
                                                   active_right_local_r_,
                                                   active_w_right_,
                                                   rng);
        return block.start + local;
    }

    template <class RNG, class EmitRank>
    void sample_active_batch(uint32_t count, RNG& rng, EmitRank&& emit_rank) const {
        assert(active_w_total_ > 0.0 && "sample_active_batch called on zero-weight range");
        if (count == 0 || active_w_total_ <= 0.0) return;

        if (should_profile()) {
            auto& ps = profile_stats();
            ++ps.total_sample_batch_calls;
            ps.total_batch_requested_samples += count;
        }

        if (active_same_block_) {
            if (should_profile()) {
                auto& ps = profile_stats();
                ps.total_same_block_samples += count;
                ps.same_block_sample_count += count;
                if (active_same_block_full_) ps.total_full_block_samples += count;
            }
            const Block& block = blocks_[active_lb_];
            if (active_same_block_full_) {
                emit_full_block_samples(block, count, rng, emit_rank);
            } else {
                emit_partial_block_samples(block,
                                           active_left_local_l_,
                                           active_left_local_r_,
                                           active_w_total_,
                                           count,
                                           rng,
                                           emit_rank);
            }
            return;
        }

        uint32_t left_count = 0;
        uint32_t right_count = 0;
        uint32_t middle_count = 0;

        static thread_local std::vector<uint32_t> middle_counts;
        static thread_local std::vector<uint32_t> active_middle_blocks;

        if (middle_counts.size() < blocks_.size()) middle_counts.resize(blocks_.size(), 0u);
        active_middle_blocks.clear();

        for (uint32_t i = 0; i < count; ++i) {
            double z = rng.next_double() * active_w_total_;
            if (active_left_partial_ && active_w_left_ > 0.0 && z < active_w_left_) {
                ++left_count;
                continue;
            }

            z -= active_w_left_;
            if (active_middle_nonempty_ && active_w_mid_ > 0.0 && z < active_w_mid_) {
                ++middle_count;
                continue;
            }

            if (active_right_partial_ && active_w_right_ > 0.0) {
                ++right_count;
            }
        }

        if (middle_count > 0) {
            if (active_middle_single_block_) {
                middle_counts[active_middle_l_] = middle_count;
                active_middle_blocks.push_back(active_middle_l_);
            } else {
                const uint32_t middle_span = active_middle_r_ - active_middle_l_;
                const bool use_middle_temp_alias =
                    mode_ != MiddleSamplerMode::BlockAlias &&
                    middle_count >= MIDDLE_ALIAS_THRESHOLD &&
                    middle_span > 1 &&
                    middle_span <= MIDDLE_ALIAS_MAX_SPAN &&
                    middle_count * 2 >= middle_span;
                if (use_middle_temp_alias) 
                {
                    static thread_local std::vector<double> middle_weights;
                    static thread_local WalkerAlias middle_alias;

                    middle_weights.resize(middle_span);
                    for (uint32_t i = 0; i < middle_span; ++i) {
                        middle_weights[i] = block_weights_[active_middle_l_ + i];
                    }
                    middle_alias.rebuild(middle_weights);

                    if (should_profile()) {
                        auto& ps = profile_stats();
                        ++ps.middle_temp_alias_build_count;
                        ps.middle_temp_alias_total_len += middle_span;
                        ps.middle_temp_alias_total_samples += middle_count;
                    }

                    for (uint32_t i = 0; i < middle_count; ++i) {
                        const uint32_t block_idx = active_middle_l_ +
                            static_cast<uint32_t>(middle_alias.sample(rng));
                        if (middle_counts[block_idx] == 0) active_middle_blocks.push_back(block_idx);
                        ++middle_counts[block_idx];
                    }
                } else {
                    for (uint32_t i = 0; i < middle_count; ++i) {
                        const uint32_t block_idx = sample_middle_block(rng);
                        if (middle_counts[block_idx] == 0) active_middle_blocks.push_back(block_idx);
                        ++middle_counts[block_idx];
                    }
                }
            }
        }

        if (should_profile()) {
            auto& ps = profile_stats();
            ps.total_left_partial_samples += left_count;
            ps.total_right_partial_samples += right_count;
            ps.total_middle_samples += middle_count;
            ps.middle_sample_count += middle_count;
            ps.middle_block_sample_calls += middle_count;
            ps.active_middle_blocks_total += active_middle_blocks.size();
            if (active_middle_blocks.size() > ps.max_active_middle_blocks) {
                ps.max_active_middle_blocks = active_middle_blocks.size();
            }
        }

        if (left_count > 0) {
            emit_partial_block_samples(blocks_[active_lb_],
                                       active_left_local_l_,
                                       active_left_local_r_,
                                       active_w_left_,
                                       left_count,
                                       rng,
                                       emit_rank);
        }

        for (uint32_t block_idx : active_middle_blocks) {
            const uint32_t block_count = middle_counts[block_idx];
            middle_counts[block_idx] = 0;
            emit_full_block_samples(blocks_[block_idx], block_count, rng, emit_rank);
        }

        if (right_count > 0) {
            emit_partial_block_samples(blocks_[active_rb_],
                                       active_right_local_l_,
                                       active_right_local_r_,
                                       active_w_right_,
                                       right_count,
                                       rng,
                                       emit_rank);
        }
    }

    template <class RNG>
    uint32_t sample(uint32_t l, uint32_t r_exclusive, RNG& rng) {
        switch_range(l, r_exclusive);
        return sample_active(rng);
    }

    size_t get_byte_size() const {
        size_t bytes = sizeof(*this);
        bytes += blocks_.capacity() * sizeof(Block);
        for (const auto& block : blocks_) {
            bytes += block.prefix.capacity() * sizeof(double);
            bytes += block.alias.get_byte_size() - sizeof(WalkerAlias);
        }
        bytes += block_weights_.capacity() * sizeof(double);
        bytes += block_prefix_.capacity() * sizeof(double);
        if (block_range_sampler_) bytes += block_range_sampler_->get_byte_size();
        return bytes;
    }
};

class BlockWeightedRangeSamplerAdapter {
private:
    BlockWeightedRangeSampler sampler_;
    uint32_t size_ = 0;

    void validate_half_open(uint32_t l, uint32_t r) const {
        assert(l < r);
        assert(r <= size_);
        if (l >= r || r > size_) {
            throw std::invalid_argument("invalid half-open weighted range");
        }
    }

    void validate_inclusive(uint32_t l, uint32_t r) const {
        assert(l <= r);
        assert(r < size_);
        assert(r != std::numeric_limits<uint32_t>::max());
        if (l > r || r >= size_ || r == std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("invalid inclusive weighted range");
        }
    }

public:
    BlockWeightedRangeSamplerAdapter() = default;

    explicit BlockWeightedRangeSamplerAdapter(
        const std::vector<double>& weights,
        const BlockWeightedRangeSamplerOptions& options = BlockWeightedRangeSamplerOptions{}) {
        build(weights, options);
    }

    void build(const std::vector<double>& weights,
               const BlockWeightedRangeSamplerOptions& options = BlockWeightedRangeSamplerOptions{}) {
        if (weights.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("BlockWeightedRangeSamplerAdapter size exceeds uint32_t range");
        }
        size_ = static_cast<uint32_t>(weights.size());
        sampler_.build(weights, options);
    }

    void switch_range_half_open(uint32_t l, uint32_t r) {
        validate_half_open(l, r);
        sampler_.switch_range(l, r);
    }

    double range_weight_half_open(uint32_t l, uint32_t r) const {
        validate_half_open(l, r);
        return sampler_.range_weight(l, r);
    }

    void switch_range_inclusive(uint32_t l, uint32_t r) {
        validate_inclusive(l, r);
        sampler_.switch_range(l, r + 1u);
    }

    double range_weight_inclusive(uint32_t l, uint32_t r) const {
        validate_inclusive(l, r);
        return sampler_.range_weight(l, r + 1u);
    }

    double get_current_total_weight() const {
        return sampler_.current_total_weight();
    }

    double current_total_weight() const {
        return get_current_total_weight();
    }

    template <class RNG>
    uint32_t sample_active(RNG& rng) const {
        return sampler_.sample_active(rng);
    }

    template <class RNG, class Emit>
    void sample_active_batch(uint32_t count, RNG& rng, Emit&& emit) const {
        sampler_.sample_active_batch(count, rng, emit);
    }

    uint32_t get_block_size() const {
        return sampler_.get_block_size();
    }

    uint32_t size() const {
        return size_;
    }

    size_t get_byte_size() const {
        return sampler_.get_byte_size();
    }
};

#endif // BLOCK_WEIGHTED_RANGE_SAMPLER_HPP
