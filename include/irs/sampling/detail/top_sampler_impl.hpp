#ifndef IRS_SAMPLING_DETAIL_TOP_SAMPLER_IMPL_HPP
#define IRS_SAMPLING_DETAIL_TOP_SAMPLER_IMPL_HPP

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "sampler_impl.hpp"

namespace irs::sampling {

enum class TopSamplerMode {
    Alias,
    MultinomialCounts
};

inline uint32_t count_positive_weights(const std::vector<double>& weights);

static constexpr uint32_t MULTINOMIAL_MIN_SAMPLES_PER_POSITIVE_CANDIDATE = 32;

template <class T, class RNG>
inline void random_permute_samples(std::vector<T>& output, RNG& rng) {
    for (std::size_t i = output.size(); i > 1; --i) {
        const std::size_t j = static_cast<std::size_t>(
            rng.bounded_u64(static_cast<std::uint64_t>(i)));
        std::swap(output[i - 1], output[j]);
    }
}

inline bool should_use_multinomial_counts(TopSamplerMode mode,
                                          uint32_t sample_count,
                                          uint32_t positive_candidate_count) {
    return mode == TopSamplerMode::MultinomialCounts &&
           positive_candidate_count > 0 &&
           static_cast<uint64_t>(sample_count) >=
               static_cast<uint64_t>(MULTINOMIAL_MIN_SAMPLES_PER_POSITIVE_CANDIDATE) *
               static_cast<uint64_t>(positive_candidate_count);
}

inline bool should_use_multinomial_counts(TopSamplerMode mode,
                                          uint32_t sample_count,
                                          const std::vector<double>& weights) {
    return should_use_multinomial_counts(mode, sample_count, count_positive_weights(weights));
}

struct TopSamplerProfileStats {
    uint64_t alias_query_count = 0;
    uint64_t multinomial_query_count = 0;
    uint64_t candidate_count = 0;
    uint64_t positive_candidate_count = 0;
    uint64_t top_alias_build_time_ns = 0;
    uint64_t top_alias_draw_time_ns = 0;
    uint64_t multinomial_count_time_ns = 0;
    uint64_t binomial_draw_count = 0;
    uint64_t active_candidate_count = 0;
    uint64_t local_sampling_time_ns = 0;
    uint64_t total_sampling_time_ns = 0;
};

class TopSamplerProfiler {
public:
    static void set_enabled(bool enabled) { enabled_flag() = enabled; }
    static bool enabled() { return enabled_flag(); }
    static void reset() { stats_ref() = TopSamplerProfileStats{}; }
    static TopSamplerProfileStats stats() { return stats_ref(); }
    static TopSamplerProfileStats& mutable_stats() { return stats_ref(); }

private:
    static bool& enabled_flag() {
        static bool enabled = false;
        return enabled;
    }

    static TopSamplerProfileStats& stats_ref() {
        static TopSamplerProfileStats stats;
        return stats;
    }
};

class TopSamplerTimer {
public:
    explicit TopSamplerTimer(uint64_t& target)
        : target_(target), enabled_(TopSamplerProfiler::enabled()) {
        if (enabled_) {
            start_ = std::chrono::high_resolution_clock::now();
        }
    }

    ~TopSamplerTimer() {
        if (!enabled_) return;
        const auto end = std::chrono::high_resolution_clock::now();
        target_ += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
    }

private:
    uint64_t& target_;
    bool enabled_;
    std::chrono::high_resolution_clock::time_point start_{};
};

template <class RNG>
class XoroshiroUniform32Adapter {
public:
    using result_type = uint32_t;

    explicit XoroshiroUniform32Adapter(RNG& rng) : rng_(rng) {}

    static constexpr result_type min() { return std::numeric_limits<result_type>::min(); }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    result_type operator()() { return rng_.next_u32(); }

private:
    RNG& rng_;
};

template <class RNG>
uint32_t draw_binomial(uint32_t n, long double p, RNG& rng) {
    if (n == 0) return 0;
    if (p <= 0.0L) return 0;
    if (p >= 1.0L) return n;
    const double p_double = static_cast<double>(std::max<long double>(0.0L, std::min<long double>(1.0L, p)));
    std::binomial_distribution<uint32_t> dist(n, p_double);
    XoroshiroUniform32Adapter<RNG> adapter(rng);
    return dist(adapter);
}

inline long double positive_weight_sum(const std::vector<double>& weights) {
    long double total = 0.0L;
    for (double w : weights) {
        if (w > 0.0) total += static_cast<long double>(w);
    }
    return total;
}

inline uint32_t count_positive_weights(const std::vector<double>& weights) {
    uint32_t count = 0;
    for (double w : weights) {
        if (w > 0.0) ++count;
    }
    return count;
}

inline void record_alias_top_sampler_query(const std::vector<double>& weights,
                                           uint32_t active_count) {
    if (!TopSamplerProfiler::enabled()) return;
    auto& stats = TopSamplerProfiler::mutable_stats();
    ++stats.alias_query_count;
    stats.candidate_count += weights.size();
    stats.positive_candidate_count += count_positive_weights(weights);
    stats.active_candidate_count += active_count;
}

template <class RNG>
void generate_multinomial_counts(const std::vector<double>& weights,
                                 uint32_t sample_count,
                                 RNG& rng,
                                 std::vector<uint32_t>& counts,
                                 std::vector<uint32_t>& active) {
    const size_t m = weights.size();
    if (counts.size() < m) counts.resize(m, 0u);
    for (size_t i = 0; i < m; ++i) counts[i] = 0u;
    active.clear();
    if (m == 0 || sample_count == 0) return;

    TopSamplerTimer timer(TopSamplerProfiler::mutable_stats().multinomial_count_time_ns);
    if (TopSamplerProfiler::enabled()) {
        auto& stats = TopSamplerProfiler::mutable_stats();
        ++stats.multinomial_query_count;
        stats.candidate_count += m;
    }

    uint32_t positive_remaining = 0;
    long double remaining_weight = 0.0L;
    for (double w : weights) {
        if (w > 0.0) {
            ++positive_remaining;
            remaining_weight += static_cast<long double>(w);
        }
    }

    if (TopSamplerProfiler::enabled()) {
        TopSamplerProfiler::mutable_stats().positive_candidate_count += positive_remaining;
    }

    if (positive_remaining == 0 || remaining_weight <= 0.0L) {
        return;
    }

    uint32_t remaining_t = sample_count;
    for (size_t i = 0; i < m && remaining_t > 0; ++i) {
        const double w_double = weights[i];
        if (w_double <= 0.0) continue;

        const long double w = static_cast<long double>(w_double);
        --positive_remaining;

        uint32_t c = 0;
        if (positive_remaining == 0) {
            c = remaining_t;
        } else {
            long double p = (remaining_weight > 0.0L) ? (w / remaining_weight) : 0.0L;
            if (p < 0.0L) p = 0.0L;
            if (p > 1.0L) p = 1.0L;
            c = draw_binomial(remaining_t, p, rng);
            if (TopSamplerProfiler::enabled()) ++TopSamplerProfiler::mutable_stats().binomial_draw_count;
            if (c > remaining_t) c = remaining_t;
        }

        if (c > 0) {
            counts[i] = c;
            active.push_back(static_cast<uint32_t>(i));
            remaining_t -= c;
        }

        remaining_weight -= w;
        if (remaining_weight < 0.0L) remaining_weight = 0.0L;
    }

    if (TopSamplerProfiler::enabled()) {
        TopSamplerProfiler::mutable_stats().active_candidate_count += active.size();
    }
}

} // namespace irs::sampling

#endif // IRS_SAMPLING_DETAIL_TOP_SAMPLER_IMPL_HPP
