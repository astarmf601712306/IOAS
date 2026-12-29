#ifndef IRS_INDEXES_DETAIL_DYNAMIC_BRUTE_SEGMENT_VECTOR_HPP
#define IRS_INDEXES_DETAIL_DYNAMIC_BRUTE_SEGMENT_VECTOR_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "dynamic_bucket_avl.hpp"

namespace irs::indexes::detail {

// Explicit-update dynamic segment sampler.
//
// The logical sampler is a weighted range sampler over coordinate-segment
// items Gamma_i with weight mu_i = |Gamma_i| * beta_i.  This implementation
// stores the sampler as a cache-friendly prefix-sum array over the ordered
// segment sequence.  Updates explicitly refresh the affected suffix and
// recompute the suffix of prefix sums, which is still O(m_v).
class DynamicBruteSegmentVector {
public:
    explicit DynamicBruteSegmentVector(double sentinel = 0.0) : sentinel_(sentinel) {}

    void set_sentinel(double sentinel) {
        sentinel_ = sentinel;
        recompute_gaps_from(0);
        recompute_prefix_from(0);
    }

    double sentinel() const {
        return sentinel_;
    }

    void clear() {
        segments_.clear();
        prefix_mass_.clear();
        total_mass_ = 0.0L;
    }

    bool empty() const {
        return segments_.empty();
    }

    std::size_t size() const {
        return segments_.size();
    }

    long double total_mass() const {
        return total_mass_;
    }

    bool add_endpoint(double coordinate, double beta) {
        if (!(coordinate < sentinel_)) return true;

        const auto pos = lower_bound_index(coordinate);
        const long double delta = static_cast<long double>(beta);
        if (pos < segments_.size() && same_coordinate(segments_[pos].bucket.coordinate, coordinate)) {
            segments_[pos].bucket.endpoint_count += 1;
            segments_[pos].bucket.delta_beta += delta;
            clean_small(segments_[pos].bucket.delta_beta);
            explicit_suffix_refresh(pos, delta);
            recompute_prefix_from(pos);
            return true;
        }

        Segment seg;
        seg.bucket.coordinate = coordinate;
        seg.bucket.endpoint_count = 1;
        seg.bucket.delta_beta = delta;
        seg.cumulative_beta = (pos == 0) ? 0.0L : segments_[pos - 1].cumulative_beta;
        seg.bucket.gap_to_successor =
            ((pos < segments_.size()) ? segments_[pos].bucket.coordinate : sentinel_) - coordinate;

        segments_.insert(segments_.begin() + static_cast<std::ptrdiff_t>(pos), seg);
        if (pos > 0) {
            segments_[pos - 1].bucket.gap_to_successor =
                coordinate - segments_[pos - 1].bucket.coordinate;
        }
        explicit_suffix_refresh(pos, delta);
        recompute_prefix_from(pos == 0 ? 0 : pos - 1);
        return true;
    }

    bool remove_endpoint(double coordinate, double beta) {
        if (!(coordinate < sentinel_)) return true;

        const auto pos = lower_bound_index(coordinate);
        if (pos >= segments_.size() || !same_coordinate(segments_[pos].bucket.coordinate, coordinate) ||
            segments_[pos].bucket.endpoint_count == 0) {
            return false;
        }

        const long double delta = static_cast<long double>(beta);
        explicit_suffix_refresh(pos, -delta);
        if (segments_[pos].bucket.endpoint_count > 1) {
            segments_[pos].bucket.endpoint_count -= 1;
            segments_[pos].bucket.delta_beta -= delta;
            clean_small(segments_[pos].bucket.delta_beta);
            recompute_prefix_from(pos);
            return true;
        }

        if (pos > 0) {
            assert(nearly_equal(segments_[pos - 1].cumulative_beta, segments_[pos].cumulative_beta));
            segments_[pos - 1].bucket.gap_to_successor += segments_[pos].bucket.gap_to_successor;
        }
        segments_.erase(segments_.begin() + static_cast<std::ptrdiff_t>(pos));
        recompute_prefix_from(pos == 0 ? 0 : pos - 1);
        return true;
    }

    void bulk_build(std::vector<DynamicBucketPayload> payloads) {
        std::sort(payloads.begin(), payloads.end(), [](const auto& a, const auto& b) {
            return a.coordinate < b.coordinate;
        });
        bulk_build_sorted(payloads);
    }

    void bulk_build_sorted(std::vector<DynamicBucketPayload>& payloads) {
        clear();

        std::vector<DynamicBucketPayload> grouped;
        grouped.reserve(payloads.size());
        for (const auto& p : payloads) {
            if (!(p.coordinate < sentinel_) || p.endpoint_count == 0) continue;
            if (!grouped.empty() && same_coordinate(grouped.back().coordinate, p.coordinate)) {
                grouped.back().endpoint_count += p.endpoint_count;
                grouped.back().delta_beta += p.delta_beta;
                clean_small(grouped.back().delta_beta);
            } else {
                grouped.push_back(p);
            }
        }

        segments_.reserve(grouped.size());
        long double prefix = 0.0L;
        for (std::size_t i = 0; i < grouped.size(); ++i) {
            const double succ = (i + 1 < grouped.size()) ? grouped[i + 1].coordinate : sentinel_;
            grouped[i].gap_to_successor = succ - grouped[i].coordinate;
            prefix += grouped[i].delta_beta;
            clean_small(prefix);

            Segment seg;
            seg.bucket = grouped[i];
            seg.cumulative_beta = prefix;
            segments_.push_back(seg);
        }
        recompute_prefix_from(0);
        payloads = std::move(grouped);
    }

    const DynamicBucketPayload* find_payload(double coordinate) const {
        const auto pos = lower_bound_index(coordinate);
        if (pos < segments_.size() && same_coordinate(segments_[pos].bucket.coordinate, coordinate)) {
            return &segments_[pos].bucket;
        }
        return nullptr;
    }

    template <typename Fn>
    void for_each_payload(Fn&& fn) const {
        for (const auto& seg : segments_) {
            fn(seg.bucket);
        }
    }

    bool first_coordinate(double& out) const {
        if (segments_.empty()) return false;
        out = segments_.front().bucket.coordinate;
        return true;
    }

    bool successor_coordinate(double coordinate, double& out) const {
        const auto pos = upper_bound_index(coordinate);
        if (pos >= segments_.size()) return false;
        out = segments_[pos].bucket.coordinate;
        return true;
    }

    bool predecessor_or_equal(double coordinate, double& out) const {
        const auto pos = upper_bound_index(coordinate);
        if (pos == 0) return false;
        out = segments_[pos - 1].bucket.coordinate;
        return true;
    }

    bool strict_predecessor(double coordinate, double& out) const {
        const auto pos = lower_bound_index(coordinate);
        if (pos == 0) return false;
        out = segments_[pos - 1].bucket.coordinate;
        return true;
    }

    long double prefix_mass_strict(double coordinate) const {
        return prefix_mass_until(coordinate);
    }

    long double range_mass(double begin_coordinate, double end_coordinate_exclusive) const {
        if (!(begin_coordinate < end_coordinate_exclusive)) return 0.0L;
        const long double right = prefix_mass_strict(end_coordinate_exclusive);
        const long double left = prefix_mass_strict(begin_coordinate);
        return std::max(0.0L, right - left);
    }

    DynamicPreparedBucketRange prepare_range(double begin_coordinate,
                                             double end_coordinate_exclusive) const {
        DynamicPreparedBucketRange out;
        out.begin_coordinate = begin_coordinate;
        out.end_coordinate_exclusive = end_coordinate_exclusive;
        if (!(begin_coordinate < end_coordinate_exclusive)) return out;
        const long double left = prefix_mass_strict(begin_coordinate);
        const long double right = prefix_mass_strict(end_coordinate_exclusive);
        out.base_global_mass = left;
        out.total_mass = std::max(0.0L, right - left);
        return out;
    }

    template <typename RNG>
    double sample_bucket_coordinate(double begin_coordinate,
                                    double end_coordinate_exclusive,
                                    RNG& rng) const {
        return sample_prepared_range(prepare_range(begin_coordinate, end_coordinate_exclusive), rng).coordinate;
    }

    template <typename RNG>
    DynamicBucketSelection sample_prepared_range(const DynamicPreparedBucketRange& range,
                                                 RNG& rng) const {
        if (!(range.total_mass > 0.0L) || segments_.empty()) {
            return DynamicBucketSelection{range.begin_coordinate, 0.0L};
        }
        long double target = range.base_global_mass + draw_dynamic_bucket_mass_target(range.total_mass, rng);
        return sample_selection_by_global_mass(target);
    }

    std::size_t get_byte_size() const {
        return sizeof(*this)
             + segments_.capacity() * sizeof(Segment)
             + prefix_mass_.capacity() * sizeof(long double);
    }

    bool validate(std::string* error = nullptr) const {
        long double prefix = 0.0L;
        long double total = 0.0L;
        for (std::size_t i = 0; i < segments_.size(); ++i) {
            const auto& seg = segments_[i];
            if (!(seg.bucket.coordinate < sentinel_)) {
                if (error) *error = "prefix segment coordinate past sentinel";
                return false;
            }
            if (i > 0 && !(segments_[i - 1].bucket.coordinate < seg.bucket.coordinate)) {
                if (error) *error = "prefix segment order invariant failed";
                return false;
            }
            if (seg.bucket.endpoint_count == 0) {
                if (error) *error = "prefix segment empty endpoint group";
                return false;
            }
            const double succ = (i + 1 < segments_.size()) ? segments_[i + 1].bucket.coordinate : sentinel_;
            const double expected_gap = succ - seg.bucket.coordinate;
            if (!(expected_gap >= 0.0) || !nearly_equal(seg.bucket.gap_to_successor, expected_gap)) {
                if (error) *error = "prefix segment gap invariant failed";
                return false;
            }

            prefix += seg.bucket.delta_beta;
            clean_small(prefix);
            if (!nearly_equal(seg.cumulative_beta, prefix)) {
                if (error) *error = "prefix segment cumulative beta invariant failed";
                return false;
            }
            total += segment_mass(seg);
            if (i >= prefix_mass_.size() || !nearly_equal(prefix_mass_[i], total)) {
                if (error) *error = "prefix segment prefix-mass invariant failed";
                return false;
            }
        }
        if (!nearly_equal(total_mass_, total)) {
            if (error) *error = "prefix segment total mass invariant failed";
            return false;
        }
        return true;
    }

private:
    struct Segment {
        DynamicBucketPayload bucket;
        long double cumulative_beta = 0.0L;
    };

    double sentinel_ = 0.0;
    std::vector<Segment> segments_;
    std::vector<long double> prefix_mass_;
    long double total_mass_ = 0.0L;

    static bool same_coordinate(double a, double b) {
        return a == b;
    }

    static bool nearly_equal(long double a, long double b) {
        const long double scale = std::max({1.0L, std::fabs(a), std::fabs(b)});
        return std::fabs(a - b) <= 1e-12L * scale;
    }

    static void clean_small(long double& value) {
        if (std::fabs(value) < 1e-18L) value = 0.0L;
    }

    std::size_t lower_bound_index(double coordinate) const {
        return static_cast<std::size_t>(
            std::lower_bound(
                segments_.begin(), segments_.end(), coordinate,
                [](const Segment& seg, double value) {
                    return seg.bucket.coordinate < value;
                }) - segments_.begin());
    }

    std::size_t upper_bound_index(double coordinate) const {
        return static_cast<std::size_t>(
            std::upper_bound(
                segments_.begin(), segments_.end(), coordinate,
                [](double value, const Segment& seg) {
                    return value < seg.bucket.coordinate;
                }) - segments_.begin());
    }

    void explicit_suffix_refresh(std::size_t begin, long double delta) {
        if (delta == 0.0L) return;
        for (std::size_t i = begin; i < segments_.size(); ++i) {
            segments_[i].cumulative_beta += delta;
            clean_small(segments_[i].cumulative_beta);
        }
    }

    void recompute_gaps_from(std::size_t begin) {
        if (begin > segments_.size()) return;
        for (std::size_t i = begin; i < segments_.size(); ++i) {
            const double succ = (i + 1 < segments_.size()) ? segments_[i + 1].bucket.coordinate : sentinel_;
            segments_[i].bucket.gap_to_successor = succ - segments_[i].bucket.coordinate;
        }
    }

    double segment_right(const Segment& seg) const {
        return seg.bucket.coordinate + seg.bucket.gap_to_successor;
    }

    long double segment_mass(const Segment& seg) const {
        long double mass = static_cast<long double>(seg.bucket.gap_to_successor) * seg.cumulative_beta;
        clean_small(mass);
        return mass;
    }

    void recompute_prefix_from(std::size_t begin) {
        if (segments_.empty()) {
            prefix_mass_.clear();
            total_mass_ = 0.0L;
            return;
        }
        if (prefix_mass_.size() != segments_.size()) {
            prefix_mass_.resize(segments_.size(), 0.0L);
            begin = 0;
        }
        if (begin > segments_.size()) begin = segments_.size();
        long double prefix = (begin == 0) ? 0.0L : prefix_mass_[begin - 1];
        for (std::size_t i = begin; i < segments_.size(); ++i) {
            prefix += segment_mass(segments_[i]);
            clean_small(prefix);
            prefix_mass_[i] = std::max(0.0L, prefix);
        }
        total_mass_ = prefix_mass_.empty() ? 0.0L : std::max(0.0L, prefix_mass_.back());
    }

    long double prefix_before_index(std::size_t idx) const {
        return (idx == 0 || prefix_mass_.empty()) ? 0.0L : prefix_mass_[idx - 1];
    }

    long double prefix_mass_until(double coordinate) const {
        if (segments_.empty()) return 0.0L;
        const std::size_t pos = upper_bound_index(coordinate);
        if (pos == 0) return 0.0L;

        const std::size_t idx = pos - 1;
        const Segment& seg = segments_[idx];
        if (!(seg.bucket.coordinate < coordinate)) return prefix_before_index(idx);

        long double total = prefix_before_index(idx);
        const double clipped_right = std::min(coordinate, segment_right(seg));
        if (seg.bucket.coordinate < clipped_right) {
            total += (static_cast<long double>(clipped_right) -
                      static_cast<long double>(seg.bucket.coordinate)) *
                     seg.cumulative_beta;
        }
        clean_small(total);
        return std::max(0.0L, total);
    }

    DynamicBucketSelection sample_selection_by_global_mass(long double target) const {
        if (target < 0.0L) target = 0.0L;
        if (!(target < total_mass_)) {
            target = std::nextafter(total_mass_, 0.0L);
        }
        auto it = std::upper_bound(prefix_mass_.begin(), prefix_mass_.end(), target);
        std::size_t idx = static_cast<std::size_t>(it - prefix_mass_.begin());
        if (idx >= segments_.size()) idx = segments_.empty() ? 0 : segments_.size() - 1;
        while (idx < segments_.size() && !(segment_mass(segments_[idx]) > 0.0L)) ++idx;
        if (idx >= segments_.size()) {
            idx = segments_.empty() ? 0 : segments_.size() - 1;
            while (idx > 0 && !(segment_mass(segments_[idx]) > 0.0L)) --idx;
        }
        return DynamicBucketSelection{
            segments_[idx].bucket.coordinate,
            segments_[idx].cumulative_beta
        };
    }
};

} // namespace irs::indexes::detail

#endif // IRS_INDEXES_DETAIL_DYNAMIC_BRUTE_SEGMENT_VECTOR_HPP
