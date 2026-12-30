#ifndef IRS_BASELINES_WEIGHTED_FIRAS_HPP
#define IRS_BASELINES_WEIGHTED_FIRAS_HPP

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "detail/firas_search_geometry.hpp"
#include "detail/static_wirs_alias_sampler.hpp"

namespace irs::baselines {

// Our weighted adaptation of FIRAS (binary search + Tao's static range sampler).
// Each instance owns its index, random generator and reusable query workspace.
class WeightedFiras : private detail::FirasSearchGeometry {
    using Sampler = detail::StaticWirsAliasSampler;
    using Alias = detail::StaticWirsAlias;
    using Id = std::uint32_t;

    struct Active {
        const Sampler* sampler = nullptr;
        const Id* ids = nullptr;
        Id left = 0, right = 0;
        Sampler::PreparedRange prepared;
    };

    std::vector<Sampler> starts_, ends_;
    Sampler global_;
    std::vector<Candidate> ranges_;
    std::vector<Active> active_;
    std::vector<long double> masses_;
    std::vector<Id> counts_, order_, offsets_, positions_;
    Alias top_;
    Alias::Workspace workspace_;
    std::mt19937_64 rng_;

    void prepare(const Query& q) {
        locate(q, ranges_);
        masses_.clear();
        if (active_.size() < ranges_.size()) active_.resize(ranges_.size());
        for (const auto& range : ranges_) {
            const Sampler* sampler;
            const Id* ids;
            if (range.order == Order::Global) {
                sampler = &global_;
                ids = global_ids_.data();
            } else {
                const auto& node = nodes_[range.node];
                const bool start = range.order == Order::Start;
                sampler = start ? &starts_[range.node] : &ends_[range.node];
                ids = start ? start_ids_.data() + node.start_offset
                            : end_ids_.data() + node.end_offset;
            }
            const long double mass = sampler->range_weight(range.left, range.right);
            if (mass <= 0) continue;
            auto& c = active_[masses_.size()];
            c.sampler = sampler;
            c.ids = ids;
            c.left = range.left;
            c.right = range.right;
            masses_.push_back(mass);
        }
        top_.build(masses_, workspace_);
    }

public:
    WeightedFiras(const std::vector<std::pair<int, int>>& intervals,
                  const std::vector<double>& alpha, std::uint64_t seed = 5489u)
        : FirasSearchGeometry(intervals), starts_(nodes_.size()), ends_(nodes_.size()),
          rng_(seed) {
        if (intervals.size() != alpha.size()) throw std::invalid_argument("weight size mismatch");
        std::vector<double> local;
        auto fill = [&](Sampler& sampler, const std::vector<Id>& pool,
                        std::size_t offset, std::size_t length) {
            local.resize(length);
            for (std::size_t i = 0; i < length; ++i) local[i] = alpha[pool[offset + i]];
            sampler.build(local);
        };
        fill(global_, global_ids_, 0, global_ids_.size());
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            const auto& node = nodes_[i];
            fill(starts_[i], start_ids_, node.start_offset, node.start_len);
            fill(ends_[i], end_ids_, node.end_offset, node.end_len);
        }
    }

    // Draw t IDs independently with replacement. Reusing the workspace requires
    // one sampler instance per concurrent query stream.
    void sample(const std::pair<unsigned int, unsigned int>& q, unsigned int t,
                std::vector<unsigned int>& out) {
        out.clear();
        if (!t) return;
        prepare(q);
        const auto n = masses_.size();
        if (!n) return;
        out.resize(t);
        order_.resize(t);
        positions_.resize(t);
        counts_.assign(n, 0);
        offsets_.resize(n + 1);

        // Batch the categorical draws by candidate, retaining their positions.
        for (Id i = 0; i < t; ++i) {
            order_[i] = top_.sample(rng_);
            ++counts_[order_[i]];
        }
        offsets_[0] = 0;
        for (std::size_t i = 0; i < n; ++i) offsets_[i + 1] = offsets_[i] + counts_[i];
        for (Id i = 0; i < t; ++i) positions_[offsets_[order_[i]]++] = i;

        // Prepare only ranges that were drawn. Scattering the local samples
        // restores the original categorical order without a second shuffle.
        for (std::size_t i = 0, begin = 0; i < n; ++i) {
            if (!counts_[i]) continue;
            auto& c = active_[i];
            c.sampler->prepare(c.left, c.right, c.prepared);
            for (Id j = 0; j < counts_[i]; ++j)
                out[positions_[begin + j]] = c.ids[c.sampler->sample(c.prepared, rng_)];
            begin += counts_[i];
        }
    }

    // Retained index size. Temporary query allocations are excluded.
    std::size_t get_byte_size() const {
        std::size_t bytes = sizeof(*this) + geometry_bytes() + global_.dynamic_bytes();
        bytes += (starts_.capacity() + ends_.capacity()) * sizeof(Sampler);
        for (const auto& s : starts_) bytes += s.dynamic_bytes();
        for (const auto& s : ends_) bytes += s.dynamic_bytes();
        return bytes;
    }
};

} // namespace irs::baselines
#endif // IRS_BASELINES_WEIGHTED_FIRAS_HPP
