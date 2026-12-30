#ifndef IRS_BASELINES_DETAIL_FIRAS_SEARCH_GEOMETRY_HPP
#define IRS_BASELINES_DETAIL_FIRAS_SEARCH_GEOMETRY_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace irs::baselines::detail {

using std::size_t;
using std::uint32_t;

// Binary-search variant of the FIRAS decomposition for closed intervals.
// For q = [a,b] the two disjoint groups are a <= right < b (a global range)
// and left <= b <= right (a prefix at each node on one stabbing path).
class FirasSearchGeometry {
protected:
    using Interval = std::pair<int, int>;
    using Query = std::pair<unsigned int, unsigned int>;

    // Keep the 40-byte node layout used by the experimental binary-search index.
    struct alignas(8) Node {
        int center = 0;
        int left_child = -1;
        int right_child = -1;
        int left_margin = 0;
        int right_margin = 0;
        uint32_t start_offset = 0, start_len = 0;
        uint32_t end_offset = 0, end_len = 0;
    };

    enum class Order { Global, Start, End };
    struct Candidate {
        int node;
        Order order;
        uint32_t left, right; // half-open range in the corresponding sorted list
    };

    std::vector<Node> nodes_;
    std::vector<uint32_t> global_ids_, start_ids_, end_ids_;

private:
    int root_ = -1;
    std::vector<uint32_t> rights_;
    std::vector<int> starts_, ends_;

    // Partition both orders without re-sorting. An interval is stored at the
    // first center it covers, once in each of that node's two sorted lists.
    int build_tree(const std::vector<Interval>& intervals,
                   std::vector<uint32_t> by_start, std::vector<uint32_t> by_end,
                   std::vector<std::uint8_t>& side) {
        if (by_start.empty()) return -1;
        if (nodes_.size() >= static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("Weighted-FIRAS tree has too many nodes");

        const int id = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        Node& node = nodes_.back();
        node.left_margin = intervals[by_start.front()].first;
        node.right_margin = intervals[by_end.back()].second;
        node.center = node.left_margin +
            static_cast<int>((node.right_margin - node.left_margin + 1LL) / 2);

        enum : std::uint8_t { Left, Right, Here };
        std::vector<uint32_t> left_start, right_start, here_start;
        left_start.reserve(by_start.size() / 2);
        right_start.reserve(by_start.size() / 2);
        here_start.reserve(by_start.size());
        for (uint32_t i : by_start) {
            if (intervals[i].second < node.center) {
                side[i] = Left;
                left_start.push_back(i);
            } else if (intervals[i].first > node.center) {
                side[i] = Right;
                right_start.push_back(i);
            } else {
                side[i] = Here;
                here_start.push_back(i);
            }
        }

        std::vector<uint32_t> left_end, right_end, here_end;
        left_end.reserve(left_start.size());
        right_end.reserve(right_start.size());
        here_end.reserve(here_start.size());
        for (auto it = by_end.rbegin(); it != by_end.rend(); ++it) {
            if (side[*it] == Here) here_end.push_back(*it);
        }
        for (uint32_t i : by_end) {
            if (side[i] == Left) left_end.push_back(i);
            else if (side[i] == Right) right_end.push_back(i);
        }

        // Recursive calls may reallocate nodes_, so reacquire the node by ID.
        const int left = build_tree(intervals, std::move(left_start), std::move(left_end), side);
        const int right = build_tree(intervals, std::move(right_start), std::move(right_end), side);
        Node& current = nodes_[id];
        current.left_child = left;
        current.right_child = right;
        current.start_offset = static_cast<uint32_t>(start_ids_.size());
        current.start_len = static_cast<uint32_t>(here_start.size());
        current.end_offset = static_cast<uint32_t>(end_ids_.size());
        current.end_len = static_cast<uint32_t>(here_end.size());
        start_ids_.insert(start_ids_.end(), here_start.begin(), here_start.end());
        end_ids_.insert(end_ids_.end(), here_end.begin(), here_end.end());
        return id;
    }

protected:
    explicit FirasSearchGeometry(const std::vector<Interval>& intervals) {
        if (intervals.size() > std::numeric_limits<uint32_t>::max())
            throw std::length_error("Weighted-FIRAS interval IDs exceed 32 bits");
        for (const auto& iv : intervals) {
            if (iv.first < 0 || iv.first > iv.second)
                throw std::invalid_argument("invalid Weighted-FIRAS interval");
        }
        const auto n = intervals.size();
        std::vector<uint32_t> by_start(n), by_end(n);
        std::iota(by_start.begin(), by_start.end(), 0u);
        std::iota(by_end.begin(), by_end.end(), 0u);
        std::sort(by_start.begin(), by_start.end(), [&](uint32_t a, uint32_t b) {
            if (intervals[a].first != intervals[b].first)
                return intervals[a].first < intervals[b].first;
            return a < b;
        });
        std::sort(by_end.begin(), by_end.end(), [&](uint32_t a, uint32_t b) {
            if (intervals[a].second != intervals[b].second)
                return intervals[a].second < intervals[b].second;
            return a < b;
        });

        global_ids_ = by_end;
        rights_.reserve(n);
        for (auto id : global_ids_) rights_.push_back(static_cast<uint32_t>(intervals[id].second));
        start_ids_.reserve(n);
        end_ids_.reserve(n);
        nodes_.reserve(n);
        std::vector<std::uint8_t> side(n);
        root_ = build_tree(intervals, std::move(by_start), std::move(by_end), side);
        nodes_.shrink_to_fit();
        starts_.reserve(n);
        ends_.reserve(n);
        for (auto id : start_ids_) starts_.push_back(intervals[id].first);
        for (auto id : end_ids_) ends_.push_back(intervals[id].second);
    }

    void locate(const Query& q, std::vector<Candidate>& ranges) const {
        ranges.clear();
        if (q.first > q.second) return;
        auto rank = [&](uint32_t point) {
            return static_cast<uint32_t>(std::lower_bound(rights_.begin(), rights_.end(), point)
                                         - rights_.begin());
        };
        const uint32_t l = rank(q.first), r = rank(q.second);
        if (l < r) ranges.push_back({-1, Order::Global, l, r});

        if (q.second > static_cast<unsigned int>(std::numeric_limits<int>::max())) return;
        const int point = static_cast<int>(q.second);
        int id = root_;
        while (id >= 0) {
            const Node& node = nodes_[id];
            if (point < node.left_margin || point > node.right_margin) return;
            if (point == node.center) {
                if (node.start_len) ranges.push_back({id, Order::Start, 0, node.start_len});
                return;
            }
            if (point < node.center) {
                const auto first = starts_.begin() + node.start_offset;
                const auto last = std::upper_bound(first, first + node.start_len, point);
                if (last > first)
                    ranges.push_back({id, Order::Start, 0, static_cast<uint32_t>(last - first)});
                id = node.left_child;
            } else {
                const auto first = ends_.begin() + node.end_offset;
                const auto last = std::upper_bound(first, first + node.end_len, point,
                                                   std::greater<int>());
                if (last > first)
                    ranges.push_back({id, Order::End, 0, static_cast<uint32_t>(last - first)});
                id = node.right_child;
            }
        }
    }

    size_t geometry_bytes() const {
        return nodes_.capacity() * sizeof(Node)
            + (global_ids_.capacity() + start_ids_.capacity() + end_ids_.capacity()
               + rights_.capacity()) * sizeof(uint32_t)
            + (starts_.capacity() + ends_.capacity()) * sizeof(int);
    }
};

} // namespace irs::baselines::detail
#endif // IRS_BASELINES_DETAIL_FIRAS_SEARCH_GEOMETRY_HPP
