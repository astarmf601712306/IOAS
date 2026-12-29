#ifndef SAMPLER_HPP
#define SAMPLER_HPP

#include <vector>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <memory>
#include <cstdint>
#include <cmath>
#include <limits>
#include <cassert>
#include <array>

// =========================================================
// 1. Fast standalone RNG.
// =========================================================
struct Xoroshiro128Plus {
    uint64_t s[2];
    
    static constexpr double NORM_DOUBLE = 1.0 / (1ULL << 53);

    Xoroshiro128Plus() {
        std::random_device rd;
        seed(rd()); 
    }
    
    explicit Xoroshiro128Plus(uint64_t seed_val) {
        seed(seed_val);
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
    
    inline uint64_t next() {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = s0 + s1;
        s1 ^= s0;
        s[0] = rotl(s0, 24) ^ s1 ^ (s1 << 16);
        s[1] = rotl(s1, 37);
        return result;
    }
    
    void seed(uint64_t seed_val) {
        s[0] = seed_val;
        s[1] = seed_val;
        if (s[0] == 0 && s[1] == 0) s[0] = 1;
        for (int i = 0; i < 10; ++i) next();
    }

    // 32-bit random value. This is useful for fast bounded integers and alias thresholds.
    inline uint32_t next_u32() {
        return static_cast<uint32_t>(next() >> 32);
    }

    // Generate a value in [0, n-1].
    // Most arrays in this project have size <= 2^32. In that common case we use
    // Lemire-style 32x32->64 multiply-high with rejection for exact bounded sampling.
    inline uint32_t bounded_u32(uint32_t bound) {
        if (bound <= 1) return 0;
        if ((bound & (bound - 1)) == 0) {
            return next_u32() & (bound - 1);
        }

        const uint32_t threshold = uint32_t(-bound) % bound;
        return bounded_u32_precomputed(bound, threshold);
    }

    inline uint32_t bounded_u32_precomputed(uint32_t bound, uint32_t threshold) {
        uint64_t x = uint64_t(next_u32()) * uint64_t(bound);
        uint32_t l = static_cast<uint32_t>(x);
        while (l < threshold) {
            x = uint64_t(next_u32()) * uint64_t(bound);
            l = static_cast<uint32_t>(x);
        }
        return static_cast<uint32_t>(x >> 32);
    }

    inline uint64_t bounded_u64(uint64_t bound) {
        if (bound <= 1) return 0;
        if ((bound & (bound - 1)) == 0) {
            return next() & (bound - 1);
        }

        const uint64_t threshold = uint64_t(-bound) % bound;
        unsigned __int128 x = static_cast<unsigned __int128>(next()) * bound;
        uint64_t l = static_cast<uint64_t>(x);
        while (l < threshold) {
            x = static_cast<unsigned __int128>(next()) * bound;
            l = static_cast<uint64_t>(x);
        }
        return static_cast<uint64_t>(x >> 64);
    }

    inline size_t next_int(size_t n) {
        if (n <= 1) return 0;
        if (n <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            return static_cast<size_t>(bounded_u32(static_cast<uint32_t>(n)));
        }
        return static_cast<size_t>(bounded_u64(static_cast<uint64_t>(n)));
    }

    // Generate a value in [0.0, 1.0).
    inline double next_double() {
        return (next() >> 11) * NORM_DOUBLE;
    }
};

// =========================================================
// 2. Walker alias sampler.
// =========================================================
class WalkerAlias 
{
private:
    struct AliasPair 
    {
        // threshold = floor(prob * 2^32). Using an integer threshold avoids
        // generating a double for every alias sample and shrinks the alias table.
        uint32_t threshold = 0;
        int alias = 0;
    };
    
    std::vector<AliasPair> table_;
    
    // Reuse build buffers to avoid repeated allocations.
    std::vector<double> scaled_probs_;
    std::vector<size_t> small_;
    std::vector<size_t> large_;
    
    static constexpr double eps = 1e-10;

    static Xoroshiro128Plus& get_thread_local_rng() 
    {
        static thread_local Xoroshiro128Plus rng;
        return rng;
    }

public:
    WalkerAlias() = default;

    explicit WalkerAlias(const std::vector<double>& weights) 
    {
        rebuild(weights);
    }

    // Rebuild while reusing allocated memory.
    void rebuild(const std::vector<double>& weights) 
    {
        if (weights.empty()) {
            table_.clear();
            scaled_probs_.clear();
            small_.clear();
            large_.clear();
            return;
        }

        size_t n = weights.size();

        // Resize to the current table size; thread-local aliases may otherwise keep stale columns.
        table_.resize(n);
        scaled_probs_.resize(n);
        if (small_.capacity() < n) small_.reserve(n);
        if (large_.capacity() < n) large_.reserve(n);

        small_.clear(); 
        large_.clear();

        double sum = 0.0;
        for (double p : weights) {
            if (p > 0.0) sum += p;
        }
        if (sum <= 0.0) {
            table_.clear();
            return;
        }

        double inv_sum = n / sum;
        for (size_t i = 0; i < n; ++i) {
            scaled_probs_[i] = weights[i] * inv_sum;
            if (scaled_probs_[i] < 1.0 - eps) small_.push_back(i);
            else large_.push_back(i);
        }

        while (!small_.empty() && !large_.empty()) {
            size_t less = small_.back(); small_.pop_back();
            size_t more = large_.back(); large_.pop_back();

            const double p = scaled_probs_[less];
            table_[less].threshold = (p >= 1.0) ? std::numeric_limits<uint32_t>::max()
                                                : static_cast<uint32_t>(p * 4294967296.0);
            table_[less].alias = static_cast<int>(more);

            scaled_probs_[more] = scaled_probs_[more] - (1.0 - scaled_probs_[less]);

            if (scaled_probs_[more] < 1.0 - eps) small_.push_back(more);
            else large_.push_back(more);
        }

        while (!large_.empty()) {
            size_t idx = large_.back(); large_.pop_back();
            table_[idx].threshold = std::numeric_limits<uint32_t>::max(); 
            table_[idx].alias = static_cast<int>(idx);
        }
        while (!small_.empty()) {
            size_t idx = small_.back(); small_.pop_back();
            table_[idx].threshold = std::numeric_limits<uint32_t>::max(); 
            table_[idx].alias = static_cast<int>(idx);
        }
    }

    void release_build_storage()
    {
        std::vector<double>().swap(scaled_probs_);
        std::vector<size_t>().swap(small_);
        std::vector<size_t>().swap(large_);
    }
    // -----------------------------------------------------
    // Mode A: dependency-injected RNG for integrated hot paths.
    // -----------------------------------------------------
    template<typename RNG>
    inline int sample(RNG& rng) const {
        const size_t n = table_.size();
        if (n == 0) return 0;
        if (n == 1) return 0;
        size_t col = rng.next_int(n);
        const uint32_t threshold = table_[col].threshold;
        if (threshold == std::numeric_limits<uint32_t>::max()) return static_cast<int>(col);
        return (rng.next_u32() < threshold) ? static_cast<int>(col) : table_[col].alias;
    }

    template<typename RNG, typename Emit>
    inline void sample_many(size_t count, RNG& rng, Emit&& emit) const {
        if (count == 0) return;

        const size_t n = table_.size();
        if (n == 0) return;
        if (n == 1) {
            for (size_t i = 0; i < count; ++i) emit(0);
            return;
        }

        const AliasPair* table = table_.data();
        if (n <= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            const uint32_t bound = static_cast<uint32_t>(n);
            const uint32_t col_threshold = uint32_t(-bound) % bound;

            for (size_t i = 0; i < count; ++i) {
                const uint32_t col = rng.bounded_u32_precomputed(bound, col_threshold);
                const AliasPair& e = table[col];

                if (e.threshold == std::numeric_limits<uint32_t>::max()) {
                    emit(static_cast<int>(col));
                } else {
                    emit((rng.next_u32() < e.threshold) ? static_cast<int>(col) : e.alias);
                }
            }
        } else {
            for (size_t i = 0; i < count; ++i) {
                const size_t col = rng.next_int(n);
                const AliasPair& e = table[col];

                if (e.threshold == std::numeric_limits<uint32_t>::max()) {
                    emit(static_cast<int>(col));
                } else {
                    emit((rng.next_u32() < e.threshold) ? static_cast<int>(col) : e.alias);
                }
            }
        }
    }

    template<typename RNG>
    std::vector<int> sample_batch(size_t count, RNG& rng) const {
        std::vector<int> res; res.reserve(count);
        for(size_t i=0; i<count; ++i) res.push_back(sample(rng));
        return res;
    }

    // -----------------------------------------------------
    // Mode B: standalone convenience mode.
    // Use a thread-local default RNG when no external RNG is provided.
    // -----------------------------------------------------
    inline int sample() const {
        return sample(get_thread_local_rng());
    }

    std::vector<int> sample_batch(size_t count) const {
        return sample_batch(count, get_thread_local_rng());
    }

    // -----------------------------------------------------

    size_t size() const { return table_.size(); }
    bool empty() const { return table_.empty(); }
    
    // Allow callers to reset the default RNG seed.
    static void seed(uint64_t val) {
        get_thread_local_rng().seed(val);
    }
    size_t get_byte_size() const 
    {
        size_t bytes = sizeof(*this);
        bytes += table_.capacity() * sizeof(AliasPair);
        bytes += scaled_probs_.capacity() * sizeof(double);
        bytes += small_.capacity() * sizeof(size_t);
        bytes += large_.capacity() * sizeof(size_t);
        return bytes;
    }

};
// =========================================================

// =========================================================
// 3. FenwickPrefixWalkerAlias
//    Fenwick/BIT prefix decomposition for prefix weighted sampling.
//    Suitable for weighted sampling over prefix ranges [0, k-1].
//    switch_prefix(k): O(log n); sample(): O(1).
// =========================================================
class FenwickPrefixWalkerAlias
{
private:
    struct Block
    {
        int left_start = 0;       // 0-based start position of this Fenwick block
        double weight_sum = 0.0;
        WalkerAlias alias_block;
    };

    std::vector<Block> blocks_;            // 1-based: blocks_[i] covers [i-lowbit(i), i-1] in 0-based index
    std::vector<double> prefix_weights_;   // prefix_weights_[k] = sum weights[0 .. k-1]
    size_t data_size_ = 0;

    WalkerAlias current_temp_walker_;
    std::vector<int> current_cover_indices_;
    std::vector<double> current_cover_weights_;

    int current_k_ = -1;
    bool has_active_walker_ = false;
    double current_total_weight_ = 0.0;
    int direct_block_idx_ = -1; // fast path when a prefix is covered by one Fenwick block

    mutable Xoroshiro128Plus rng_;

    static inline int lowbit(int x) { return x & -x; }

public:
    FenwickPrefixWalkerAlias() = default;

    explicit FenwickPrefixWalkerAlias(const std::vector<double>& weights)
    {
        build(weights);
    }

    void build(const std::vector<double>& weights)
    {
        data_size_ = weights.size();
        blocks_.clear();
        prefix_weights_.clear();
        current_cover_indices_.clear();
        current_cover_weights_.clear();
        current_k_ = -1;
        has_active_walker_ = false;
        current_total_weight_ = 0.0;
        direct_block_idx_ = -1;

        prefix_weights_.resize(data_size_ + 1, 0.0);
        for (size_t i = 0; i < data_size_; ++i) {
            prefix_weights_[i + 1] = prefix_weights_[i] + ((weights[i] > 0.0) ? weights[i] : 0.0);
        }

        blocks_.resize(data_size_ + 1); // index 0 unused

        // Fenwick block i covers 1-based [i-lowbit(i)+1, i], i.e. 0-based [i-lowbit(i), i-1]
        for (size_t i = 1; i <= data_size_; ++i)
        {
            int len = lowbit(static_cast<int>(i));
            int start0 = static_cast<int>(i) - len;
            blocks_[i].left_start = start0;

            double sum = prefix_weights_[i] - prefix_weights_[start0];
            blocks_[i].weight_sum = sum;

            if (sum > 0.0)
            {
                std::vector<double> local_weights;
                local_weights.reserve(len);
                for (int j = 0; j < len; ++j) {
                    double w = weights[start0 + j];
                    local_weights.push_back(w > 0.0 ? w : 0.0);
                }
                blocks_[i].alias_block.rebuild(local_weights);
                blocks_[i].alias_block.release_build_storage();
            }
        }
        blocks_.shrink_to_fit();
        prefix_weights_.shrink_to_fit();
        std::vector<int>().swap(current_cover_indices_);
        std::vector<double>().swap(current_cover_weights_);
        current_temp_walker_.release_build_storage();
    }

    // Activate prefix range [0, k-1]; k is the number of elements.
    void switch_prefix(int k)
    {
        if (k < 0 || k > static_cast<int>(data_size_)) {
            throw std::invalid_argument("Invalid prefix length");
        }
        if (has_active_walker_ && current_k_ == k) return;

        current_cover_indices_.clear();
        current_cover_weights_.clear();
        current_total_weight_ = 0.0;
        direct_block_idx_ = -1;

        int p = k;
        while (p > 0)
        {
            const Block& b = blocks_[p];
            if (b.weight_sum > 0.0) {
                current_cover_indices_.push_back(p);
                current_cover_weights_.push_back(b.weight_sum);
                current_total_weight_ += b.weight_sum;
            }
            p -= lowbit(p);
        }

        current_k_ = k;

        if (current_total_weight_ <= 0.0 || current_cover_indices_.empty()) {
            has_active_walker_ = false;
            return;
        }

        // Fast path: when the prefix is represented by one Fenwick block, avoid
        // rebuilding and sampling the temporary alias over cover blocks.
        if (current_cover_indices_.size() == 1) {
            direct_block_idx_ = current_cover_indices_[0];
            has_active_walker_ = true;
            return;
        }

        current_temp_walker_.rebuild(current_cover_weights_);
        has_active_walker_ = true;
    }

    double get_current_total_weight() const
    {
        return has_active_walker_ ? current_total_weight_ : 0.0;
    }

    double get_prefix_weight(int k) const
    {
        if (k <= 0) return 0.0;
        if (k >= static_cast<int>(prefix_weights_.size())) return prefix_weights_.back();
        return prefix_weights_[k];
    }

    template<typename RNG>
    inline int sample(RNG& rng) const
    {
        if (!has_active_walker_) return 0;
        int block_idx = direct_block_idx_;
        if (block_idx < 0) {
            int cover_pos = current_temp_walker_.sample(rng);
            block_idx = current_cover_indices_[cover_pos];
        }
        const Block& b = blocks_[block_idx];
        int local_idx = b.alias_block.sample(rng);
        return b.left_start + local_idx;
    }

    inline int sample()
    {
        return sample(rng_);
    }

    int sample_prefix(int k)
    {
        switch_prefix(k);
        return sample(rng_);
    }

    void reset_rng(uint64_t seed) { rng_.seed(seed); }
    size_t size() const { return data_size_; }
    bool empty() const { return data_size_ == 0; }

    size_t get_byte_size() const
    {
        size_t bytes = sizeof(*this);
        bytes += blocks_.capacity() * sizeof(Block);
        for (const auto& b : blocks_) {
            bytes += b.alias_block.get_byte_size() - sizeof(WalkerAlias);
        }
        bytes += prefix_weights_.capacity() * sizeof(double);
        bytes += current_cover_indices_.capacity() * sizeof(int);
        bytes += current_cover_weights_.capacity() * sizeof(double);
        bytes += current_temp_walker_.get_byte_size() - sizeof(WalkerAlias);
        return bytes;
    }
};

// =========================================================
// 3b. PreparedFenwickPrefixSampler
//     Precomputes shared Fenwick-prefix states so sample_prefix(k) is O(1)
//     instead of switch_prefix(k)=O(log n) followed by O(1) sampling.
//
//     The structure is two-level:
//       - outer prepared prefixes over block totals;
//       - inner prepared prefixes inside each block.
//     With block size Theta(log n), the retained prefix-state storage is
//     O(n log log n), while each prefix sample is exact and O(1).
// =========================================================
class PreparedFenwickPrefixSampler
{
private:
    static constexpr uint32_t MAX_PREFIX_COVER = 64;

    struct CompactAliasEntry {
        uint32_t threshold = 0;
        uint32_t alias = 0;
    };

    static_assert(sizeof(CompactAliasEntry) == 8, "Compact alias entry must stay 8 bytes");

    struct FenwickChunk {
        uint32_t start = 0;
        uint32_t len = 0;
        double weight_sum = 0.0;
        WalkerAlias alias;
    };

    struct PrefixState {
        uint32_t cover_offset = 0;
        uint32_t alias_offset = 0;
        uint32_t len = 0;
        uint32_t direct_chunk = std::numeric_limits<uint32_t>::max();
        double total_weight = 0.0;
    };

    struct StackPrefixCover {
        uint32_t len = 0;
        uint32_t direct_pos = std::numeric_limits<uint32_t>::max();
        double total_weight = 0.0;
        std::array<uint32_t, MAX_PREFIX_COVER> chunk_indices{};
        std::array<CompactAliasEntry, MAX_PREFIX_COVER> alias{};
    };

    struct InnerBlock {
        uint32_t start = 0;
        uint32_t end = 0;
        double total_weight = 0.0;
        WalkerAlias full_alias;
        std::vector<double> prefix_weights;
        std::vector<FenwickChunk> chunks;       // 1-based Fenwick chunks.
        std::vector<PrefixState> states;        // states[k] samples prefix [0,k).
        std::vector<uint32_t> cover_pool;
        std::vector<CompactAliasEntry> alias_pool;
    };

    std::vector<InnerBlock> blocks_;
    std::vector<double> prefix_weights_;        // prefix_weights_[k] = sum weights[0..k)
    std::vector<double> block_prefix_weights_;  // block prefix over block totals.
    std::vector<FenwickChunk> outer_chunks_;     // 1-based Fenwick chunks over blocks.
    std::vector<PrefixState> outer_states_;      // states[q] samples block prefix [0,q).
    std::vector<uint32_t> outer_cover_pool_;
    std::vector<CompactAliasEntry> outer_alias_pool_;
    uint32_t data_size_ = 0;
    uint32_t block_size_ = 1;

    static inline uint32_t lowbit(uint32_t x) {
        return x & (~x + 1u);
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

    static uint32_t choose_adaptive_block_size(uint64_t n) {
        if (n <= 1) return 1;
        const double lg = std::log2(static_cast<double>(n));
        uint64_t raw = static_cast<uint64_t>(std::ceil(32.0 * lg));
        if (raw < 1) raw = 1;
        const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (raw > max_u32) raw = max_u32;
        return next_power_of_two_u32(static_cast<uint32_t>(raw));
    }

    static double positive_weight(double w) {
        return (w > 0.0) ? w : 0.0;
    }

    static uint32_t checked_u32(size_t value) {
        if (value > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("PreparedFenwickPrefixSampler size exceeds uint32_t");
        }
        return static_cast<uint32_t>(value);
    }

    static void append_compact_alias(const std::vector<double>& weights,
                                     std::vector<CompactAliasEntry>& alias_pool,
                                     std::vector<double>& scaled,
                                     std::vector<uint32_t>& small,
                                     std::vector<uint32_t>& large) {
        const uint32_t n = checked_u32(weights.size());
        if (n == 0) return;

        const uint32_t offset = checked_u32(alias_pool.size());
        alias_pool.resize(static_cast<size_t>(offset) + n);
        scaled.resize(n);
        small.clear();
        large.clear();
        if (small.capacity() < n) small.reserve(n);
        if (large.capacity() < n) large.reserve(n);

        double sum = 0.0;
        for (double w : weights) {
            if (w > 0.0) sum += w;
        }
        if (sum <= 0.0) {
            for (uint32_t i = 0; i < n; ++i) {
                alias_pool[offset + i] = {0u, i};
            }
            return;
        }

        const double inv_sum = static_cast<double>(n) / sum;
        constexpr double eps = 1e-10;
        for (uint32_t i = 0; i < n; ++i) {
            scaled[i] = positive_weight(weights[i]) * inv_sum;
            if (scaled[i] < 1.0 - eps) small.push_back(i);
            else large.push_back(i);
        }

        while (!small.empty() && !large.empty()) {
            const uint32_t less = small.back();
            small.pop_back();
            const uint32_t more = large.back();
            large.pop_back();

            const double p = scaled[less];
            alias_pool[offset + less].threshold =
                (p >= 1.0) ? std::numeric_limits<uint32_t>::max()
                           : static_cast<uint32_t>(p * 4294967296.0);
            alias_pool[offset + less].alias = more;

            scaled[more] = scaled[more] - (1.0 - scaled[less]);
            if (scaled[more] < 1.0 - eps) small.push_back(more);
            else large.push_back(more);
        }

        while (!large.empty()) {
            const uint32_t idx = large.back();
            large.pop_back();
            alias_pool[offset + idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
        while (!small.empty()) {
            const uint32_t idx = small.back();
            small.pop_back();
            alias_pool[offset + idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
    }

    static void build_fenwick_chunks(const std::vector<double>& weights,
                                     uint32_t offset,
                                     uint32_t len,
                                     std::vector<FenwickChunk>& chunks) {
        chunks.clear();
        chunks.resize(static_cast<size_t>(len) + 1);
        for (uint32_t i = 1; i <= len; ++i) {
            const uint32_t chunk_len = lowbit(i);
            const uint32_t start = i - chunk_len;
            FenwickChunk& chunk = chunks[i];
            chunk.start = start;
            chunk.len = chunk_len;

            std::vector<double> local_weights;
            local_weights.reserve(chunk_len);
            double total = 0.0;
            for (uint32_t j = 0; j < chunk_len; ++j) {
                const double w = positive_weight(weights[offset + start + j]);
                total += w;
                local_weights.push_back(w);
            }
            chunk.weight_sum = total;
            if (total > 0.0) {
                chunk.alias.rebuild(local_weights);
                chunk.alias.release_build_storage();
            }
        }
        chunks.shrink_to_fit();
    }

    static void build_prefix_states(const std::vector<FenwickChunk>& chunks,
                                    uint32_t len,
                                    std::vector<PrefixState>& states,
                                    std::vector<uint32_t>& cover_pool,
                                    std::vector<CompactAliasEntry>& alias_pool) {
        states.clear();
        cover_pool.clear();
        alias_pool.clear();
        states.resize(static_cast<size_t>(len) + 1);

        std::vector<double> cover_weights;
        std::vector<double> scaled;
        std::vector<uint32_t> small;
        std::vector<uint32_t> large;
        cover_weights.reserve(32);

        for (uint32_t k = 1; k <= len; ++k) {
            PrefixState& state = states[k];
            state.cover_offset = checked_u32(cover_pool.size());
            state.alias_offset = checked_u32(alias_pool.size());
            state.direct_chunk = std::numeric_limits<uint32_t>::max();
            state.total_weight = 0.0;

            cover_weights.clear();
            uint32_t p = k;
            while (p > 0) {
                const FenwickChunk& chunk = chunks[p];
                if (chunk.weight_sum > 0.0) {
                    cover_pool.push_back(p);
                    cover_weights.push_back(chunk.weight_sum);
                    state.total_weight += chunk.weight_sum;
                }
                p -= lowbit(p);
            }

            state.len = checked_u32(cover_weights.size());
            if (state.len == 1) {
                state.direct_chunk = cover_pool[state.cover_offset];
            } else if (state.len > 1) {
                state.alias_offset = checked_u32(alias_pool.size());
                append_compact_alias(cover_weights, alias_pool, scaled, small, large);
            }
        }

        states.shrink_to_fit();
        cover_pool.shrink_to_fit();
        alias_pool.shrink_to_fit();
    }

    static StackPrefixCover build_stack_prefix_cover(const std::vector<FenwickChunk>& chunks,
                                                     uint32_t len) {
        StackPrefixCover cover;
        std::array<double, MAX_PREFIX_COVER> weights{};
        std::array<double, MAX_PREFIX_COVER> scaled{};
        std::array<uint32_t, MAX_PREFIX_COVER> small{};
        std::array<uint32_t, MAX_PREFIX_COVER> large{};

        uint32_t p = len;
        while (p > 0) {
            const FenwickChunk& chunk = chunks[p];
            if (chunk.weight_sum > 0.0) {
                assert(cover.len < MAX_PREFIX_COVER);
                cover.chunk_indices[cover.len] = p;
                weights[cover.len] = chunk.weight_sum;
                cover.total_weight += chunk.weight_sum;
                ++cover.len;
            }
            p -= lowbit(p);
        }

        if (cover.len == 1) {
            cover.direct_pos = 0;
            return cover;
        }
        if (cover.len <= 1 || cover.total_weight <= 0.0) {
            return cover;
        }

        const double inv_sum = static_cast<double>(cover.len) / cover.total_weight;
        uint32_t small_len = 0;
        uint32_t large_len = 0;
        constexpr double eps = 1e-10;

        for (uint32_t i = 0; i < cover.len; ++i) {
            scaled[i] = weights[i] * inv_sum;
            if (scaled[i] < 1.0 - eps) small[small_len++] = i;
            else large[large_len++] = i;
        }

        while (small_len > 0 && large_len > 0) {
            const uint32_t less = small[--small_len];
            const uint32_t more = large[--large_len];

            const double p_scaled = scaled[less];
            cover.alias[less].threshold =
                (p_scaled >= 1.0) ? std::numeric_limits<uint32_t>::max()
                                  : static_cast<uint32_t>(p_scaled * 4294967296.0);
            cover.alias[less].alias = more;

            scaled[more] = scaled[more] - (1.0 - scaled[less]);
            if (scaled[more] < 1.0 - eps) small[small_len++] = more;
            else large[large_len++] = more;
        }

        while (large_len > 0) {
            const uint32_t idx = large[--large_len];
            cover.alias[idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
        while (small_len > 0) {
            const uint32_t idx = small[--small_len];
            cover.alias[idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }

        return cover;
    }

    template <class RNG>
    static uint32_t sample_chunk_from_state(const PrefixState& state,
                                            const std::vector<uint32_t>& cover_pool,
                                            const std::vector<CompactAliasEntry>& alias_pool,
                                            RNG& rng) {
        assert(state.total_weight > 0.0 && state.len > 0);
        if (state.direct_chunk != std::numeric_limits<uint32_t>::max()) {
            return state.direct_chunk;
        }
        const uint32_t col = rng.bounded_u32(state.len);
        const CompactAliasEntry& entry = alias_pool[state.alias_offset + col];
        const uint32_t pos = (rng.next_u32() < entry.threshold) ? col : entry.alias;
        return cover_pool[state.cover_offset + pos];
    }

    template <class RNG>
    static uint32_t sample_chunk_from_cover(const StackPrefixCover& cover, RNG& rng) {
        assert(cover.total_weight > 0.0 && cover.len > 0);
        if (cover.direct_pos != std::numeric_limits<uint32_t>::max()) {
            return cover.chunk_indices[cover.direct_pos];
        }
        const uint32_t col = rng.bounded_u32(cover.len);
        const CompactAliasEntry& entry = cover.alias[col];
        const uint32_t pos = (rng.next_u32() < entry.threshold) ? col : entry.alias;
        return cover.chunk_indices[pos];
    }

    template <class RNG>
    uint32_t sample_outer_block_prefix(const StackPrefixCover& cover, RNG& rng) const {
        const uint32_t chunk_idx = sample_chunk_from_cover(cover, rng);
        const FenwickChunk& chunk = outer_chunks_[chunk_idx];
        const uint32_t local_block = static_cast<uint32_t>(chunk.alias.sample(rng));
        return chunk.start + local_block;
    }

    template <class RNG>
    uint32_t sample_inner_block_prefix(const InnerBlock& block,
                                       const StackPrefixCover& cover,
                                       RNG& rng) const {
        const uint32_t chunk_idx = sample_chunk_from_cover(cover, rng);
        const FenwickChunk& chunk = block.chunks[chunk_idx];
        const uint32_t local = static_cast<uint32_t>(chunk.alias.sample(rng));
        return block.start + chunk.start + local;
    }

public:
    PreparedFenwickPrefixSampler() = default;

    explicit PreparedFenwickPrefixSampler(const std::vector<double>& weights,
                                          uint32_t block_size = 0) {
        build(weights, block_size);
    }

    void build(const std::vector<double>& weights, uint32_t block_size = 0) {
        data_size_ = checked_u32(weights.size());
        block_size_ = (block_size == 0) ? choose_adaptive_block_size(data_size_) : block_size;
        if (block_size_ == 0) block_size_ = 1;

        blocks_.clear();
        prefix_weights_.assign(static_cast<size_t>(data_size_) + 1, 0.0);
        block_prefix_weights_.clear();
        outer_chunks_.clear();
        outer_states_.clear();
        outer_cover_pool_.clear();
        outer_alias_pool_.clear();

        for (uint32_t i = 0; i < data_size_; ++i) {
            prefix_weights_[static_cast<size_t>(i) + 1] =
                prefix_weights_[i] + positive_weight(weights[i]);
        }

        if (data_size_ == 0) return;

        const uint32_t block_count = (data_size_ + block_size_ - 1) / block_size_;
        blocks_.reserve(block_count);
        std::vector<double> block_weights;
        block_weights.reserve(block_count);
        block_prefix_weights_.reserve(static_cast<size_t>(block_count) + 1);
        block_prefix_weights_.push_back(0.0);

        for (uint32_t b = 0; b < block_count; ++b) {
            InnerBlock block;
            block.start = b * block_size_;
            block.end = std::min<uint32_t>(data_size_, block.start + block_size_);
            const uint32_t len = block.end - block.start;

            block.prefix_weights.resize(static_cast<size_t>(len) + 1, 0.0);
            std::vector<double> local_weights;
            local_weights.reserve(len);
            double total = 0.0;
            for (uint32_t i = 0; i < len; ++i) {
                const double w = positive_weight(weights[block.start + i]);
                total += w;
                block.prefix_weights[static_cast<size_t>(i) + 1] = total;
                local_weights.push_back(w);
            }

            block.total_weight = total;
            if (total > 0.0) {
                block.full_alias.rebuild(local_weights);
                block.full_alias.release_build_storage();
            }

            build_fenwick_chunks(weights, block.start, len, block.chunks);

            block.prefix_weights.shrink_to_fit();
            block_weights.push_back(total);
            block_prefix_weights_.push_back(block_prefix_weights_.back() + total);
            blocks_.push_back(std::move(block));
        }

        build_fenwick_chunks(block_weights, 0, block_count, outer_chunks_);

        blocks_.shrink_to_fit();
        prefix_weights_.shrink_to_fit();
        block_prefix_weights_.shrink_to_fit();
    }

    double prefix_weight(uint32_t r_exclusive) const {
        if (r_exclusive == 0 || prefix_weights_.empty()) return 0.0;
        if (r_exclusive >= prefix_weights_.size()) return prefix_weights_.back();
        return prefix_weights_[r_exclusive];
    }

    uint32_t size() const {
        return data_size_;
    }

    uint32_t get_block_size() const {
        return block_size_;
    }

    template <class RNG>
    uint32_t sample_prefix(uint32_t r_exclusive, RNG& rng) const {
        if (r_exclusive > data_size_) r_exclusive = data_size_;
        assert(r_exclusive > 0 && prefix_weight(r_exclusive) > 0.0);
        const uint32_t full_blocks = r_exclusive / block_size_;
        const uint32_t partial_len = r_exclusive % block_size_;

        const double full_weight = (full_blocks < block_prefix_weights_.size())
            ? block_prefix_weights_[full_blocks]
            : block_prefix_weights_.back();
        double partial_weight = 0.0;
        if (partial_len > 0 && full_blocks < blocks_.size()) {
            partial_weight = blocks_[full_blocks].prefix_weights[partial_len];
        }
        const double total = full_weight + partial_weight;
        if (total <= 0.0) return 0;

        StackPrefixCover full_cover;
        StackPrefixCover partial_cover;
        if (full_weight > 0.0) full_cover = build_stack_prefix_cover(outer_chunks_, full_blocks);
        if (partial_weight > 0.0) partial_cover = build_stack_prefix_cover(blocks_[full_blocks].chunks, partial_len);

        if (full_weight > 0.0 && (partial_weight <= 0.0 || rng.next_double() * total < full_weight)) {
            const uint32_t block_idx = sample_outer_block_prefix(full_cover, rng);
            const InnerBlock& block = blocks_[block_idx];
            return block.start + static_cast<uint32_t>(block.full_alias.sample(rng));
        }

        const InnerBlock& block = blocks_[full_blocks];
        return sample_inner_block_prefix(block, partial_cover, rng);
    }

    template <class RNG, class EmitRank>
    void sample_prefix_many(uint32_t r_exclusive, uint32_t count, RNG& rng, EmitRank&& emit_rank) const {
        if (count == 0) return;
        if (r_exclusive > data_size_) r_exclusive = data_size_;
        if (r_exclusive == 0 || prefix_weight(r_exclusive) <= 0.0) return;

        const uint32_t full_blocks = r_exclusive / block_size_;
        const uint32_t partial_len = r_exclusive % block_size_;
        const double full_weight = (full_blocks < block_prefix_weights_.size())
            ? block_prefix_weights_[full_blocks]
            : block_prefix_weights_.back();
        double partial_weight = 0.0;
        if (partial_len > 0 && full_blocks < blocks_.size()) {
            partial_weight = blocks_[full_blocks].prefix_weights[partial_len];
        }
        const double total = full_weight + partial_weight;
        if (total <= 0.0) return;

        StackPrefixCover full_cover;
        StackPrefixCover partial_cover;
        if (full_weight > 0.0) full_cover = build_stack_prefix_cover(outer_chunks_, full_blocks);
        if (partial_weight > 0.0) partial_cover = build_stack_prefix_cover(blocks_[full_blocks].chunks, partial_len);

        if (partial_weight <= 0.0) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t block_idx = sample_outer_block_prefix(full_cover, rng);
                const InnerBlock& block = blocks_[block_idx];
                emit_rank(block.start + static_cast<uint32_t>(block.full_alias.sample(rng)));
            }
            return;
        }
        if (full_weight <= 0.0) {
            const InnerBlock& block = blocks_[full_blocks];
            for (uint32_t i = 0; i < count; ++i) {
                emit_rank(sample_inner_block_prefix(block, partial_cover, rng));
            }
            return;
        }

        for (uint32_t i = 0; i < count; ++i) {
            if (rng.next_double() * total < full_weight) {
                const uint32_t block_idx = sample_outer_block_prefix(full_cover, rng);
                const InnerBlock& block = blocks_[block_idx];
                emit_rank(block.start + static_cast<uint32_t>(block.full_alias.sample(rng)));
            } else {
                const InnerBlock& block = blocks_[full_blocks];
                emit_rank(sample_inner_block_prefix(block, partial_cover, rng));
            }
        }
    }

    size_t get_byte_size() const {
        size_t bytes = sizeof(*this);
        bytes += blocks_.capacity() * sizeof(InnerBlock);
        for (const auto& block : blocks_) {
            bytes += block.full_alias.get_byte_size() - sizeof(WalkerAlias);
            bytes += block.prefix_weights.capacity() * sizeof(double);
            bytes += block.chunks.capacity() * sizeof(FenwickChunk);
            for (const auto& chunk : block.chunks) {
                bytes += chunk.alias.get_byte_size() - sizeof(WalkerAlias);
            }
            bytes += block.states.capacity() * sizeof(PrefixState);
            bytes += block.cover_pool.capacity() * sizeof(uint32_t);
            bytes += block.alias_pool.capacity() * sizeof(CompactAliasEntry);
        }
        bytes += prefix_weights_.capacity() * sizeof(double);
        bytes += block_prefix_weights_.capacity() * sizeof(double);
        bytes += outer_chunks_.capacity() * sizeof(FenwickChunk);
        for (const auto& chunk : outer_chunks_) {
            bytes += chunk.alias.get_byte_size() - sizeof(WalkerAlias);
        }
        bytes += outer_states_.capacity() * sizeof(PrefixState);
        bytes += outer_cover_pool_.capacity() * sizeof(uint32_t);
        bytes += outer_alias_pool_.capacity() * sizeof(CompactAliasEntry);
        return bytes;
    }
};

// =========================================================
// 3c. BlockFenwickPrefixSampler
//     Lightweight prefix sampler for the affine ablation. It keeps aliases only
//     for full data blocks and Fenwick chunks over block totals. Prefix tails
//     inside a block are sampled with binary search over that block's prefix.
// =========================================================
class BlockFenwickPrefixSampler
{
private:
    static constexpr uint32_t MAX_PREFIX_COVER = 64;

    struct CompactAliasEntry {
        uint32_t threshold = 0;
        uint32_t alias = 0;
    };

    static_assert(sizeof(CompactAliasEntry) == 8, "Compact alias entry must stay 8 bytes");

    struct Block {
        uint32_t start = 0;
        uint32_t end = 0;
        double total_weight = 0.0;
        WalkerAlias alias;
        std::vector<double> prefix_weights;
    };

    struct FenwickChunk {
        uint32_t start = 0;
        uint32_t len = 0;
        double weight_sum = 0.0;
        WalkerAlias alias;
    };

    struct StackCover {
        uint32_t len = 0;
        uint32_t direct_pos = std::numeric_limits<uint32_t>::max();
        double total_weight = 0.0;
        std::array<uint32_t, MAX_PREFIX_COVER> chunk_indices{};
        std::array<CompactAliasEntry, MAX_PREFIX_COVER> alias{};
    };

    struct BlockCoverState {
        uint32_t cover_offset = 0;
        uint32_t alias_offset = 0;
        uint32_t len = 0;
        uint32_t direct_pos = std::numeric_limits<uint32_t>::max();
        double total_weight = 0.0;
    };

    std::vector<Block> blocks_;
    std::vector<double> prefix_weights_;
    std::vector<double> block_prefix_weights_;
    std::vector<FenwickChunk> block_chunks_;
    std::vector<BlockCoverState> cover_states_;
    std::vector<uint32_t> cover_pool_;
    std::vector<CompactAliasEntry> cover_alias_pool_;
    uint32_t data_size_ = 0;
    uint32_t block_size_ = 1;

    static inline uint32_t lowbit(uint32_t x) {
        return x & (~x + 1u);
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

    static uint32_t choose_adaptive_block_size(uint64_t n) {
        if (n <= 1) return 1;
        const double lg = std::log2(static_cast<double>(n));
        uint64_t raw = static_cast<uint64_t>(std::ceil(32.0 * lg));
        if (raw < 1) raw = 1;
        const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (raw > max_u32) raw = max_u32;
        return next_power_of_two_u32(static_cast<uint32_t>(raw));
    }

    static double positive_weight(double w) {
        return (w > 0.0) ? w : 0.0;
    }

    static uint32_t checked_u32(size_t value) {
        if (value > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::overflow_error("BlockFenwickPrefixSampler size exceeds uint32_t");
        }
        return static_cast<uint32_t>(value);
    }

    static void build_cover_alias(const std::vector<double>& weights,
                                  uint32_t len,
                                  std::array<CompactAliasEntry, MAX_PREFIX_COVER>& alias) {
        std::array<double, MAX_PREFIX_COVER> scaled{};
        std::array<uint32_t, MAX_PREFIX_COVER> small{};
        std::array<uint32_t, MAX_PREFIX_COVER> large{};
        double sum = 0.0;
        for (uint32_t i = 0; i < len; ++i) sum += positive_weight(weights[i]);
        if (sum <= 0.0) return;

        uint32_t small_len = 0;
        uint32_t large_len = 0;
        constexpr double eps = 1e-10;
        const double inv_sum = static_cast<double>(len) / sum;
        for (uint32_t i = 0; i < len; ++i) {
            scaled[i] = positive_weight(weights[i]) * inv_sum;
            if (scaled[i] < 1.0 - eps) small[small_len++] = i;
            else large[large_len++] = i;
        }

        while (small_len > 0 && large_len > 0) {
            const uint32_t less = small[--small_len];
            const uint32_t more = large[--large_len];
            const double p = scaled[less];
            alias[less].threshold =
                (p >= 1.0) ? std::numeric_limits<uint32_t>::max()
                           : static_cast<uint32_t>(p * 4294967296.0);
            alias[less].alias = more;

            scaled[more] = scaled[more] - (1.0 - scaled[less]);
            if (scaled[more] < 1.0 - eps) small[small_len++] = more;
            else large[large_len++] = more;
        }

        while (large_len > 0) {
            const uint32_t idx = large[--large_len];
            alias[idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
        while (small_len > 0) {
            const uint32_t idx = small[--small_len];
            alias[idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
    }

    static void append_cover_alias(const std::array<double, MAX_PREFIX_COVER>& weights,
                                   uint32_t len,
                                   std::vector<CompactAliasEntry>& alias_pool) {
        if (len == 0) return;
        const uint32_t offset = checked_u32(alias_pool.size());
        alias_pool.resize(static_cast<size_t>(offset) + len);

        std::array<double, MAX_PREFIX_COVER> scaled{};
        std::array<uint32_t, MAX_PREFIX_COVER> small{};
        std::array<uint32_t, MAX_PREFIX_COVER> large{};

        double sum = 0.0;
        for (uint32_t i = 0; i < len; ++i) sum += positive_weight(weights[i]);
        if (sum <= 0.0) {
            for (uint32_t i = 0; i < len; ++i) alias_pool[offset + i] = {0u, i};
            return;
        }

        uint32_t small_len = 0;
        uint32_t large_len = 0;
        constexpr double eps = 1e-10;
        const double inv_sum = static_cast<double>(len) / sum;
        for (uint32_t i = 0; i < len; ++i) {
            scaled[i] = positive_weight(weights[i]) * inv_sum;
            if (scaled[i] < 1.0 - eps) small[small_len++] = i;
            else large[large_len++] = i;
        }

        while (small_len > 0 && large_len > 0) {
            const uint32_t less = small[--small_len];
            const uint32_t more = large[--large_len];
            const double p = scaled[less];
            alias_pool[offset + less].threshold =
                (p >= 1.0) ? std::numeric_limits<uint32_t>::max()
                           : static_cast<uint32_t>(p * 4294967296.0);
            alias_pool[offset + less].alias = more;

            scaled[more] = scaled[more] - (1.0 - scaled[less]);
            if (scaled[more] < 1.0 - eps) small[small_len++] = more;
            else large[large_len++] = more;
        }

        while (large_len > 0) {
            const uint32_t idx = large[--large_len];
            alias_pool[offset + idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
        while (small_len > 0) {
            const uint32_t idx = small[--small_len];
            alias_pool[offset + idx] = {std::numeric_limits<uint32_t>::max(), idx};
        }
    }

    void build_block_chunks(const std::vector<double>& block_weights) {
        const uint32_t block_count = checked_u32(block_weights.size());
        block_chunks_.clear();
        block_chunks_.resize(static_cast<size_t>(block_count) + 1);
        for (uint32_t i = 1; i <= block_count; ++i) {
            const uint32_t len = lowbit(i);
            const uint32_t start = i - len;
            FenwickChunk& chunk = block_chunks_[i];
            chunk.start = start;
            chunk.len = len;

            std::vector<double> local_weights;
            local_weights.reserve(len);
            double total = 0.0;
            for (uint32_t j = 0; j < len; ++j) {
                const double w = positive_weight(block_weights[start + j]);
                total += w;
                local_weights.push_back(w);
            }
            chunk.weight_sum = total;
            if (total > 0.0) {
                chunk.alias.rebuild(local_weights);
                chunk.alias.release_build_storage();
            }
        }
        block_chunks_.shrink_to_fit();
    }

    void build_cover_states(uint32_t block_count) {
        cover_states_.clear();
        cover_pool_.clear();
        cover_alias_pool_.clear();
        cover_states_.resize(static_cast<size_t>(block_count) + 1);

        std::array<double, MAX_PREFIX_COVER> cover_weights{};
        for (uint32_t q = 1; q <= block_count; ++q) {
            BlockCoverState& state = cover_states_[q];
            state.cover_offset = checked_u32(cover_pool_.size());
            state.alias_offset = checked_u32(cover_alias_pool_.size());
            state.direct_pos = std::numeric_limits<uint32_t>::max();
            state.total_weight = 0.0;

            uint32_t p = q;
            while (p > 0) {
                const FenwickChunk& chunk = block_chunks_[p];
                if (chunk.weight_sum > 0.0) {
                    assert(state.len < MAX_PREFIX_COVER);
                    cover_pool_.push_back(p);
                    cover_weights[state.len] = chunk.weight_sum;
                    state.total_weight += chunk.weight_sum;
                    ++state.len;
                }
                p -= lowbit(p);
            }

            if (state.len == 1) {
                state.direct_pos = 0;
            } else if (state.len > 1) {
                state.alias_offset = checked_u32(cover_alias_pool_.size());
                append_cover_alias(cover_weights, state.len, cover_alias_pool_);
            }
        }

        cover_states_.shrink_to_fit();
        cover_pool_.shrink_to_fit();
        cover_alias_pool_.shrink_to_fit();
    }

    StackCover build_cover(uint32_t block_prefix_len) const {
        StackCover cover;
        std::vector<double> weights;
        weights.reserve(MAX_PREFIX_COVER);
        uint32_t p = block_prefix_len;
        while (p > 0) {
            const FenwickChunk& chunk = block_chunks_[p];
            if (chunk.weight_sum > 0.0) {
                assert(cover.len < MAX_PREFIX_COVER);
                cover.chunk_indices[cover.len] = p;
                weights.push_back(chunk.weight_sum);
                cover.total_weight += chunk.weight_sum;
                ++cover.len;
            }
            p -= lowbit(p);
        }
        if (cover.len == 1) {
            cover.direct_pos = 0;
        } else if (cover.len > 1) {
            build_cover_alias(weights, cover.len, cover.alias);
        }
        return cover;
    }

    template <class RNG>
    uint32_t sample_block_from_cover(const StackCover& cover, RNG& rng) const {
        assert(cover.total_weight > 0.0 && cover.len > 0);
        uint32_t pos = cover.direct_pos;
        if (pos == std::numeric_limits<uint32_t>::max()) {
            const uint32_t col = rng.bounded_u32(cover.len);
            const CompactAliasEntry& entry = cover.alias[col];
            pos = (rng.next_u32() < entry.threshold) ? col : entry.alias;
        }
        const FenwickChunk& chunk = block_chunks_[cover.chunk_indices[pos]];
        return chunk.start + static_cast<uint32_t>(chunk.alias.sample(rng));
    }

    template <class RNG>
    uint32_t sample_block_from_state(const BlockCoverState& state, RNG& rng) const {
        assert(state.total_weight > 0.0 && state.len > 0);
        uint32_t pos = state.direct_pos;
        if (pos == std::numeric_limits<uint32_t>::max()) {
            const uint32_t col = rng.bounded_u32(state.len);
            const CompactAliasEntry& entry = cover_alias_pool_[state.alias_offset + col];
            pos = (rng.next_u32() < entry.threshold) ? col : entry.alias;
        }
        const uint32_t chunk_idx = cover_pool_[state.cover_offset + pos];
        const FenwickChunk& chunk = block_chunks_[chunk_idx];
        return chunk.start + static_cast<uint32_t>(chunk.alias.sample(rng));
    }

    template <class RNG>
    uint32_t sample_block_prefix_binary(const Block& block, uint32_t local_prefix_len, RNG& rng) const {
        assert(local_prefix_len > 0 && local_prefix_len < block.prefix_weights.size());
        const double total = block.prefix_weights[local_prefix_len];
        assert(total > 0.0);
        const double z = rng.next_double() * total;
        auto begin = block.prefix_weights.begin() + 1;
        auto end = block.prefix_weights.begin() + static_cast<std::ptrdiff_t>(local_prefix_len) + 1;
        auto it = std::upper_bound(begin, end, z);
        uint32_t local = static_cast<uint32_t>(it - block.prefix_weights.begin() - 1);
        if (local >= local_prefix_len) local = local_prefix_len - 1;
        return block.start + local;
    }

public:
    BlockFenwickPrefixSampler() = default;

    explicit BlockFenwickPrefixSampler(const std::vector<double>& weights,
                                       uint32_t block_size = 0) {
        build(weights, block_size);
    }

    void build(const std::vector<double>& weights, uint32_t block_size = 0) {
        data_size_ = checked_u32(weights.size());
        block_size_ = (block_size == 0) ? choose_adaptive_block_size(data_size_) : block_size;
        if (block_size_ == 0) block_size_ = 1;

        blocks_.clear();
        prefix_weights_.assign(static_cast<size_t>(data_size_) + 1, 0.0);
        block_prefix_weights_.clear();
        block_chunks_.clear();
        cover_states_.clear();
        cover_pool_.clear();
        cover_alias_pool_.clear();

        for (uint32_t i = 0; i < data_size_; ++i) {
            prefix_weights_[static_cast<size_t>(i) + 1] =
                prefix_weights_[i] + positive_weight(weights[i]);
        }
        if (data_size_ == 0) return;

        const uint32_t block_count = (data_size_ + block_size_ - 1) / block_size_;
        blocks_.reserve(block_count);
        std::vector<double> block_weights;
        block_weights.reserve(block_count);
        block_prefix_weights_.reserve(static_cast<size_t>(block_count) + 1);
        block_prefix_weights_.push_back(0.0);

        for (uint32_t b = 0; b < block_count; ++b) {
            Block block;
            block.start = b * block_size_;
            block.end = std::min<uint32_t>(data_size_, block.start + block_size_);
            const uint32_t len = block.end - block.start;

            block.prefix_weights.resize(static_cast<size_t>(len) + 1, 0.0);
            std::vector<double> local_weights;
            local_weights.reserve(len);
            double total = 0.0;
            for (uint32_t i = 0; i < len; ++i) {
                const double w = positive_weight(weights[block.start + i]);
                total += w;
                block.prefix_weights[static_cast<size_t>(i) + 1] = total;
                local_weights.push_back(w);
            }
            block.total_weight = total;
            if (total > 0.0) {
                block.alias.rebuild(local_weights);
                block.alias.release_build_storage();
            }
            block.prefix_weights.shrink_to_fit();

            block_weights.push_back(total);
            block_prefix_weights_.push_back(block_prefix_weights_.back() + total);
            blocks_.push_back(std::move(block));
        }

        build_block_chunks(block_weights);
        build_cover_states(block_count);
        blocks_.shrink_to_fit();
        prefix_weights_.shrink_to_fit();
        block_prefix_weights_.shrink_to_fit();
    }

    double prefix_weight(uint32_t r_exclusive) const {
        if (r_exclusive == 0 || prefix_weights_.empty()) return 0.0;
        if (r_exclusive >= prefix_weights_.size()) return prefix_weights_.back();
        return prefix_weights_[r_exclusive];
    }

    uint32_t size() const { return data_size_; }
    uint32_t get_block_size() const { return block_size_; }

    template <class RNG>
    uint32_t sample_prefix(uint32_t r_exclusive, RNG& rng) const {
        uint32_t out = 0;
        sample_prefix_many(r_exclusive, 1, rng, [&](uint32_t rank) { out = rank; });
        return out;
    }

    template <class RNG, class EmitRank>
    void sample_prefix_many(uint32_t r_exclusive, uint32_t count, RNG& rng, EmitRank&& emit_rank) const {
        if (count == 0) return;
        if (r_exclusive > data_size_) r_exclusive = data_size_;
        if (r_exclusive == 0 || prefix_weight(r_exclusive) <= 0.0) return;

        const uint32_t full_blocks = r_exclusive / block_size_;
        const uint32_t partial_len = r_exclusive % block_size_;
        const double full_weight = (full_blocks < block_prefix_weights_.size())
            ? block_prefix_weights_[full_blocks]
            : block_prefix_weights_.back();
        const double partial_weight = (partial_len > 0 && full_blocks < blocks_.size())
            ? blocks_[full_blocks].prefix_weights[partial_len]
            : 0.0;
        const double total = full_weight + partial_weight;
        if (total <= 0.0) return;

        if (partial_weight <= 0.0) {
            const BlockCoverState& full_state = cover_states_[full_blocks];
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t block_idx = sample_block_from_state(full_state, rng);
                const Block& block = blocks_[block_idx];
                emit_rank(block.start + static_cast<uint32_t>(block.alias.sample(rng)));
            }
            return;
        }
        if (full_weight <= 0.0) {
            const Block& block = blocks_[full_blocks];
            for (uint32_t i = 0; i < count; ++i) emit_rank(sample_block_prefix_binary(block, partial_len, rng));
            return;
        }

        const Block& partial_block = blocks_[full_blocks];
        const BlockCoverState& full_state = cover_states_[full_blocks];
        for (uint32_t i = 0; i < count; ++i) {
            if (rng.next_double() * total < full_weight) {
                const uint32_t block_idx = sample_block_from_state(full_state, rng);
                const Block& block = blocks_[block_idx];
                emit_rank(block.start + static_cast<uint32_t>(block.alias.sample(rng)));
            } else {
                emit_rank(sample_block_prefix_binary(partial_block, partial_len, rng));
            }
        }
    }

    size_t get_byte_size() const {
        size_t bytes = sizeof(*this);
        bytes += blocks_.capacity() * sizeof(Block);
        for (const auto& block : blocks_) {
            bytes += block.alias.get_byte_size() - sizeof(WalkerAlias);
            bytes += block.prefix_weights.capacity() * sizeof(double);
        }
        bytes += prefix_weights_.capacity() * sizeof(double);
        bytes += block_prefix_weights_.capacity() * sizeof(double);
        bytes += block_chunks_.capacity() * sizeof(FenwickChunk);
        for (const auto& chunk : block_chunks_) {
            bytes += chunk.alias.get_byte_size() - sizeof(WalkerAlias);
        }
        bytes += cover_states_.capacity() * sizeof(BlockCoverState);
        bytes += cover_pool_.capacity() * sizeof(uint32_t);
        bytes += cover_alias_pool_.capacity() * sizeof(CompactAliasEntry);
        return bytes;
    }
};

// =========================================================
// 4. PrefixSumRangeSampler
//    Handles non-prefix ranges [l, r], such as relevance buckets.
//    Uses O(n) space and O(log n) sampling with low constants.
// =========================================================
class PrefixSumRangeSampler
{
private:
    std::vector<double> prefix_weights_; // prefix_weights_[k] = sum weights[0 .. k-1]
    mutable Xoroshiro128Plus rng_;

public:
    PrefixSumRangeSampler() = default;

    explicit PrefixSumRangeSampler(const std::vector<double>& weights)
    {
        build(weights);
    }

    void build(const std::vector<double>& weights)
    {
        prefix_weights_.assign(weights.size() + 1, 0.0);
        for (size_t i = 0; i < weights.size(); ++i) {
            prefix_weights_[i + 1] = prefix_weights_[i] + ((weights[i] > 0.0) ? weights[i] : 0.0);
        }
        prefix_weights_.shrink_to_fit();
    }

    double get_prefix_weight(int k) const
    {
        if (k <= 0) return 0.0;
        if (k >= static_cast<int>(prefix_weights_.size())) return prefix_weights_.back();
        return prefix_weights_[k];
    }

    double get_range_weight(int l, int r) const
    {
        if (prefix_weights_.empty() || l > r) return 0.0;
        if (l < 0) l = 0;
        int n = static_cast<int>(prefix_weights_.size()) - 1;
        if (r >= n) r = n - 1;
        if (l > r) return 0.0;
        return prefix_weights_[r + 1] - prefix_weights_[l];
    }

    template<typename RNG>
    inline int sample_range(int l, int r, RNG& rng) const
    {
        if (prefix_weights_.empty() || l > r) return 0;
        if (l < 0) l = 0;
        int n = static_cast<int>(prefix_weights_.size()) - 1;
        if (r >= n) r = n - 1;
        if (l > r) return 0;

        double base = prefix_weights_[l];
        double total = prefix_weights_[r + 1] - base;
        if (total <= 0.0) return l;

        double target = base + rng.next_double() * total;
        auto begin_it = prefix_weights_.begin() + l + 1;
        auto end_it   = prefix_weights_.begin() + r + 2;
        auto it = std::upper_bound(begin_it, end_it, target);
        int idx = static_cast<int>(it - prefix_weights_.begin()) - 1;
        if (idx < l) idx = l;
        if (idx > r) idx = r;
        return idx;
    }

    inline int sample_range(int l, int r) const
    {
        return sample_range(l, r, rng_);
    }

    inline int sample_prefix(int k) const
    {
        return sample_range(0, k - 1, rng_);
    }

    void reset_rng(uint64_t seed) { rng_.seed(seed); }
    size_t size() const { return prefix_weights_.empty() ? 0 : prefix_weights_.size() - 1; }
    bool empty() const { return size() == 0; }

    size_t get_byte_size() const
    {
        size_t bytes = sizeof(*this);
        bytes += prefix_weights_.capacity() * sizeof(double);
        return bytes;
    }
};

// 5. SegmentTreeWalkerAlias
// =========================================================
class SegmentTreeWalkerAlias 
{
private:
    struct FlatNode 
    {
        int left_start = 0;
        int length = 0;
        double weight_sum = 0.0;
        WalkerAlias alias_subtree; 
    };

    std::vector<FlatNode> tree_;
    size_t data_size_; 

    // Reusable objects.
    WalkerAlias current_temp_walker_; 
    std::vector<int> current_cover_node_indices_; 
    std::vector<double> current_node_weights_;
    
    int current_a_ = -1;
    int current_b_ = -1;
    bool has_active_walker_ = false;
    int direct_tree_node_idx_ = -1; // fast path when range cover has one segment-tree node
    
    // Cached total weight of the current range.
    double current_total_weight_ = 0.0;

    mutable Xoroshiro128Plus rng_; 

    void build_recursive(int node_idx, int l, int r, const std::vector<double>& weights) 
    {
        if (node_idx >= (int)tree_.size()) tree_.resize(node_idx + 1);

        tree_[node_idx].left_start = l; 
        tree_[node_idx].length = r - l + 1;

        if (l == r) {
            tree_[node_idx].weight_sum = (weights[l] > 0.0 ? weights[l] : 0.0);
            // Leaf nodes do not need a size-1 alias table; sample() can return left_start directly.
            return;
        }

        int mid = l + (r - l) / 2;
        int left_idx = node_idx << 1;
        int right_idx = left_idx | 1;

        build_recursive(left_idx, l, mid, weights);
        build_recursive(right_idx, mid + 1, r, weights);

        tree_[node_idx].weight_sum = tree_[left_idx].weight_sum + tree_[right_idx].weight_sum;
        
        std::vector<double> range_weights;
        range_weights.reserve(r - l + 1);
        for (int i = l; i <= r; ++i) range_weights.push_back(weights[i]);
        tree_[node_idx].alias_subtree.rebuild(range_weights);
        tree_[node_idx].alias_subtree.release_build_storage();
    }

    void get_cover_nodes_recursive(int node_idx, int node_l, int node_r, int query_l, int query_r) 
    {
        if (query_l > node_r || query_r < node_l) return;

        if (query_l <= node_l && node_r <= query_r) {
            if (tree_[node_idx].weight_sum > 0) {
                current_cover_node_indices_.push_back(node_idx);
            }
            return;
        }

        int mid = node_l + (node_r - node_l) / 2;
        get_cover_nodes_recursive(node_idx << 1, node_l, mid, query_l, query_r);
        get_cover_nodes_recursive((node_idx << 1) | 1, mid + 1, node_r, query_l, query_r);
    }

    // Read-only recursive range-weight query.
    double query_weight_sum_recursive(int node_idx, int node_l, int node_r, int query_l, int query_r) const
    {
        if (query_l > node_r || query_r < node_l) return 0.0;
        
        if (query_l <= node_l && node_r <= query_r) {
            return tree_[node_idx].weight_sum;
        }

        int mid = node_l + (node_r - node_l) / 2;
        return query_weight_sum_recursive(node_idx << 1, node_l, mid, query_l, query_r) +
               query_weight_sum_recursive((node_idx << 1) | 1, mid + 1, node_r, query_l, query_r);
    }

public:
    explicit SegmentTreeWalkerAlias(const std::vector<double>& weights) 
    {
        if (weights.empty()) throw std::invalid_argument("Weights cannot be empty");
        data_size_ = weights.size();
        tree_.reserve(data_size_ * 4);
        build_recursive(1, 0, data_size_ - 1, weights);
        // The segment tree is static after construction. Shrinking makes memory reporting
        // and actual memory usage reflect the nodes that were really built.
        tree_.shrink_to_fit();
        std::vector<int>().swap(current_cover_node_indices_);
        std::vector<double>().swap(current_node_weights_);
        current_temp_walker_.release_build_storage();
    }

void switch_range(int a, int b) 
    {
        if (a < 0 || b >= (int)data_size_ || a > b) throw std::invalid_argument("Invalid range");
        if (has_active_walker_ && a == current_a_ && b == current_b_) return;
        
        current_cover_node_indices_.clear();
        direct_tree_node_idx_ = -1;
        get_cover_nodes_recursive(1, 0, data_size_ - 1, a, b);
        
        if (current_cover_node_indices_.empty()) {
            current_total_weight_ = 0.0;
            has_active_walker_ = false; 
            current_a_ = a; current_b_ = b;
            return;
        }
        
        // Clear and reuse buffers instead of allocating per query.
        current_node_weights_.clear();
        current_total_weight_ = 0.0;
        
        for (int idx : current_cover_node_indices_) {
            double w = tree_[idx].weight_sum;
            current_node_weights_.push_back(w);
            current_total_weight_ += w;
        }

        // Fast path: one canonical segment-tree node covers the range.
        // This avoids rebuilding and sampling the temporary alias over cover nodes.
        if (current_cover_node_indices_.size() == 1) {
            direct_tree_node_idx_ = current_cover_node_indices_[0];
            current_a_ = a;
            current_b_ = b;
            has_active_walker_ = true;
            return;
        }
        
        current_temp_walker_.rebuild(current_node_weights_);
        
        current_a_ = a;
        current_b_ = b;
        has_active_walker_ = true;
    }

    // Return the current active range total weight (O(1)).
    // Must be called after switch_range.
    double get_current_total_weight() const 
    {
        if (!has_active_walker_) return 0.0;
        return current_total_weight_;
    }

    // Query any range weight without changing the active range (O(log N)).
    // This read-only operation does not affect the active walker.
    double get_range_weight_sum(int a, int b) const 
    {
        if (a < 0 || b >= (int)data_size_ || a > b) return 0.0;
        return query_weight_sum_recursive(1, 0, data_size_ - 1, a, b);
    }

    template<typename RNG>
    int sample(RNG& rng) 
    {
        if (!has_active_walker_) throw std::runtime_error("Call switch_range first");
        
        int tree_node_idx = direct_tree_node_idx_;
        if (tree_node_idx < 0) {
            int temp_idx = current_temp_walker_.sample(rng);
            tree_node_idx = current_cover_node_indices_[temp_idx];
        }
        const FlatNode& node = tree_[tree_node_idx];
        if (node.length <= 1) return node.left_start;
        
        int local_idx = node.alias_subtree.sample(rng);
        return node.left_start + local_idx; 
    }

    int sample() 
    {
        return sample(rng_);
    }

    std::vector<int> sample_batch(size_t count) 
    {
        if (!has_active_walker_) throw std::runtime_error("Call switch_range first");
        std::vector<int> res; res.reserve(count);
        for(size_t i=0; i<count; ++i) res.push_back(sample());
        return res;
    }

    void sample_batch_inplace(size_t count, std::vector<unsigned int>& out_buffer)
    {
        for (size_t i = 0; i < count; ++i) 
        {
            int idx = sample(); 
            out_buffer.push_back(idx);
        }
    }

    std::vector<int> sample_range(int a, int b, int t) 
    {
        switch_range(a, b);
        return sample_batch(t);
    }
    
    void reset_rng(uint64_t seed) {
        rng_.seed(seed);
    }
    
    size_t size() const { return data_size_; }

    size_t get_byte_size() const 
    {
        size_t bytes = sizeof(*this);
        bytes += tree_.capacity() * sizeof(FlatNode);
        for (const auto& node : tree_) 
        {
            // Avoid double-counting the WalkerAlias object stored inline in FlatNode.
            bytes += node.alias_subtree.get_byte_size() - sizeof(WalkerAlias);
        }
        bytes += current_cover_node_indices_.capacity() * sizeof(int);
        bytes += current_node_weights_.capacity() * sizeof(double);
        bytes += current_temp_walker_.get_byte_size() - sizeof(WalkerAlias);
        return bytes;
    }
};

#endif
