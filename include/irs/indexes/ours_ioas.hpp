#ifndef IRS_INDEXES_OURS_IOAS_HPP
#define IRS_INDEXES_OURS_IOAS_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_affine_relevance_impl.hpp"

namespace irs::indexes {

class OursIOAS : public IntervalTreeAffinePreparedFenwickRelevanceMultinomial {
public:
    using IntervalTreeAffinePreparedFenwickRelevanceMultinomial::
        IntervalTreeAffinePreparedFenwickRelevanceMultinomial;

    void sample(const std::pair<unsigned int, unsigned int>& query,
                unsigned int sample_size,
                std::vector<unsigned int>& output) {
        Affine_Relevance_Independent_Range_Sampling(query, sample_size, output);
    }
};

} // namespace irs::indexes

#endif // IRS_INDEXES_OURS_IOAS_HPP
