#ifndef IRS_INDEXES_OURS_IOAS_PURE_HPP
#define IRS_INDEXES_OURS_IOAS_PURE_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_relevance_impl.hpp"

namespace irs::indexes {

class OursIOASPure : public IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial {
public:
    using IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial::
        IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial;
    using IntervalTreeBlockLocalDfsLinearLogRelevanceMultinomial::sample;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_OURS_IOAS_PURE_HPP
