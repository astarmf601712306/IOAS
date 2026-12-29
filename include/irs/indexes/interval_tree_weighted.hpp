#ifndef IRS_INDEXES_INTERVAL_TREE_WEIGHTED_HPP
#define IRS_INDEXES_INTERVAL_TREE_WEIGHTED_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_weighted_impl.hpp"

namespace irs::indexes {

class OursWIRS : public IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial {
public:
    using IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial::
        IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial;
    using IntervalTreeBlockLocalDfsLinearLogWeightedMultinomial::sample;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_INTERVAL_TREE_WEIGHTED_HPP
