#ifndef IRS_INDEXES_IT_DIRECT_HPP
#define IRS_INDEXES_IT_DIRECT_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_affine_hybrid_block_impl.hpp"

namespace irs::indexes {

class ITDirect : public IntervalTreeAffineHybridBlockMultinomial {
public:
    using IntervalTreeAffineHybridBlockMultinomial::IntervalTreeAffineHybridBlockMultinomial;
    using IntervalTreeAffineHybridBlockMultinomial::sample;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_IT_DIRECT_HPP
