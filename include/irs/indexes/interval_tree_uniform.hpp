#ifndef IRS_INDEXES_INTERVAL_TREE_UNIFORM_HPP
#define IRS_INDEXES_INTERVAL_TREE_UNIFORM_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_uniform_impl.hpp"

namespace irs::indexes {

class OursUIRS : public IntervalTreeUniformMultinomial {
public:
    using IntervalTreeUniformMultinomial::IntervalTreeUniformMultinomial;
    using IntervalTreeUniformMultinomial::sample;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_INTERVAL_TREE_UNIFORM_HPP
