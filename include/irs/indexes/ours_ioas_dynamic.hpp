#ifndef IRS_INDEXES_OURS_IOAS_DYNAMIC_HPP
#define IRS_INDEXES_OURS_IOAS_DYNAMIC_HPP

#include <utility>
#include <vector>

#include "detail/dynamic_interval_tree_affine_relevance_impl.hpp"

namespace irs::indexes {

class OursIOASDyn : public DynamicIntervalTreeAffineRelevanceImpl<false, true> {
public:
    using Base = DynamicIntervalTreeAffineRelevanceImpl<false, true>;
    using Base::Base;
    using Base::sample;
    using DynamicIntervalRecord = Base::DynamicIntervalRecord;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_OURS_IOAS_DYNAMIC_HPP
