#ifndef IRS_INDEXES_OURS_SCAN_HPP
#define IRS_INDEXES_OURS_SCAN_HPP

#include <utility>
#include <vector>

#include "detail/interval_tree_affine_relevance_impl.hpp"

namespace irs::indexes {

// Boundary-materialization ablation: canonical/full-cover pieces still use the
// global traversal-order structures, while partial-overlap beta pieces are
// explicitly materialized and sampled from a query-time temporary alias.
class OursSCAN : public IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial {
public:
    using IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial::
        IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial;
    using IntervalTreeAffinePartialMaterializedBetaRelevanceMultinomial::sample;
};

} // namespace irs::indexes

#endif // IRS_INDEXES_OURS_SCAN_HPP
