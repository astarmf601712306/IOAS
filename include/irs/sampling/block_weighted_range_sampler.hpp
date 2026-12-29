#ifndef IRS_SAMPLING_BLOCK_WEIGHTED_RANGE_SAMPLER_HPP
#define IRS_SAMPLING_BLOCK_WEIGHTED_RANGE_SAMPLER_HPP

#include "detail/block_weighted_range_sampler_impl.hpp"

namespace irs::sampling {

using BlockWeightedRangeSampler = ::BlockWeightedRangeSampler;
using BlockWeightedRangeSamplerAdapter = ::BlockWeightedRangeSamplerAdapter;
using BlockWeightedRangeSamplerOptions = ::BlockWeightedRangeSamplerOptions;
using MiddleSamplerMode = ::MiddleSamplerMode;
using RankedArray_RangeIRS_Sampler = ::BlockWeightedRangeSampler;
using RankedArray_RangeIRS_Adapter = ::BlockWeightedRangeSamplerAdapter;
using RankedArray_RangeIRS_Options = ::BlockWeightedRangeSamplerOptions;

} // namespace irs::sampling

#endif // IRS_SAMPLING_BLOCK_WEIGHTED_RANGE_SAMPLER_HPP
