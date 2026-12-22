#include "relmax.cuh"

namespace em3ds {

namespace udist {

// The parameters are checked by the constructor

void relmax::set( part3d::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const {
    detail::relmax_set( part, detail::relmax_uniform{ { T, beta } }, dx, ref, dir, seed );
}

void relmax::set( part3d_q::particles & part, float3 const dx, float3 const ref, unsigned int seed ) const {
    detail::relmax_set( part, detail::relmax_uniform{ { T, beta } }, dx, ref, dir, seed );
}

} // namespace udist

} // namespace em3ds
