// Saves the post-collision populations and moments of one conformation
// component. Included through each_component.inc, which defines the CONF_* names.
#include CONF_JOIN3(COLREC_, CONF_NAME, _RECONSTRUCTION)

{
    #include "fragments/scalarTransport/scalar_popSave.inc"
}

fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _C_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)] = CONF_VAR;
fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CX_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)] = CONF_FLUX_X;
fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CY_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)] = CONF_FLUX_Y;
fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CZ_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)] = CONF_FLUX_Z;
