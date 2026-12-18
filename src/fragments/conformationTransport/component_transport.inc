// Streams and collides one conformation component. Included through
// each_component.inc, which defines the CONF_* names.
dfloat CONF_FLUX_X = fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CX_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)];
dfloat CONF_FLUX_Y = fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CY_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)];
dfloat CONF_FLUX_Z = fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, CONF_JOIN(CONF_MOMENT, _CZ_INDEX), blockIdx.x, blockIdx.y, blockIdx.z)];

#include CONF_JOIN3(COLREC_, CONF_NAME, _RECONSTRUCTION)

activeBarrier.arrive_and_wait();

#include "fragments/convection_diffusion_streaming.inc"
/* load pop from global in cover nodes */
{
    #include "fragments/scalarTransport/scalar_popLoad.inc"
}

if(nodeType != BULK){
    #include CONF_JOIN3(CASE_, CONF_NAME, _BC_DEF)
}else{
    CONF_VAR = gNode[0] + gNode[1] + gNode[2] + gNode[3] + gNode[4] + gNode[5] + gNode[6]
        #ifdef D3G19
            + gNode[7] + gNode[8] + gNode[9] + gNode[10] + gNode[11] + gNode[12] + gNode[13] + gNode[14] + gNode[15] + gNode[16] + gNode[17] + gNode[18]
        #endif // D3G19
        #ifdef D3G27
            + gNode[7] + gNode[8] + gNode[9] + gNode[10] + gNode[11] + gNode[12] + gNode[13] + gNode[14] + gNode[15] + gNode[16] + gNode[17] + gNode[18]
            + gNode[19] + gNode[20] + gNode[21] + gNode[22] + gNode[23] + gNode[24] + gNode[25] + gNode[26]
        #endif // D3G27
    ;
    CONF_VAR = CONF_VAR + CONF_SOURCE;

    CONF_FLUX_X = (gNode[1] - gNode[2]
        #ifdef D3G19
            + gNode[7] - gNode[ 8] + gNode[ 9] - gNode[10] + gNode[13] - gNode[14] + gNode[15] - gNode[16]
        #endif // D3G19
        #ifdef D3G27
            + gNode[7] - gNode[ 8] + gNode[ 9] - gNode[10] + gNode[13] - gNode[14] + gNode[15] - gNode[16]
            + gNode[19] - gNode[20] + gNode[21] - gNode[22] + gNode[23] - gNode[24] - gNode[25] + gNode[26]
        #endif // D3G27
    );
    CONF_FLUX_Y = (gNode[3] - gNode[4]
        #ifdef D3G19
            + gNode[7] - gNode[ 8] + gNode[11] - gNode[12] + gNode[14] - gNode[13] + gNode[17] - gNode[18]
        #endif // D3G19
        #ifdef D3G27
            + gNode[7] - gNode[ 8] + gNode[11] - gNode[12] + gNode[14] - gNode[13] + gNode[17] - gNode[18]
            + gNode[19] - gNode[20] + gNode[21] - gNode[22] - gNode[23] + gNode[24] + gNode[25] - gNode[26]
        #endif // D3G27
    );
    CONF_FLUX_Z = (gNode[5] - gNode[6]
        #ifdef D3G19
            + gNode[9] - gNode[10] + gNode[11] - gNode[12] + gNode[16] - gNode[15] + gNode[18] - gNode[17]
        #endif // D3G19
        #ifdef D3G27
            + gNode[9] - gNode[10] + gNode[11] - gNode[12] + gNode[16] - gNode[15] + gNode[18] - gNode[17]
            + gNode[19] - gNode[20] - gNode[21] + gNode[22] + gNode[23] - gNode[24] + gNode[25] - gNode[26]
        #endif // D3G27
    );
}

CONF_FLUX_X = F_M_I_SCALE * CONF_FLUX_X;
CONF_FLUX_Y = F_M_I_SCALE * CONF_FLUX_Y;
CONF_FLUX_Z = F_M_I_SCALE * CONF_FLUX_Z;

#include CONF_JOIN3(COLREC_, CONF_NAME, _COLLISION)
