#ifndef HEPHFLOW_CHECKPOINT_CODEC_CUH
#define HEPHFLOW_CHECKPOINT_CODEC_CUH

#include "globalStructs.h"
#include "var.h"
#include "globalFunctions.h"
#include "non_newtonian/conformation_representation.cuh"
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#include <cuda/barrier>
#include <vector>

/**
 * @name Checkpoint scalar fields
 * X(field, sectionId, featureBit) for every GQ population field in this build.
 *
 * This is the single list behind the checkpoint buffers, file sections, and
 * feature mask. Its order, section IDs, and feature bits are part of the
 * on-disk format: append new fields, never renumber existing ones.
 * @{
 */
#ifdef SECOND_DIST
    #define CHECKPOINT_FIELD_G(X) X(g, 3, 0)
#else
    #define CHECKPOINT_FIELD_G(X)
#endif // SECOND_DIST
#ifdef PHI_DIST
    #define CHECKPOINT_FIELD_PHI(X) X(phi, 4, 1)
#else
    #define CHECKPOINT_FIELD_PHI(X)
#endif // PHI_DIST
#ifdef LAMBDA_DIST
    #define CHECKPOINT_FIELD_LAMBDA(X) X(lambda, 5, 2)
#else
    #define CHECKPOINT_FIELD_LAMBDA(X)
#endif // LAMBDA_DIST
#ifdef A_XX_DIST
    #define CHECKPOINT_FIELD_AXX(X) X(Axx, 6, 3)
#else
    #define CHECKPOINT_FIELD_AXX(X)
#endif // A_XX_DIST
#ifdef A_XY_DIST
    #define CHECKPOINT_FIELD_AXY(X) X(Axy, 7, 4)
#else
    #define CHECKPOINT_FIELD_AXY(X)
#endif // A_XY_DIST
#ifdef A_XZ_DIST
    #define CHECKPOINT_FIELD_AXZ(X) X(Axz, 8, 5)
#else
    #define CHECKPOINT_FIELD_AXZ(X)
#endif // A_XZ_DIST
#ifdef A_YY_DIST
    #define CHECKPOINT_FIELD_AYY(X) X(Ayy, 9, 6)
#else
    #define CHECKPOINT_FIELD_AYY(X)
#endif // A_YY_DIST
#ifdef A_YZ_DIST
    #define CHECKPOINT_FIELD_AYZ(X) X(Ayz, 10, 7)
#else
    #define CHECKPOINT_FIELD_AYZ(X)
#endif // A_YZ_DIST
#ifdef A_ZZ_DIST
    #define CHECKPOINT_FIELD_AZZ(X) X(Azz, 11, 8)
#else
    #define CHECKPOINT_FIELD_AZZ(X)
#endif // A_ZZ_DIST

#define CHECKPOINT_SCALAR_FIELDS(X) CHECKPOINT_FIELD_G(X) CHECKPOINT_FIELD_PHI(X) CHECKPOINT_FIELD_LAMBDA(X) CHECKPOINT_FIELD_AXX(X) CHECKPOINT_FIELD_AXY(X) CHECKPOINT_FIELD_AXZ(X) CHECKPOINT_FIELD_AYY(X) CHECKPOINT_FIELD_AYZ(X) CHECKPOINT_FIELD_AZZ(X)
/** @} */

/** @brief Global canonical populations held in host memory, in physical XYZ-major order. */
struct CanonicalCheckpointHostState {
    std::vector<dfloat> hydro;
    #define DECLARE_CHECKPOINT_VECTOR(field, sectionId, featureBit) std::vector<dfloat> field;
    CHECKPOINT_SCALAR_FIELDS(DECLARE_CHECKPOINT_VECTOR)
    #undef DECLARE_CHECKPOINT_VECTOR

    /** @brief Resizes every enabled population vector for the global domain. */
    void resizeForGlobalDomain();
};

/** @brief Device staging buffers for the canonical populations of one GPU slab. */
struct CanonicalPopulationDeviceBuffers {
    dfloat* hydro = nullptr;
    #define DECLARE_CHECKPOINT_BUFFER(field, sectionId, featureBit) dfloat* field = nullptr;
    CHECKPOINT_SCALAR_FIELDS(DECLARE_CHECKPOINT_BUFFER)
    #undef DECLARE_CHECKPOINT_BUFFER
};

/**
 * @brief Decodes runtime populations into canonical physical-node order.
 * @param fMom Runtime moment storage.
 * @param ghostInterface Current population interfaces.
 * @param ghostInterfaceCopy Alternate population interfaces.
 * @param output Canonical population buffers written by the kernel.
 * @param localNZ Number of physical planes in this GPU slab.
 * @param zStart Global Z coordinate of the slab.
 * @param numBlocksZ Number of CUDA blocks in the slab's Z direction.
 * @param stepParity Runtime population parity to decode.
 */
__global__ void gpuPackCanonicalCheckpointPopulations(
    const dfloat* fMom,
    ghostInterfaceData ghostInterface,
    ghostInterfaceData ghostInterfaceCopy,
    CanonicalPopulationDeviceBuffers output,
    size_t localNZ,
    int zStart,
    size_t numBlocksZ,
    bool stepParity);

/**
 * @brief Encodes canonical populations into the active runtime layout.
 * @param input Canonical population buffers, including Z halos.
 * @param ghostInterface Runtime interfaces to populate.
 * @param localNZ Number of physical planes in this GPU slab.
 * @param numBlocksZ Number of CUDA blocks in the slab's Z direction.
 * @param zStart Global Z coordinate of the slab.
 * @param completedStepParity Population parity represented by the checkpoint.
 */
__global__ void gpuEncodeCanonicalCheckpointPopulations( CanonicalPopulationDeviceBuffers input, ghostInterfaceData ghostInterface, size_t localNZ, size_t numBlocksZ, int zStart, bool completedStepParity);

/**
 * @brief Captures a GPU slab into the global canonical population snapshot.
 *
 * The codec kernels run on the default stream, which does not wait for work on
 * the non-blocking simulation streams. Callers must synchronize the device
 * first and must not launch simulation work until this function returns.
 *
 * @param fMom Runtime moment storage.
 * @param ghostInterface Current population interfaces.
 * @param ghostInterfaceCopy Alternate population interfaces.
 * @param layout This GPU's physical slab layout.
 * @param threadBlock CUDA block dimensions for codec kernels.
 * @param stepParity Runtime population parity to decode.
 * @param output Destination global canonical snapshot.
 */
__host__ void captureCanonicalCheckpointPopulations( const dfloat* fMom, ghostInterfaceData ghostInterface, ghostInterfaceData ghostInterfaceCopy, const GpuDomainLayout& layout, dim3 threadBlock, bool stepParity, CanonicalCheckpointHostState& output);

/**
 * @brief Restores one GPU slab from canonical checkpoint populations.
 *
 * Runs on the default stream, with the same synchronization requirement as
 * captureCanonicalCheckpointPopulations().
 *
 * @param input Global canonical checkpoint snapshot.
 * @param ghostInterface Runtime interfaces to populate.
 * @param layout This GPU's physical slab layout.
 * @param threadBlock CUDA block dimensions for codec kernels.
 * @param completedStepParity Population parity represented by the checkpoint.
 */
__host__ void restoreCanonicalCheckpointPopulations( const CanonicalCheckpointHostState& input, ghostInterfaceData ghostInterface, const GpuDomainLayout& layout, dim3 threadBlock, bool completedStepParity);

#endif // HEPHFLOW_CHECKPOINT_CODEC_CUH
