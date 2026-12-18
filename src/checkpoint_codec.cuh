#ifndef HEPHFLOW_CHECKPOINT_CODEC_CUH
#define HEPHFLOW_CHECKPOINT_CODEC_CUH

#include "globalStructs.h"
#include "transportedFields.h"
#include "var.h"
#include "globalFunctions.h"
#include "non_newtonian/conformation_representation.cuh"
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#include <cuda/barrier>
#include <vector>

/** @brief Global canonical populations held in host memory, in physical XYZ-major order. */
struct CanonicalCheckpointHostState {
    std::vector<dfloat> hydro;
    #define DECLARE_CHECKPOINT_VECTOR(field, moment, sectionId, featureBit) std::vector<dfloat> field;
    TRANSPORTED_FIELDS(DECLARE_CHECKPOINT_VECTOR)
    #undef DECLARE_CHECKPOINT_VECTOR

    /** @brief Resizes every enabled population vector for the global domain. */
    void resizeForGlobalDomain();
};

/** @brief Device staging buffers for the canonical populations of one GPU slab. */
struct CanonicalPopulationDeviceBuffers {
    dfloat* hydro = nullptr;
    #define DECLARE_CHECKPOINT_BUFFER(field, moment, sectionId, featureBit) dfloat* field = nullptr;
    TRANSPORTED_FIELDS(DECLARE_CHECKPOINT_BUFFER)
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
