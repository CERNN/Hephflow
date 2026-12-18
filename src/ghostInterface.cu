/**
 *  @file ghostInterface.cu
 *  Contributors history:
 *  @author Waine Jr. (waine@alunos.utfpr.edu.br)
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @author Ricardo de Souza
 *  @brief Ghost-interface memory and copy utilities.
 *  @version 0.4.0
 *  @date 01/09/2025
 */

#include <stdio.h>
#include <stdlib.h>

// CUDA INCLUDE
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

// FILE INCLUDES
#include "ghostInterface.cuh"
#include "include/errorDef.h"

//TODO: maybe move to inside deviceField?
/**
 *  @brief Swaps the pointers of two dfloat variables.
 *  @param pt1: reference to the first dfloat pointer to be swapped
 *  @param pt2: reference to the second dfloat pointer to be swapped
 */
__host__ __device__
static void interfaceSwap(dfloat* &pt1, dfloat* &pt2) {
    dfloat *temp = pt1;
    pt1 = pt2;
    pt2 = temp;
}

/**
 *  @brief Frees the memory allocated for the ghost interface data.
 *  @param ghostInterface: reference to the ghost interface data structure
 */
__host__
void interfaceFree(ghostInterfaceData &ghostInterface)
{
    checkCudaErrors(cudaFree(ghostInterface.storage));
    ghostInterface.storage = nullptr;

    // Canonical global checkpoints do not use legacy per-partition host faces.
    if (false && (LOAD_CHECKPOINT || CHECKPOINT_SAVE)){
        cudaFreeHost(ghostInterface.h_pop.X_0);
        cudaFreeHost(ghostInterface.h_pop.X_1);
        cudaFreeHost(ghostInterface.h_pop.Y_0);
        cudaFreeHost(ghostInterface.h_pop.Y_1);
        cudaFreeHost(ghostInterface.h_pop.Z_0);
        cudaFreeHost(ghostInterface.h_pop.Z_1);
        #define FREE_HOST_FACES(field, moment, ...) \
            cudaFreeHost(ghostInterface.h_##field.X_0); \
            cudaFreeHost(ghostInterface.h_##field.X_1); \
            cudaFreeHost(ghostInterface.h_##field.Y_0); \
            cudaFreeHost(ghostInterface.h_##field.Y_1); \
            cudaFreeHost(ghostInterface.h_##field.Z_0); \
            cudaFreeHost(ghostInterface.h_##field.Z_1);
        TRANSPORTED_FIELDS(FREE_HOST_FACES)
        #undef FREE_HOST_FACES
    }
}

/**
 *  @brief Performs a CUDA memory copy for ghost interface data between source and destination.
 *  @param ghostInterface: reference to the ghost interface data structure
 *  @param dst: destination ghost data structure
 *  @param src: source ghost data structure
 *  @param kind: type of memory copy (e.g., cudaMemcpyHostToDevice)
 *  @param Q: number of quantities in the ghost data that are transfered
 */
__host__
void interfaceCudaMemcpy(GhostInterfaceData& ghostInterface, ghostData& dst, const ghostData& src,
                         cudaMemcpyKind kind, int Q, int g) {
    checkCudaErrors(cudaSetDevice(GPUS_TO_USE[g]));
    const DomainDecomposition decomposition(N_GPUS);
    const GpuDomainLayout& layout = decomposition[g];
    const size_t NUMBER_GHOST_FACE_YZ = layout.ghostFaceYZCount;
    const size_t NUMBER_GHOST_FACE_XZ = layout.ghostFaceXZCount;
    const size_t NUMBER_GHOST_FACE_XY_LOCAL = layout.ghostFaceXYCount;
    struct MemcpyPair {
        dfloat* dst;
        const dfloat* src;
        size_t size;
    };

    MemcpyPair memcpyPairs[] = {
        { dst.X_0, src.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * Q},
        { dst.X_1, src.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * Q},
        { dst.Y_0, src.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * Q},
        { dst.Y_1, src.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * Q},
        { dst.Z_0, src.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * Q},
        { dst.Z_1, src.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * Q}
    };

    checkCudaErrors(cudaDeviceSynchronize());
    for (const auto& pair : memcpyPairs) {
        // Skip null pairs (e.g., unused AA ghost buffers)
        if (pair.dst == nullptr || pair.src == nullptr) continue;
        checkCudaErrors(cudaMemcpy(pair.dst, pair.src, pair.size, kind));
    }

}
/**
 *  @brief Swaps the ghost interfaces.
 *  @param ghostInterface: reference to the ghost interface data structure
 */
__host__
void swapGhostInterfaces(GhostInterfaceData& ghostInterface, GhostInterfaceData& ghostInterfaceCopy) {
    #ifdef STREAMING_AB
        interfaceSwap(ghostInterface.pop.X_0, ghostInterfaceCopy.pop.X_0);
        interfaceSwap(ghostInterface.pop.X_1, ghostInterfaceCopy.pop.X_1);
        interfaceSwap(ghostInterface.pop.Y_0, ghostInterfaceCopy.pop.Y_0);
        interfaceSwap(ghostInterface.pop.Y_1, ghostInterfaceCopy.pop.Y_1);
        interfaceSwap(ghostInterface.pop.Z_0, ghostInterfaceCopy.pop.Z_0);
        interfaceSwap(ghostInterface.pop.Z_1, ghostInterfaceCopy.pop.Z_1);
        interfaceSwap(ghostInterface.popAux.Z_0, ghostInterfaceCopy.popAux.Z_0);
        interfaceSwap(ghostInterface.popAux.Z_1, ghostInterfaceCopy.popAux.Z_1);
    #else
        (void)ghostInterface;
        (void)ghostInterfaceCopy;
    #endif // STREAMING_AB
}

__host__
void interfaceMalloc(ghostInterfaceData &ghostInterface, ghostInterfaceData &ghostInterfaceCopy,
                     macroInterfaceGPUData &macroInterfaceGPU, macroInterfaceGPUData &macroInterfaceGPUCopy,
                     const GpuDomainLayout& layout)
{
    // Collect every buffer first, then place them all in one allocation.
    std::vector<InterfaceBufferRequest> requests;
    const auto reserve = [&requests](dfloat*& buffer, size_t bytes) { requests.push_back({&buffer, bytes}); };

    const size_t NUMBER_GHOST_FACE_YZ = layout.ghostFaceYZCount;
    const size_t NUMBER_GHOST_FACE_XZ = layout.ghostFaceXZCount;
    const size_t NUMBER_GHOST_FACE_XY_LOCAL = layout.ghostFaceXYCount;
    const size_t NUMBER_GHOST_FACE_XY_AUX = layout.exchangePlaneCount;

    size_t MacroBoundarySize = NX * NY * sizeof(dfloat);

    reserve(ghostInterface.pop.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF);
    reserve(ghostInterface.pop.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF);
    reserve(ghostInterface.pop.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF);
    reserve(ghostInterface.pop.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF);
    reserve(ghostInterface.pop.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF);
    reserve(ghostInterface.pop.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF);
    reserve(ghostInterface.popAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * QF);
    reserve(ghostInterface.popAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * QF);

    reserve(ghostInterfaceCopy.popAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * QF);
    reserve(ghostInterfaceCopy.popAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * QF);

    #ifdef STREAMING_AB
        reserve(ghostInterfaceCopy.pop.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF);
        reserve(ghostInterfaceCopy.pop.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF);
        reserve(ghostInterfaceCopy.pop.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF);
        reserve(ghostInterfaceCopy.pop.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF);
        reserve(ghostInterfaceCopy.pop.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF);
        reserve(ghostInterfaceCopy.pop.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF);
    #endif // STREAMING_AB

    #define RESERVE_MACRO_HALO(field, moment, ...) \
        reserve(macroInterfaceGPU.field.Z_0, MacroBoundarySize); \
        reserve(macroInterfaceGPU.field.Z_1, MacroBoundarySize); \
        reserve(macroInterfaceGPU.field.auxZ_0, MacroBoundarySize); \
        reserve(macroInterfaceGPU.field.auxZ_1, MacroBoundarySize); \
        reserve(macroInterfaceGPUCopy.field.auxZ_0, MacroBoundarySize); \
        reserve(macroInterfaceGPUCopy.field.auxZ_1, MacroBoundarySize);
    MACRO_HALO_FIELDS(RESERVE_MACRO_HALO)
    #undef RESERVE_MACRO_HALO

    #define RESERVE_FIELD_INTERFACE(field, moment, ...) \
        reserve(ghostInterface.field.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF); \
        reserve(ghostInterface.field.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF); \
        reserve(ghostInterface.field.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF); \
        reserve(ghostInterface.field.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF); \
        reserve(ghostInterface.field.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF); \
        reserve(ghostInterface.field.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF); \
        reserve(ghostInterface.field##Aux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF); \
        reserve(ghostInterface.field##Aux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF); \
        reserve(ghostInterfaceCopy.field##Aux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF); \
        reserve(ghostInterfaceCopy.field##Aux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
    TRANSPORTED_FIELDS(RESERVE_FIELD_INTERFACE)
    #undef RESERVE_FIELD_INTERFACE

    // Same alignment as separate cudaMalloc calls would give.
    constexpr size_t BUFFER_ALIGNMENT = 256;
    size_t memAllocated = 0;
    for (const InterfaceBufferRequest& request : requests) memAllocated += (request.bytes + BUFFER_ALIGNMENT - 1) / BUFFER_ALIGNMENT * BUFFER_ALIGNMENT;

    checkCudaErrors(cudaMalloc(&ghostInterface.storage, memAllocated));
    checkCudaErrors(cudaMemset(ghostInterface.storage, 0, memAllocated));

    char* next = static_cast<char*>(ghostInterface.storage);
    for (const InterfaceBufferRequest& request : requests) {
        *request.buffer = reinterpret_cast<dfloat*>(next);
        next += (request.bytes + BUFFER_ALIGNMENT - 1) / BUFFER_ALIGNMENT * BUFFER_ALIGNMENT;
    }

    if (false && (LOAD_CHECKPOINT || CHECKPOINT_SAVE))
    {
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF));
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * QF));
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF));
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * QF));
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF));
        checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_pop.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * QF));

        #define ALLOCATE_HOST_FACES(field, moment, ...) \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF)); \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF)); \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF)); \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF)); \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF)); \
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_##field.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        TRANSPORTED_FIELDS(ALLOCATE_HOST_FACES)
        #undef ALLOCATE_HOST_FACES
    }

    printf("Device Memory Allocated for Interface: %.2f MB \n", (float)memAllocated /(1024.0 * 1024.0)); if(console_flush) fflush(stdout);
}

/**
 * @brief Initialize the simulation domain, including random numbers, LBM distributions, node types, and ghost interfaces.
 * @details This function is now inlined in deviceField.cuh:initializeDomainDeviceField()
 */

