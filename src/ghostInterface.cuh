/**
 * @file ghostInterface.cuh
 * @brief Host-side allocation and transfer helpers for GPU ghost interfaces.
 */
#ifndef GHOST_INTERFACE_CUH
#define GHOST_INTERFACE_CUH

#include <cuda_runtime.h>
#include <vector>

#include "globalStructs.h"
#include "include/domain_decomposition.h"

/** @brief One interface buffer waiting for its place in the shared allocation. */
struct InterfaceBufferRequest {
    dfloat** buffer;    ///< Pointer that receives the address
    size_t bytes;       ///< Required size
};

/** @brief Frees device and pinned-host storage owned by a ghost interface. */
void interfaceFree(ghostInterfaceData& ghostInterface);

/** @brief Copies all populated faces between two ghost-data collections. */
void interfaceCudaMemcpy(GhostInterfaceData& ghostInterface, ghostData& dst,
    const ghostData& src, cudaMemcpyKind kind, int quantityCount, int gpuIndex);

/** @brief Swaps the active and alternate population interfaces for AB streaming. */
void swapGhostInterfaces(GhostInterfaceData& ghostInterface,
    GhostInterfaceData& ghostInterfaceCopy);

/**
 * @brief Allocates and zero-initializes all interfaces required by one partition.
 * @details Every device buffer of the four structs points into ghostInterface.storage.
 */
void interfaceMalloc(ghostInterfaceData& ghostInterface,
    ghostInterfaceData& ghostInterfaceCopy,
    macroInterfaceGPUData& macroInterfaceGPU,
    macroInterfaceGPUData& macroInterfaceGPUCopy,
    const GpuDomainLayout& layout);

#endif // GHOST_INTERFACE_CUH
