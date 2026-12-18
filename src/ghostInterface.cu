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
        #ifdef SECOND_DIST
            cudaFreeHost(ghostInterface.h_g.X_0);
            cudaFreeHost(ghostInterface.h_g.X_1);
            cudaFreeHost(ghostInterface.h_g.Y_0);
            cudaFreeHost(ghostInterface.h_g.Y_1);
            cudaFreeHost(ghostInterface.h_g.Z_0);
            cudaFreeHost(ghostInterface.h_g.Z_1);
        #endif //SECOND_DIST
        #ifdef PHI_DIST
            cudaFreeHost(ghostInterface.h_phi.X_0);
            cudaFreeHost(ghostInterface.h_phi.X_1);
            cudaFreeHost(ghostInterface.h_phi.Y_0);
            cudaFreeHost(ghostInterface.h_phi.Y_1);
            cudaFreeHost(ghostInterface.h_phi.Z_0);
            cudaFreeHost(ghostInterface.h_phi.Z_1);
        #endif //PHI_DIST
        #ifdef LAMBDA_DIST
            cudaFreeHost(ghostInterface.h_lambda.X_0);
            cudaFreeHost(ghostInterface.h_lambda.X_1);
            cudaFreeHost(ghostInterface.h_lambda.Y_0);
            cudaFreeHost(ghostInterface.h_lambda.Y_1);
            cudaFreeHost(ghostInterface.h_lambda.Z_0);
            cudaFreeHost(ghostInterface.h_lambda.Z_1);
        #endif //LAMBDA_DIST
        #ifdef A_XX_DIST
            cudaFreeHost(ghostInterface.h_Axx.X_0);
            cudaFreeHost(ghostInterface.h_Axx.X_1);
            cudaFreeHost(ghostInterface.h_Axx.Y_0);
            cudaFreeHost(ghostInterface.h_Axx.Y_1);
            cudaFreeHost(ghostInterface.h_Axx.Z_0);
            cudaFreeHost(ghostInterface.h_Axx.Z_1);
        #endif //A_XX_DIST
        #ifdef A_XY_DIST
            cudaFreeHost(ghostInterface.h_Axy.X_0);
            cudaFreeHost(ghostInterface.h_Axy.X_1);
            cudaFreeHost(ghostInterface.h_Axy.Y_0);
            cudaFreeHost(ghostInterface.h_Axy.Y_1);
            cudaFreeHost(ghostInterface.h_Axy.Z_0);
            cudaFreeHost(ghostInterface.h_Axy.Z_1);
        #endif //A_XY_DIST
        #ifdef A_XZ_DIST
            cudaFreeHost(ghostInterface.h_Axz.X_0);
            cudaFreeHost(ghostInterface.h_Axz.X_1);
            cudaFreeHost(ghostInterface.h_Axz.Y_0);
            cudaFreeHost(ghostInterface.h_Axz.Y_1);
            cudaFreeHost(ghostInterface.h_Axz.Z_0);
            cudaFreeHost(ghostInterface.h_Axz.Z_1);
        #endif //A_XZ_DIST
        #ifdef A_YY_DIST
            cudaFreeHost(ghostInterface.h_Ayy.X_0);
            cudaFreeHost(ghostInterface.h_Ayy.X_1);
            cudaFreeHost(ghostInterface.h_Ayy.Y_0);
            cudaFreeHost(ghostInterface.h_Ayy.Y_1);
            cudaFreeHost(ghostInterface.h_Ayy.Z_0);
            cudaFreeHost(ghostInterface.h_Ayy.Z_1);
        #endif //A_YY_DIST
        #ifdef A_YZ_DIST
            cudaFreeHost(ghostInterface.h_Ayz.X_0);
            cudaFreeHost(ghostInterface.h_Ayz.X_1);
            cudaFreeHost(ghostInterface.h_Ayz.Y_0);
            cudaFreeHost(ghostInterface.h_Ayz.Y_1);
            cudaFreeHost(ghostInterface.h_Ayz.Z_0);
            cudaFreeHost(ghostInterface.h_Ayz.Z_1);
        #endif //A_YZ_DIST
        #ifdef A_ZZ_DIST
            cudaFreeHost(ghostInterface.h_Azz.X_0);
            cudaFreeHost(ghostInterface.h_Azz.X_1);
            cudaFreeHost(ghostInterface.h_Azz.Y_0);
            cudaFreeHost(ghostInterface.h_Azz.Y_1);
            cudaFreeHost(ghostInterface.h_Azz.Z_0);
            cudaFreeHost(ghostInterface.h_Azz.Z_1);
        #endif //A_ZZ_DIST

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

    reserve(macroInterfaceGPU.rho.Z_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.rho.Z_1, MacroBoundarySize);
    reserve(macroInterfaceGPU.rho.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.rho.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPUCopy.rho.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPUCopy.rho.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPU.ux.Z_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.ux.Z_1, MacroBoundarySize);
    reserve(macroInterfaceGPU.ux.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.ux.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPUCopy.ux.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPUCopy.ux.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPU.uy.Z_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.uy.Z_1, MacroBoundarySize);
    reserve(macroInterfaceGPU.uy.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.uy.auxZ_1, MacroBoundarySize);
    
    reserve(macroInterfaceGPUCopy.uy.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPUCopy.uy.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPU.uz.Z_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.uz.Z_1, MacroBoundarySize);
    reserve(macroInterfaceGPU.uz.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPU.uz.auxZ_1, MacroBoundarySize);

    reserve(macroInterfaceGPUCopy.uz.auxZ_0, MacroBoundarySize);
    reserve(macroInterfaceGPUCopy.uz.auxZ_1, MacroBoundarySize);

    #ifdef SECOND_DIST
        reserve(ghostInterface.g.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.g.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.g.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.g.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.g.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.g.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.gAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.gAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.gAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.gAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.g.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.g.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.g.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.g.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.g.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.g.auxZ_1, MacroBoundarySize);
    #endif //SECOND_DIST

    #ifdef PHI_DIST
        reserve(ghostInterface.phi.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.phi.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.phi.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.phi.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.phi.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.phi.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.phiAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.phiAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.phiAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.phiAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.phi.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.phi.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.phi.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.phi.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.phi.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.phi.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPU.nx.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.nx.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.nx.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.nx.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.nx.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.nx.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPU.ny.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.ny.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.ny.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.ny.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.ny.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.ny.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPU.nz.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.nz.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.nz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.nz.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.nz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.nz.auxZ_1, MacroBoundarySize);

    #ifdef PHASE_NEEDS_CHEMICAL_POTENTIAL
            reserve(macroInterfaceGPU.mu.Z_0, MacroBoundarySize);
            reserve(macroInterfaceGPU.mu.Z_1, MacroBoundarySize);
            reserve(macroInterfaceGPU.mu.auxZ_0, MacroBoundarySize);
            reserve(macroInterfaceGPU.mu.auxZ_1, MacroBoundarySize);

            reserve(macroInterfaceGPUCopy.mu.auxZ_0, MacroBoundarySize);
            reserve(macroInterfaceGPUCopy.mu.auxZ_1, MacroBoundarySize);
    #endif // PHASE_NEEDS_CHEMICAL_POTENTIAL
    #endif //PHI_DIST

    #ifdef LAMBDA_DIST
        reserve(ghostInterface.lambda.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.lambda.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.lambda.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.lambda.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.lambda.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.lambda.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.lambdaAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.lambdaAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.lambdaAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.lambdaAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.lambda.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.lambda.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.lambda.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.lambda.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.lambda.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.lambda.auxZ_1, MacroBoundarySize);
    #endif //LAMBDA_DIST

    #ifdef A_XX_DIST
        reserve(ghostInterface.Axx.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axx.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axx.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axx.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axx.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Axx.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AxxAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AxxAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AxxAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AxxAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Axx.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axx.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axx.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axx.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Axx.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Axx.auxZ_1, MacroBoundarySize);
    #endif //A_XX_DIST

    #ifdef A_XY_DIST
        reserve(ghostInterface.Axy.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axy.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axy.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axy.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axy.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Axy.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AxyAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AxyAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AxyAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AxyAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Axy.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axy.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axy.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axy.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Axy.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Axy.auxZ_1, MacroBoundarySize);
    #endif //A_XY_DIST

    #ifdef A_XZ_DIST
        reserve(ghostInterface.Axz.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axz.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Axz.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axz.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Axz.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Axz.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AxzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AxzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AxzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AxzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Axz.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axz.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Axz.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Axz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Axz.auxZ_1, MacroBoundarySize);
    #endif //A_XZ_DIST

    #ifdef A_YY_DIST
        reserve(ghostInterface.Ayy.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Ayy.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Ayy.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Ayy.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Ayy.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Ayy.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AyyAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AyyAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AyyAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AyyAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Ayy.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayy.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayy.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayy.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Ayy.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Ayy.auxZ_1, MacroBoundarySize);
    #endif //A_YY_DIST

    #ifdef A_YZ_DIST
        reserve(ghostInterface.Ayz.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Ayz.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Ayz.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Ayz.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Ayz.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Ayz.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AyzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AyzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AyzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AyzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Ayz.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayz.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Ayz.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Ayz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Ayz.auxZ_1, MacroBoundarySize);
    #endif //A_YZ_DIST

    #ifdef A_ZZ_DIST
        reserve(ghostInterface.Azz.X_0, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Azz.X_1, sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF);
        reserve(ghostInterface.Azz.Y_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Azz.Y_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF);
        reserve(ghostInterface.Azz.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.Azz.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF);
        reserve(ghostInterface.AzzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterface.AzzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(ghostInterfaceCopy.AzzAux.Z_0, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);
        reserve(ghostInterfaceCopy.AzzAux.Z_1, sizeof(dfloat) * NUMBER_GHOST_FACE_XY_AUX * GF);

        reserve(macroInterfaceGPU.Azz.Z_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Azz.Z_1, MacroBoundarySize);
        reserve(macroInterfaceGPU.Azz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPU.Azz.auxZ_1, MacroBoundarySize);

        reserve(macroInterfaceGPUCopy.Azz.auxZ_0, MacroBoundarySize);
        reserve(macroInterfaceGPUCopy.Azz.auxZ_1, MacroBoundarySize);
    #endif //A_ZZ_DIST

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

        #ifdef SECOND_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_g.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //SECOND_DIST

        #ifdef PHI_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_phi.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //PHI_DIST

        #ifdef LAMBDA_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_lambda.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //LAMBDA_DIST

        #ifdef A_XX_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axx.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_XX_DIST
        #ifdef A_XY_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axy.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_XY_DIST
        #ifdef A_XZ_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Axz.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_XZ_DIST
        #ifdef A_YY_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayy.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_YY_DIST
        #ifdef A_YZ_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Ayz.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_YZ_DIST
        #ifdef A_ZZ_DIST
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.X_0), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.X_1), sizeof(dfloat) * NUMBER_GHOST_FACE_YZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.Y_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.Y_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XZ * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.Z_0), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
            checkCudaErrors(cudaMallocHost((void **)&(ghostInterface.h_Azz.Z_1), sizeof(dfloat) * NUMBER_GHOST_FACE_XY_LOCAL * GF));
        #endif //A_ZZ_DIST
    }

    printf("Device Memory Allocated for Interface: %.2f MB \n", (float)memAllocated /(1024.0 * 1024.0)); if(console_flush) fflush(stdout);
}

/**
 * @brief Initialize the simulation domain, including random numbers, LBM distributions, node types, and ghost interfaces.
 * @details This function is now inlined in deviceField.cuh:initializeDomainDeviceField()
 */

