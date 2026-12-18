
#include "auxFunctions.cuh"

__host__
void reduceDensityPartial(
    const dfloat* fMom,
    const unsigned int* nodeType,
    dfloat* sumBuffer0,
    dfloat* sumBuffer1,
    unsigned long long* countBuffer0,
    unsigned long long* countBuffer1,
    size_t localNZ,
    dfloat* hostSum,
    unsigned long long* hostCount,
    cudaStream_t stream
){
    densityReductionBlocks<<<dim3(NUM_BLOCK_X, NUM_BLOCK_Y,
        static_cast<unsigned int>(ceilDivSize(localNZ, BLOCK_NZ))),
        dim3(BLOCK_NX, BLOCK_NY, BLOCK_NZ), 0, stream>>>
        ( fMom, nodeType, sumBuffer0, countBuffer0, localNZ);

    const size_t numBlocksZ = ceilDivSize(localNZ, BLOCK_NZ);
    size_t elementCount = NUM_BLOCK_X * NUM_BLOCK_Y * numBlocksZ;
    dfloat* inputSums = sumBuffer0;
    dfloat* outputSums = sumBuffer1;
    unsigned long long* inputCounts = countBuffer0;
    unsigned long long* outputCounts = countBuffer1;
    constexpr size_t REDUCTION_THREADS = 256;

    while (elementCount > 1) {
        const size_t outputCount = (elementCount + REDUCTION_THREADS - 1) / REDUCTION_THREADS;
        densityReductionPass<<<outputCount, REDUCTION_THREADS, 0, stream>>>(inputSums, inputCounts, outputSums, outputCounts, elementCount);
        elementCount = outputCount;
        dfloat* oldInputSums = inputSums;
        inputSums = outputSums;
        outputSums = oldInputSums;
        unsigned long long* oldInputCounts = inputCounts;
        inputCounts = outputCounts;
        outputCounts = oldInputCounts;
    }

    checkCudaErrors(cudaMemcpyAsync( hostSum, inputSums, sizeof(dfloat), cudaMemcpyDeviceToHost, stream));
    checkCudaErrors(cudaMemcpyAsync( hostCount, inputCounts, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
}
