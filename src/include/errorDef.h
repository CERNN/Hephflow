#ifndef __ERROR_DEF_H
#define __ERROR_DEF_H

#include <cuda.h>
#include <curand.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <builtin_types.h>

// Use `CHECK_KERNEL_ERR("label")` after a kernel launch. It waits for the device
// and stops the program if the kernel failed to launch or to finish.
#define CHECK_KERNEL_ERR(label) __checkKernelError(label, __FILE__, __LINE__)
#define checkCudaErrors(err)  __checkCudaErrors(err,#err,__FILE__,__LINE__)
#define getLastCudaError(msg)  __getLastCudaError(msg,__FILE__,__LINE__)
#define checkCurandStatus(status) __checkCurandStatus(status, __FILE__, __LINE__)

/**
 * @brief Check the curand status and print error message if not successful
 * @param status: curand status to check
 * @param file: file name where the error occurred
 * @param line: line number where the error occurred
 */
inline void __checkCurandStatus(curandStatus_t status, const char* const file, const int line)
{
    if (status != CURAND_STATUS_SUCCESS)
    {
        printf("Curand error at %s(%d)\n", __FILE__, __LINE__); fflush(stdout);
        exit(-1);
    }
}

/**
 * @brief Check the cuda error and print error message if not successful
 * @param err: cuda error to check
 * @param func: function name where the error occurred
 * @param file: file name where the error occurred
 * @param line: line number where the error occurred
 */
inline void __checkCudaErrors(cudaError_t err, const char* const func, const char* const file, const int line)
{
    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA error at %s(%d)\"%s\": [%d] %s.\n",
            file, line, func, (int)err, cudaGetErrorString(err)); fflush(stderr);
        exit(-1);
    }
}

/**
 * @brief Stop the program if the last kernel failed to launch or to finish
 * @param label: kernel description used in the error message
 * @param file: file name where the check was made
 * @param line: line number where the check was made
 */
inline void __checkKernelError(const char* const label, const char* const file, const int line)
{
    const cudaError_t launchError = cudaGetLastError();
    const cudaError_t syncError = cudaDeviceSynchronize();
    if (launchError != cudaSuccess || syncError != cudaSuccess)
    {
        const bool isLaunchError = launchError != cudaSuccess;
        fprintf(stderr, "%s %s at %s(%d): %s\n", label, isLaunchError ? "launch failed" : "sync error", file, line, cudaGetErrorString(isLaunchError ? launchError : syncError)); fflush(stderr);
        exit(-1);
    }
}

/**
 * @brief Get the last cuda error and print error message if not successful
 * @param errorMessage: custom error message
 * @param file: file name where the error occurred
 * @param line: line number where the error occurred
 */
inline void __getLastCudaError(const char* const errorMessage, const char* const file, const int line)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s(%d): [%d] %s.\n",
            file, line, (int)err, cudaGetErrorString(err));  fflush(stderr);
        exit(-1);
    }
}

#endif // !__ERROR_DEF_H