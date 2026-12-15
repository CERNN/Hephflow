/**
 *  @file auxFunctions.h
 *  Contributors history:
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @brief Auxiliary Functions
 *  @version 0.1.0
 *  @date 01/09/2025
 */


#ifndef __AUX_FUNCTION_CUH
#define __AUX_FUNCTION_CUH

#include <string>
#include <math.h>
#include <cuda.h>
#include <curand.h>
#include <cuda_runtime.h>
#include <builtin_types.h>
#include "globalFunctions.h"
#include "include/errorDef.h"
#include "var.h"
#include "nodeTypeMap.h"
#include "reduction.cuh"
#include "saveData.cuh"

#include <fstream>
#include <sstream>
#include <iostream>     // std::cout, std::fixed
#include <iomanip>      // std::setprecision


/** @brief Queue a local density sum/count reduction and host copy. */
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
    cudaStream_t stream = 0);

/**
 *  @brief Add one snapshot to the running mean of velocity (and temperature if applicable).
 *  @param h_fMom: Global host snapshot of the moments in blocked layout.
 *  @param fMom_mean: Global host running mean, updated in place, in the same layout and scaling.
 *  @param sampleCount: Number of samples in the mean including this one. Passing 1 overwrites
 *                      the mean; pass 2 for the first snapshot averaged with the initial field.
*/
__host__
void meanFlowComputation(
    const dfloat* h_fMom,
    dfloat* fMom_mean,
    size_t sampleCount
);


#endif // !__AUX_FUNCTION_CUH
