/**
 *  @file var.h
 *  Contributors history:
 *  @author Waine Jr. (waine@alunos.utfpr.edu.br)
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @brief Global variables
 *  @version 0.4.0
 *  @date 01/09/2025
 */

#ifndef __VAR_H
#define __VAR_H

/* ================================ INCLUDES ================================ */

#define _USE_MATH_DEFINES
#include <math.h>

// Project type definitions and utilities
#include "include/var_types.h"
#include "include/mrlbm_recursive.h"
#include "non_newtonian/nnf_types.h"
#include "include/utils.h"
#include "include/constexpr_math.h"
#include "include/cuda_utils.cuh"
#include "include/endian_utils.h"

/* ======================== SIMULATION CONFIGURATION ======================= */

#define CELLDATA_SAVE false
#define GPU_INDEX 0

constexpr bool console_flush = false;

#ifndef HEPHFLOW_N_GPUS
#define HEPHFLOW_N_GPUS 1
#endif // HEPHFLOW_N_GPUS
constexpr unsigned int N_GPUS = HEPHFLOW_N_GPUS;
#if defined(HEPHFLOW_VIRTUAL_MULTIGPU)
constexpr unsigned int GPUS_TO_USE[N_GPUS] = {};    // Every partition runs on GPU 0
#elif HEPHFLOW_N_GPUS == 1
constexpr unsigned int GPUS_TO_USE[N_GPUS] = {0};
#elif HEPHFLOW_N_GPUS == 2
constexpr unsigned int GPUS_TO_USE[N_GPUS] = {0, 1};
#else
#error "Add the device list for this HEPHFLOW_N_GPUS"
#endif // defined(HEPHFLOW_VIRTUAL_MULTIGPU)


/* ============================ PROBLEM SETUP ============================= */

#ifndef BC_PROBLEM
#define BC_PROBLEM Viscoelastic/003_viscoelasticTaylorGreen
#endif // BC_PROBLEM

#if defined(TESTS) && !defined(TEST_SCALE)
#define TEST_SCALE 1    // Grid refinement of the physics tests, used to check convergence
#endif // defined(TESTS) && !defined(TEST_SCALE)

/* ======================= CASE CONFIGURATION INCLUDES ===================== */

#include "include/case_definitions.h"


/* ============================= CASE INCLUDES ============================= */

#include CASE_MODEL
#include CASE_CONSTANTS
#include CASE_OUTPUTS


// Classic single-GPU benchmark has no macroscopic inter-partition halos.
// Advanced physics and multi-GPU paths retain the macro halo machinery.
#if defined(SECOND_DIST) || defined(PHI_DIST) || defined(LAMBDA_DIST) || \
    defined(A_XX_DIST) || defined(A_XY_DIST) || defined(A_XZ_DIST) || \
    defined(A_YY_DIST) || defined(A_YZ_DIST) || defined(A_ZZ_DIST) || \
    defined(COMPUTE_VEL_GRADIENT_FINITE_DIFFERENCE) || \
    defined(NON_NEWTONIAN_FLUID) || defined(CONFORMATION_TENSOR)
constexpr bool MACRO_HALOS_REQUIRED = true;
#else
constexpr bool MACRO_HALOS_REQUIRED = (N_GPUS > 1);
#endif // defined(SECOND_DIST) || defined(PHI_DIST) || defined(LAMBDA_DIST) ||

/* ======================== PROJECT HEADER INCLUDES ======================== */

#include "definitions.h"
#include "include/domain_decomposition.h"

/* ======================== COMPILE-TIME ASSERTIONS ======================== */

static_assert(NX > 0 && NY > 0 && NZ > 0, "Domain dimensions must be positive");
static_assert(N_GPUS > 0 && N_GPUS <= NZ, "N_GPUS must be between one and NZ");
#if defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)
    static_assert(N_GPUS == 1, "Esoteric streaming stores wrap in Z inside one GPU and do not support multi-GPU runs");
#endif // defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)

#ifndef HEPHFLOW_SKIP_CONSTEXPR_MATH_TESTS

constexpr auto err = constexprPow(2.0_df, 0.5_df) - sqrtt(2.0_df);
constexpr dfloat tol = 100 * std::numeric_limits<dfloat>::epsilon();
static_assert(err < tol && err > -tol);

/* ----------------------------------------------------------------------------
 * 1. Square Root Equivalency (Exponent = 0.5)
 * ------------------------------------------------------------------------- */
static_assert(isClose(constexprPow(2.0_df, 0.5_df), sqrtt(2.0_df)), "Failed: constexprPow(2.0, 0.5) mismatch with sqrtt(2.0)");

static_assert(isClose(constexprPow(0.0091552734375_df, 0.5_df), sqrtt(0.0091552734375_df)), "Failed: Small base square root mismatch");

/* ----------------------------------------------------------------------------
 * 2. Integer Power Fast-Paths & Boundary Exponents
 * ------------------------------------------------------------------------- */
static_assert(constexprPow(5.5_df, 0.0_df) == 1.0_df, "Failed: Zero exponent identity (x^0 = 1)");

static_assert(constexprPow(1.0_df, 7.8_df) == 1.0_df, "Failed: Unit base identity (1^x = 1)");

static_assert(isClose(constexprPow(3.0_df, 3.0_df), 27.0_df), "Failed: Integer cube (3^3 = 27)");

static_assert(isClose(constexprPow(2.0_df, -2.0_df), 0.25_df), "Failed: Negative integer power (2^-2 = 0.25)");

/* ----------------------------------------------------------------------------
 * 3. Exact Roots Across Non-Newtonian Range (n_index in [0.1, 10.0])
 * ------------------------------------------------------------------------- */
// Extreme shear-thinning index (n = 0.1): 1024^0.1 = 2
static_assert(isClose(constexprPow(1024.0_df, 0.1_df), 2.0_df), "Failed: Flow index n = 0.1 (1024^0.1 = 2)");

// Moderate shear-thinning index (n = 0.25): 16^0.25 = 2
static_assert(isClose(constexprPow(16.0_df, 0.25_df), 2.0_df), "Failed: Flow index n = 0.25 (16^0.25 = 2)");

// Dilatant / Shear-thickening index (n = 3.0): 8^(1/3) = 2
static_assert(isClose(constexprPow(8.0_df, 1.0_df / 3.0_df), 2.0_df), "Failed: Flow index n = 3.0 (8^(1/3) = 2)");

// High flow behavior index (n = 10.0): 2^10 = 1024
static_assert(isClose(constexprPow(2.0_df, 10.0_df), 1024.0_df), "Failed: Flow index n = 10.0 (2^10 = 1024)");

/* ----------------------------------------------------------------------------
 * 4. Algebraic Identity Verification
 * ------------------------------------------------------------------------- */
// Product rule: x^a * x^b = x^(a + b)
constexpr dfloat base_val = 0.05_df;
constexpr dfloat exp_a = 0.3_df;
constexpr dfloat exp_b = 0.45_df;

static_assert(isClose(constexprPow(base_val, exp_a) * constexprPow(base_val, exp_b), constexprPow(base_val, exp_a + exp_b)), "Failed: Product rule x^a * x^b = x^(a+b)");

// Inverse relation: x^a * x^(-a) = 1.0
static_assert(isClose(constexprPow(base_val, 1.7_df) * constexprPow(base_val, -1.7_df), 1.0_df), "Failed: Multiplicative inverse x^a * x^-a = 1");

// Power of a power: (x^a)^b = x^(a * b)
static_assert(isClose(constexprPow(constexprPow(3.0_df, 0.4_df), 2.5_df), 3.0_df), "Failed: Power rule (x^a)^b = x^(a*b)");

#endif // HEPHFLOW_SKIP_CONSTEXPR_MATH_TESTS


#endif //__VAR_H
