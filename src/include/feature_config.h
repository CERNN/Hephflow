/**
 *  @file feature_config.h
 *  @brief Feature flags and model configuration macros
 *  @version 0.4.0
 *  @date 27/12/2025
 */

#ifndef __FEATURE_CONFIG_H
#define __FEATURE_CONFIG_H

/* ====================== POPULATION STREAMING ====================== */

// Select exactly one interface streaming layout at compile time. The build
// script defines one of these; AA remains the fallback for direct builds.
#if defined(STREAMING_AA_STD) || defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)
    #ifndef STREAMING_AA
        #define STREAMING_AA
#endif // STREAMING_AA
#endif // defined(STREAMING_AA_STD) || defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)

#if defined(STREAMING_AA) && defined(STREAMING_AB)
    #error "Select exactly one population streaming scheme: STREAMING_AA or STREAMING_AB"
#elif !defined(STREAMING_AA) && !defined(STREAMING_AB)
    #define STREAMING_AA
#endif // defined(STREAMING_AA) && defined(STREAMING_AB)

#if (defined(STREAMING_AA_STD) + defined(STREAMING_AA_ESOTERIC_PULL) + defined(STREAMING_AA_ESOTERIC_TWIST) + defined(STREAMING_AA_ESOTERIC_PUSH)) > 1
    #error "Select only one AA streaming method"
#endif // (defined(STREAMING_AA_STD) + defined(STREAMING_AA_ESOTERIC_PULL) + defined(STREAMING_AA_ESOTERIC_TWIST) + defined(STREAMING_AA_ESOTERIC_PUSH)) > 1

#if defined(STREAMING_AA) && !defined(STREAMING_AA_STD) && !defined(STREAMING_AA_ESOTERIC_PULL) && !defined(STREAMING_AA_ESOTERIC_TWIST) && !defined(STREAMING_AA_ESOTERIC_PUSH)
    #define STREAMING_AA_STD
#endif // defined(STREAMING_AA) && !defined(STREAMING_AA_STD) && !defined(STREAMING_AA_ESOTERIC_PULL) && !defined(STREAMING_AA_ESOTERIC_TWIST) && !defined(STREAMING_AA_ESOTERIC_PUSH)

#if defined(STREAMING_AB) && (defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH))
    #error "AA esoteric streaming methods cannot be combined with STREAMING_AB"
#endif // defined(STREAMING_AB) && (defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH))

#if (defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)) && !defined(D3Q19)
    #error "AA esoteric streaming methods currently support D3Q19 only"
#endif // (defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)) && !defined(D3Q19)

#if defined(STREAMING_AB) && defined(OVERLAP_HALO_TRANSFERS)
    #error "STREAMING_AB is not compatible with OVERLAP_HALO_TRANSFERS"
#endif // defined(STREAMING_AB) && defined(OVERLAP_HALO_TRANSFERS)

/* ============================== MODEL MACROS ============================= */

#if defined(VISCOELASTIC_MODEL) && !defined(CONFORMATION_TENSOR)
    #define CONFORMATION_TENSOR
#endif // defined(VISCOELASTIC_MODEL) && !defined(CONFORMATION_TENSOR)

#if defined(CONFORMATION_TENSOR)
    // Canonical conformation representation selector.
    #define CONF_REP_STANDARD 0
    #define CONF_REP_LOG      1
    #define CONF_REP_SQRT     2

    #ifndef CONF_REPRESENTATION
        #define CONF_REPRESENTATION CONF_REP_STANDARD
#endif // CONF_REPRESENTATION

    #if CONF_REPRESENTATION < CONF_REP_STANDARD || \
        CONF_REPRESENTATION > CONF_REP_SQRT
        #error "Invalid CONF_REPRESENTATION"
#endif // CONF_REPRESENTATION < CONF_REP_STANDARD ||

    #define CONF_FORCE_GRAD_EXISTING           0
    #define CONF_FORCE_GRAD_FRECHET            1
    #define CONF_FORCE_GRAD_DIRECT_STRESS_HALO 2

    #ifndef CONF_FORCE_GRADIENT
        #if CONF_REPRESENTATION == CONF_REP_LOG
            #define CONF_FORCE_GRADIENT CONF_FORCE_GRAD_FRECHET
        #elif CONF_REPRESENTATION == CONF_REP_SQRT
            #define CONF_FORCE_GRADIENT CONF_FORCE_GRAD_DIRECT_STRESS_HALO
        #else
            #define CONF_FORCE_GRADIENT CONF_FORCE_GRAD_EXISTING
#endif // CONF_REPRESENTATION == CONF_REP_LOG
#endif // CONF_FORCE_GRADIENT

    #if CONF_FORCE_GRADIENT < CONF_FORCE_GRAD_EXISTING || \
        CONF_FORCE_GRADIENT > CONF_FORCE_GRAD_DIRECT_STRESS_HALO
        #error "Invalid CONF_FORCE_GRADIENT"
#endif // CONF_FORCE_GRADIENT < CONF_FORCE_GRAD_EXISTING ||
    #if CONF_REPRESENTATION == CONF_REP_STANDARD && \
        CONF_FORCE_GRADIENT == CONF_FORCE_GRAD_FRECHET
        #error "Frechet force gradients are only defined for log conformation"
#endif // CONF_REPRESENTATION == CONF_REP_STANDARD &&
    #if CONF_REPRESENTATION == CONF_REP_SQRT && \
        CONF_FORCE_GRADIENT != CONF_FORCE_GRAD_DIRECT_STRESS_HALO
        #error "Square-root conformation requires the direct polymer-stress halo force path"
#endif // CONF_REPRESENTATION == CONF_REP_SQRT &&

    #if CONF_FORCE_GRADIENT == CONF_FORCE_GRAD_DIRECT_STRESS_HALO
        #define CONFORMATION_DIRECT_STRESS_HALO
#endif // CONF_FORCE_GRADIENT == CONF_FORCE_GRAD_DIRECT_STRESS_HALO

    // Transformed representations need immutable neighboring physical-A values
    // to map the auxiliary LBM diffusion back to the same physical equation as
    // the standard representation.  The direct force path reuses this halo.
    #if CONF_REPRESENTATION != CONF_REP_STANDARD || \
        defined(CONFORMATION_DIRECT_STRESS_HALO)
        #define CONFORMATION_PHYSICAL_A_HALO
        #if defined(PHI_DIST)
            #error "The physical-A halo has not been audited for phase blending"
#endif // defined(PHI_DIST)
        #if defined(CURVED_BOUNDARY_CONDITION)
            #error "The physical-A halo has not been audited for curved boundaries"
#endif // defined(CURVED_BOUNDARY_CONDITION)
        #if defined(OVERLAP_HALO_TRANSFERS)
            #error "The physical-A halo is incompatible with split/overlapped launches"
#endif // defined(OVERLAP_HALO_TRANSFERS)
#endif // CONF_REPRESENTATION != CONF_REP_STANDARD ||

    #if defined(VE_FORCE_LEGACY_COEFFICIENT) && defined(VE_FORCE_FULL_DIVERGENCE)
        #error "Select exactly one viscoelastic force policy"
    #elif !defined(VE_FORCE_LEGACY_COEFFICIENT) && !defined(VE_FORCE_FULL_DIVERGENCE)
        #define VE_FORCE_LEGACY_COEFFICIENT
#endif // defined(VE_FORCE_LEGACY_COEFFICIENT) && defined(VE_FORCE_FULL_DIVERGENCE)
#endif // defined(CONFORMATION_TENSOR)

// In-kernel finite differences need the previous value of every neighbor. The
// collision kernel overwrites fMom in place, so neighbors in other CUDA blocks
// are read from face copies published between timesteps. The direct-stress path
// takes conformation neighbors from the physical-A halo instead.
#ifdef COMPUTE_VEL_GRADIENT_FINITE_DIFFERENCE
    #define GRADIENT_HALO_VELOCITY
#endif // COMPUTE_VEL_GRADIENT_FINITE_DIFFERENCE
#if defined(CONFORMATION_TENSOR) && defined(COMPUTE_CONF_GRADIENT_FINITE_DIFFERENCE) && !defined(CONFORMATION_DIRECT_STRESS_HALO)
    #define GRADIENT_HALO_CONFORMATION
#endif // defined(CONFORMATION_TENSOR) && defined(COMPUTE_CONF_GRADIENT_FINITE_DIFFERENCE) && !defined(CONFORMATION_DIRECT_STRESS_HALO)
#if defined(GRADIENT_HALO_VELOCITY) || defined(GRADIENT_HALO_CONFORMATION)
    #define GRADIENT_FACE_HALO
#endif // defined(GRADIENT_HALO_VELOCITY) || defined(GRADIENT_HALO_CONFORMATION)

#if defined(POWERLAW) || defined(BINGHAM) || defined(BI_VISCOSITY) || defined(HERSCHEL_BULKLEY) || defined(KEE_TURCOTEE)
    #define OMEGA_FIELD
    #define NON_NEWTONIAN_FLUID
    #define COMPUTE_SHEAR
#endif  //POWERLAW || BINGHAM || BI_VISCOSITY || HERSCHEL_BULKLEY || KEE_TURCOTEE

#if defined(LAMBDA_MODEL)
    #define OMEGA_FIELD
    #define NON_NEWTONIAN_FLUID
    #define COMPUTE_SHEAR
#endif //LAMBDA_MODEL

#if defined(LES_MODEL)
    #define OMEGA_FIELD
    #define COMPUTE_SHEAR
#endif //LES_MODEL

#if defined(PHI_DIST)
    #define COMPUTE_SHEAR
    #define NON_NEWTONIAN_FLUID
    #define OMEGA_FIELD

    // Cases without an explicit wetting model use neutral 90-degree wetting.
    // Contact-angle cases override this with cos(contact_angle).
    #ifndef PHASE_WETTING_COSINE
        #define PHASE_WETTING_COSINE 0.0_df
    #endif // PHASE_WETTING_COSINE

    /* Cases select the high-level phase method in model.inc. */
    #if defined(METHOD_CAHN_HILLIARD) && defined(METHOD_ALLEN_CAHN)
        #error "Select only one phase method in model.inc"
#endif // defined(METHOD_CAHN_HILLIARD) && defined(METHOD_ALLEN_CAHN)
    #if defined(METHOD_CAHN_HILLIARD) && \
        !defined(PHASE_TRANSPORT_CAHN_HILLIARD) && \
        !defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN)
        #define PHASE_TRANSPORT_CAHN_HILLIARD
#endif // defined(METHOD_CAHN_HILLIARD) &&
    #if defined(METHOD_ALLEN_CAHN) && \
        !defined(PHASE_TRANSPORT_CAHN_HILLIARD) && \
        !defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN)
        #define PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN
#endif // defined(METHOD_ALLEN_CAHN) &&

    /* Default force; define PHASE_FORCE_CSF explicitly to override it. */
    #if !defined(PHASE_FORCE_CHEMICAL_POTENTIAL) && \
        !defined(PHASE_FORCE_CSF)
        #define PHASE_FORCE_CHEMICAL_POTENTIAL
#endif // !defined(PHASE_FORCE_CHEMICAL_POTENTIAL) &&

    #if (defined(PHASE_TRANSPORT_CAHN_HILLIARD) + \
         defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN)) != 1
        #error "PHI_DIST requires exactly one phase transport model"
#endif // (defined(PHASE_TRANSPORT_CAHN_HILLIARD) +
    #if (defined(PHASE_FORCE_CHEMICAL_POTENTIAL) + \
         defined(PHASE_FORCE_CSF)) != 1
        #error "PHI_DIST requires exactly one phase capillary-force model"
#endif // (defined(PHASE_FORCE_CHEMICAL_POTENTIAL) +
    #if defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN) && \
        !defined(INTERFACE_SHARPENING)
        #error "Conservative Allen-Cahn requires INTERFACE_SHARPENING"
#endif // defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN) &&

    #if defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN)
        static_assert(M_AC >= 0.0_df, "M_AC must be non-negative");
        static_assert(PHI_INTERFACE_WIDTH > 0.0_df, "PHI_INTERFACE_WIDTH must be positive");
        static_assert(PHI_NORMAL_EPS > 0.0_df, "PHI_NORMAL_EPS must be positive");
#endif // defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN)

    #if defined(PHASE_TRANSPORT_CAHN_HILLIARD) || \
        defined(PHASE_FORCE_CHEMICAL_POTENTIAL)
        #define PHASE_NEEDS_CHEMICAL_POTENTIAL
#endif // defined(PHASE_TRANSPORT_CAHN_HILLIARD) ||
    #if defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN) || \
        defined(PHASE_FORCE_CSF)
        #define PHASE_NEEDS_NORMAL_HALOS
#endif // defined(PHASE_TRANSPORT_CONSERVATIVE_ALLEN_CAHN) ||

    #ifndef PHI_CLAMP_ENABLED
        #define PHI_CLAMP_ENABLED 1
#endif // PHI_CLAMP_ENABLED
    #if (PHI_CLAMP_ENABLED != 0) && (PHI_CLAMP_ENABLED != 1)
        #error "PHI_CLAMP_ENABLED must be 0 or 1"
#endif // (PHI_CLAMP_ENABLED != 0) && (PHI_CLAMP_ENABLED != 1)
#endif //PHI_DIST


#if defined(HO_RR) || defined(HOME_LBM)
    #define HIGH_ORDER_COLLISION
#endif // HO_RR || HOME_LBM

/* ======================= GHOST INTERFACE OPTIMIZATION ====================== */

// Cooperative ghost-population load and save selections are independent and
// default off. Select at most one direction set for loads and one for saves.
// Available suffixes: X, Y, Z, XY, XZ, YZ, and ALL.
// #define COOPERATIVE_GHOST_LOAD_X
// #define COOPERATIVE_GHOST_SAVE_X

#if (defined(COOPERATIVE_GHOST_LOAD_X) + defined(COOPERATIVE_GHOST_LOAD_Y) + \
     defined(COOPERATIVE_GHOST_LOAD_Z) + defined(COOPERATIVE_GHOST_LOAD_XY) + \
     defined(COOPERATIVE_GHOST_LOAD_XZ) + defined(COOPERATIVE_GHOST_LOAD_YZ) + \
     defined(COOPERATIVE_GHOST_LOAD_ALL)) > 1
    #error "Select at most one cooperative ghost-load direction set"
#endif // (defined(COOPERATIVE_GHOST_LOAD_X) + defined(COOPERATIVE_GHOST_LOAD_Y) +

#if (defined(COOPERATIVE_GHOST_SAVE_X) + defined(COOPERATIVE_GHOST_SAVE_Y) + \
     defined(COOPERATIVE_GHOST_SAVE_Z) + defined(COOPERATIVE_GHOST_SAVE_XY) + \
     defined(COOPERATIVE_GHOST_SAVE_XZ) + defined(COOPERATIVE_GHOST_SAVE_YZ) + \
     defined(COOPERATIVE_GHOST_SAVE_ALL)) > 1
    #error "Select at most one cooperative ghost-save direction set"
#endif // (defined(COOPERATIVE_GHOST_SAVE_X) + defined(COOPERATIVE_GHOST_SAVE_Y) +

#if defined(COOPERATIVE_GHOST_LOAD_X)
    #define COOPERATIVE_GHOST_LOAD_MASK 1
#elif defined(COOPERATIVE_GHOST_LOAD_Y)
    #define COOPERATIVE_GHOST_LOAD_MASK 2
#elif defined(COOPERATIVE_GHOST_LOAD_Z)
    #define COOPERATIVE_GHOST_LOAD_MASK 4
#elif defined(COOPERATIVE_GHOST_LOAD_XY)
    #define COOPERATIVE_GHOST_LOAD_MASK 3
#elif defined(COOPERATIVE_GHOST_LOAD_XZ)
    #define COOPERATIVE_GHOST_LOAD_MASK 5
#elif defined(COOPERATIVE_GHOST_LOAD_YZ)
    #define COOPERATIVE_GHOST_LOAD_MASK 6
#elif defined(COOPERATIVE_GHOST_LOAD_ALL)
    #define COOPERATIVE_GHOST_LOAD_MASK 7
#endif // defined(COOPERATIVE_GHOST_LOAD_X)

#if defined(COOPERATIVE_GHOST_SAVE_X)
    #define COOPERATIVE_GHOST_SAVE_MASK 1
#elif defined(COOPERATIVE_GHOST_SAVE_Y)
    #define COOPERATIVE_GHOST_SAVE_MASK 2
#elif defined(COOPERATIVE_GHOST_SAVE_Z)
    #define COOPERATIVE_GHOST_SAVE_MASK 4
#elif defined(COOPERATIVE_GHOST_SAVE_XY)
    #define COOPERATIVE_GHOST_SAVE_MASK 3
#elif defined(COOPERATIVE_GHOST_SAVE_XZ)
    #define COOPERATIVE_GHOST_SAVE_MASK 5
#elif defined(COOPERATIVE_GHOST_SAVE_YZ)
    #define COOPERATIVE_GHOST_SAVE_MASK 6
#elif defined(COOPERATIVE_GHOST_SAVE_ALL)
    #define COOPERATIVE_GHOST_SAVE_MASK 7
#endif // defined(COOPERATIVE_GHOST_SAVE_X)

#if defined(COOPERATIVE_GHOST_LOAD_MASK) || defined(COOPERATIVE_GHOST_SAVE_MASK)
    #if !defined(D3Q19)
        #error "Cooperative ghost transfer currently supports D3Q19 only"
#endif // !defined(D3Q19)
    #if defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)
        #error "Cooperative ghost transfer is not compatible with esoteric AA streaming"
#endif // defined(STREAMING_AA_ESOTERIC_PULL) || defined(STREAMING_AA_ESOTERIC_TWIST) || defined(STREAMING_AA_ESOTERIC_PUSH)
#endif // defined(COOPERATIVE_GHOST_LOAD_MASK) || defined(COOPERATIVE_GHOST_SAVE_MASK)

// Enable shared memory staging for ghost interface I/O.
// All 512 threads cooperatively load/store ghost face data through s_pop,
// replacing scattered surface-thread-only global memory access with coalesced
// block-wide transfers. Adds 3 extra __syncthreads() per timestep.
// #define USE_SHARED_GHOST_STAGING

#endif //__FEATURE_CONFIG_H
