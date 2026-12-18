/**
 * @file transportedFields.h
 * @brief Lists of the fields enabled in this build, used to generate per-field code.
 *
 * Define a macro for one field, pass it to a list, and undefine it:
 * @code
 * #define DECLARE_FIELD(field, moment, ...) dfloat* field;
 * TRANSPORTED_FIELDS(DECLARE_FIELD)
 * #undef DECLARE_FIELD
 * @endcode
 */
#ifndef TRANSPORTED_FIELDS_H
#define TRANSPORTED_FIELDS_H

#include "var.h"

/**
 * @name Transported scalar fields
 * X(field, moment, sectionId, featureBit) for every GQ population field in this build.
 *
 * moment is the index of the field value in fMom. The order, section IDs, and
 * feature bits are part of the checkpoint file format: append new fields,
 * never renumber existing ones.
 * @{
 */
#ifdef SECOND_DIST
    #define TRANSPORTED_FIELD_G(X) X(g, M2_C_INDEX, 3, 0)
#else
    #define TRANSPORTED_FIELD_G(X)
#endif // SECOND_DIST
#ifdef PHI_DIST
    #define TRANSPORTED_FIELD_PHI(X) X(phi, M3_PHI_INDEX, 4, 1)
#else
    #define TRANSPORTED_FIELD_PHI(X)
#endif // PHI_DIST
#ifdef LAMBDA_DIST
    #define TRANSPORTED_FIELD_LAMBDA(X) X(lambda, M4_LAMBDA_INDEX, 5, 2)
#else
    #define TRANSPORTED_FIELD_LAMBDA(X)
#endif // LAMBDA_DIST
#ifdef A_XX_DIST
    #define TRANSPORTED_FIELD_AXX(X) X(Axx, A_XX_C_INDEX, 6, 3)
#else
    #define TRANSPORTED_FIELD_AXX(X)
#endif // A_XX_DIST
#ifdef A_XY_DIST
    #define TRANSPORTED_FIELD_AXY(X) X(Axy, A_XY_C_INDEX, 7, 4)
#else
    #define TRANSPORTED_FIELD_AXY(X)
#endif // A_XY_DIST
#ifdef A_XZ_DIST
    #define TRANSPORTED_FIELD_AXZ(X) X(Axz, A_XZ_C_INDEX, 8, 5)
#else
    #define TRANSPORTED_FIELD_AXZ(X)
#endif // A_XZ_DIST
#ifdef A_YY_DIST
    #define TRANSPORTED_FIELD_AYY(X) X(Ayy, A_YY_C_INDEX, 9, 6)
#else
    #define TRANSPORTED_FIELD_AYY(X)
#endif // A_YY_DIST
#ifdef A_YZ_DIST
    #define TRANSPORTED_FIELD_AYZ(X) X(Ayz, A_YZ_C_INDEX, 10, 7)
#else
    #define TRANSPORTED_FIELD_AYZ(X)
#endif // A_YZ_DIST
#ifdef A_ZZ_DIST
    #define TRANSPORTED_FIELD_AZZ(X) X(Azz, A_ZZ_C_INDEX, 11, 8)
#else
    #define TRANSPORTED_FIELD_AZZ(X)
#endif // A_ZZ_DIST

/** @brief Conformation components only, in the order Axx, Axy, Axz, Ayy, Ayz, Azz. */
#define CONFORMATION_FIELDS(X) TRANSPORTED_FIELD_AXX(X) TRANSPORTED_FIELD_AXY(X) TRANSPORTED_FIELD_AXZ(X) TRANSPORTED_FIELD_AYY(X) TRANSPORTED_FIELD_AYZ(X) TRANSPORTED_FIELD_AZZ(X)
#define TRANSPORTED_FIELDS(X) TRANSPORTED_FIELD_G(X) TRANSPORTED_FIELD_PHI(X) TRANSPORTED_FIELD_LAMBDA(X) CONFORMATION_FIELDS(X)
/** @} */

/**
 * @name Macroscopic halo fields
 * X(field, moment, ...) for every moment exchanged between GPU slabs.
 * @{
 */
#define HYDRO_MACRO_FIELDS(X) X(rho, M_RHO_INDEX) X(ux, M_UX_INDEX) X(uy, M_UY_INDEX) X(uz, M_UZ_INDEX)

#ifdef PHASE_NEEDS_CHEMICAL_POTENTIAL
    #define PHASE_POTENTIAL_FIELD(X) X(mu, M3_MU_INDEX)
#else
    #define PHASE_POTENTIAL_FIELD(X)
#endif // PHASE_NEEDS_CHEMICAL_POTENTIAL
#ifdef PHI_DIST
    #define PHASE_DERIVATIVE_FIELDS(X) X(nx, M3_NX_INDEX) X(ny, M3_NY_INDEX) X(nz, M3_NZ_INDEX) PHASE_POTENTIAL_FIELD(X)
#else
    #define PHASE_DERIVATIVE_FIELDS(X)
#endif // PHI_DIST

/** @brief Halo fields other than density and velocity. */
#define SCALAR_MACRO_FIELDS(X) TRANSPORTED_FIELDS(X) PHASE_DERIVATIVE_FIELDS(X)
#define MACRO_HALO_FIELDS(X) HYDRO_MACRO_FIELDS(X) SCALAR_MACRO_FIELDS(X)
/** @} */

#endif // TRANSPORTED_FIELDS_H
