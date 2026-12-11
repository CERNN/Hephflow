/**
 *  @file ibmVar.h
 *  Contributors history:
 *  @author Waine Jr. (waine@alunos.utfpr.edu.br)
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @author Ricardo de Souza
 *  @brief variables for IBM
 *  @version 0.4.0
 *  @date 01/09/2025
 */


#ifndef __IBM_VAR_H
#define __IBM_VAR_H

#include "../../../var.h"
#include <stdio.h>
#include <math.h>

#ifdef PARTICLE_MODEL

// Multi-direct-forcing controls. Cases may override these before including
// the particle model headers.
#ifndef IBM_MAX_ITERATION
#define IBM_MAX_ITERATION 1
#endif

#ifndef IBM_FORCE_RELAXATION
#define IBM_FORCE_RELAXATION 1.0_df
#endif

#ifndef IBM_VELOCITY_TOL
#define IBM_VELOCITY_TOL 1.0e-5_df
#endif
//#define IBM_DEBUG

#define IBM_PARTICLE_UPDATE_INTERVAL (0)

#define IBM_PARTICLE_UPDATE_DIST (0.0)

#define IBM_MOVEMENT_DISCRETIZATION (0.5)

#define IBM_EULER_UPDATE_DIST (0.0)
#define IBM_PARTICLE_SHELL_THICKNESS (1.0)

/* ------------------------ THREADS AND GRIDS FOR IBM ----------------------- */


/* -------------------------------------------------------------------------- */

// Some prints to test IBM
//#define IBM_DEBUG

#ifdef PARTICLE_MODEL
// Border size is the number of ghost nodes in one size of z for each GPU. 
// These nodes are used for IBM force/macroscopics update/sync
#define MACR_BORDER_NODES (2+(int)((IBM_EULER_UPDATE_DIST+IBM_PARTICLE_SHELL_THICKNESS)+0.99999999)) 
#else
#define MACR_BORDER_NODES (0)
#endif

#endif //PARTICLE_MODEL
#endif // !__IBM_VAR_H


