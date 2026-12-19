/* ============================================================================
 * CONSTANTS CONFIGURATION
 * Case: 001_parallelPlates_D3Q27
 * Description: Poiseuille flow between parallel plates with D3Q27
 * ========================================================================== */

/* --------------------- SIMULATION SCALE --------------------- */
constexpr int SCALE = 1;                    // Grid scaling factor

/* --------------------- DIMENSIONLESS NUMBERS --------------------- */
constexpr dfloat RE = 10;                   // Reynolds number

/* --------------------- TIME STEPPING --------------------- */
#ifdef TESTS
constexpr int N_STEPS = 8000 * TEST_SCALE * TEST_SCALE;
#else
constexpr int N_STEPS = 200000;             // Total simulation steps
#endif // TESTS
constexpr int INI_STEP = 0;                 // Initial step (for restarts)

/* --------------------- GRID DIMENSIONS --------------------- */
#ifdef TESTS
constexpr int N = 32 * TEST_SCALE;
#else
constexpr int N = 256 * SCALE;              // Reference grid size
#endif // TESTS
constexpr int NX = 8;                       // Grid size in X (thin channel)
constexpr int NY = N;                       // Grid size in Y (channel height)
constexpr int NZ = 8;                       // Grid size in Z (thin channel)
constexpr int NZ_TOTAL = NZ;                // Total grid size in Z (multi-GPU)

/* --------------------- REFERENCE VALUES --------------------- */
constexpr dfloat U_MAX = 0.1;               // Maximum/reference velocity
constexpr dfloat L = N;                     // Reference length

/* --------------------- BODY FORCES --------------------- */
constexpr dfloat FX = 0.0;                  // Force in X direction
constexpr dfloat FY = 0.0;                  // Force in Y direction
#ifdef TESTS
constexpr dfloat FZ = 1e-5_df;
#else
constexpr dfloat FZ = 1e-6;                 // Force in Z direction (flow driving)
#endif // TESTS

/* --------------------- INITIAL CONDITIONS --------------------- */
constexpr dfloat RHO_0 = 1.0;               // Initial density
constexpr dfloat U_0_X = 0.0;               // Initial velocity X
constexpr dfloat U_0_Y = 0.0;               // Initial velocity Y
constexpr dfloat U_0_Z = 0.0;               // Initial velocity Z

/* --------------------- BOUNDARY CONDITION VALUES --------------------- */
__device__ const dfloat UX_BC[4] = {0, 0, 0, 0};
__device__ const dfloat UY_BC[4] = {0, 0, 0, 0};
__device__ const dfloat UZ_BC[4] = {0, 0, 0, 0};
__device__ const dfloat RHO_BC[4] = {RHO_0, RHO_0, RHO_0, RHO_0};

/* --------------------- BOUNDARY CONDITION TYPES --------------------- */
#define BC_X_PERIODIC
#define BC_Y_WALL
#define BC_Z_PERIODIC

/* --------------------- FLUID PROPERTIES --------------------- */
#ifdef TESTS
constexpr dfloat VISC = 1.0_df / 6.0_df;
#else
constexpr dfloat VISC = 0.8;                // Kinematic viscosity
#endif // TESTS
constexpr dfloat TAU = 0.5 + 3.0*VISC;      // Relaxation time
constexpr dfloat MACH_NUMBER = U_MAX/0.57735026918962; // Mach number