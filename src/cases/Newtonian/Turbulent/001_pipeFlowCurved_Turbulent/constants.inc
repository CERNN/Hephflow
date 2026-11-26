/* ============================================================================
 * CONSTANTS CONFIGURATION
 * Case: Turbulent Newtonian flow through a circular pipe
 * Set DELTA only to change the reference pipe radius / grid scale.
 * NX, NY and NZ are rounded up to multiples of 8.
 * ========================================================================== */

/* --------------------- USER INPUT: SET DELTA --------------------- */
constexpr int DELTA = 104;                    // Pipe radius, lattice units
#define CURVED_BOUNDARY_CONDITION
/* --------------------- COMPILE-TIME HELPERS --------------------- */
constexpr int roundUpTo8(int n) { return ((n + 7) / 8) * 8; }

/* --------------------- FLOW / TURBULENCE TARGETS --------------------- */
constexpr dfloat RE_TAU = 180.0;
constexpr dfloat U_TAU = 0.005;               // Friction velocity (lattice units)
constexpr dfloat U_BULK = 14.73 * U_TAU;      // Reference estimate, not imposed
constexpr dfloat U_CENTERLINE = 19.31 * U_TAU;// Reference estimate, not imposed
constexpr dfloat U_MAX = U_CENTERLINE;
constexpr dfloat MACH_NUMBER = U_MAX / 0.57735026918962;

/* --------------------- GRID DIMENSIONS --------------------- */
constexpr int WALL_PADDING = 8;                // Grid padding around pipe diameter
constexpr int NX = roundUpTo8(2 * DELTA + WALL_PADDING);
constexpr int NY = NX;
constexpr int NZ = roundUpTo8(12 * DELTA);     // Streamwise length = 12 Delta
constexpr int NZ_TOTAL = NZ;                   // Multi-GPU total streamwise size
constexpr int N = DELTA;                       // Reference scale retained for utilities

/* --------------------- DUCT GEOMETRY --------------------- */
constexpr dfloat DUCT_CENTER_X = NX / 2.0;
constexpr dfloat DUCT_CENTER_Y = NY / 2.0;
constexpr dfloat PIPE_RADIUS = DELTA;
constexpr int N_RADIAL_BINS = static_cast<int>(PIPE_RADIUS + 0.5);
constexpr dfloat L = PIPE_RADIUS;

/* --------------------- BODY FORCES --------------------- */
constexpr dfloat FX = 0.0;
constexpr dfloat FY = 0.0;
// For fully developed pipe flow: tau_w = rho*FZ*R/2.
constexpr dfloat FZ = 2.0 * U_TAU * U_TAU / PIPE_RADIUS;

/* --------------------- INITIAL CONDITIONS --------------------- */
constexpr dfloat RHO_0 = 1.0;
constexpr dfloat U_0_X = 0.0;
constexpr dfloat U_0_Y = 0.0;
constexpr dfloat U_0_Z = 0.0;

/* --------------------- BOUNDARY CONDITION VALUES --------------------- */
__device__ const dfloat UX_BC[4] = {0, 0, 0, 0};
__device__ const dfloat UY_BC[4] = {0, 0, 0, 0};
__device__ const dfloat UZ_BC[4] = {0, 0, 0, 0};
__device__ const dfloat RHO_BC[4] = {RHO_0, RHO_0, RHO_0, RHO_0};

/* --------------------- BOUNDARY CONDITION TYPES --------------------- */
#define BC_X_WALL
#define BC_Y_WALL
#define BC_Z_PERIODIC

/* --------------------- FLUID PROPERTIES --------------------- */
constexpr dfloat VISC = PIPE_RADIUS * U_TAU / RE_TAU;
constexpr dfloat TAU = 0.5 + 3.0 * VISC;

static inline fluidPhaseProps makeCasePhaseProps(){
    fluidPhaseProps pp{};
    pp.nnf.type = FLUID_NEWTONIAN;
    pp.nnf.hasLambda = false;
    pp.ve.type = VE_NEWTONIAN;
    return pp;
}
#define CASE_PHASE_PROPS makeCasePhaseProps()

/* --------------------- TIME STEPPING --------------------- */
// ETT convention used here: ETT = Delta / U_TAU, in lattice time steps.
constexpr int T_DEV_ETT = 50;
constexpr int T_STA_ETT = 300;
constexpr int TOTAL_ETT = T_DEV_ETT + T_STA_ETT;
constexpr int N_STEPS = static_cast<int>(TOTAL_ETT * DELTA / U_TAU + 0.5);
constexpr int INI_STEP = 0;
constexpr int STEPS_PER_ETT_EXPORT = 40;
constexpr int EXPORT_INTERVAL = static_cast<int>(DELTA / U_TAU / STEPS_PER_ETT_EXPORT + 0.5);
constexpr int N_EXPORTS = static_cast<int>(T_STA_ETT * STEPS_PER_ETT_EXPORT + 0.5);

/* --------------------- CHECKPOINT / LOAD --------------------- */
#define LOAD_CHECKPOINT false
#define SIMULATION_FOLDER_LOAD_CHECKPOINT "TEST"
#define CHECKPOINT_SAVE false
#define LOAD_FIELD false
#define LOAD_FIELD_STEP 0

/* --------------------- PIPE WALL CONFIGURATION --------------------- */
#define FORCE_VOXEL_BC_BUILDING
#define EXTERNAL_DUCT_BC
#ifdef EXTERNAL_DUCT_BC
    #define OUTER_RADIUS PIPE_RADIUS
    #define EXTERNAL_DUCT_BC_RADIUS PIPE_RADIUS
    #define OUTER_VELOCITY 0.0
    #define OUTER_ROTATION 0.0
#endif

/* --------------------- OPTIONAL SANITY CHECKS --------------------- */
static_assert(NX % 8 == 0, "NX must be divisible by 8");
static_assert(NY % 8 == 0, "NY must be divisible by 8");
static_assert(NZ % 8 == 0, "NZ must be divisible by 8");
