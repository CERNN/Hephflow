// Turbulent pipe-flow initial field, shared with the curved-boundary case.
const dfloat ub_f = 15.6;
const dfloat uc_f = 18.2;
const dfloat dx = static_cast<dfloat>(x) - DUCT_CENTER_X;
const dfloat dy = static_cast<dfloat>(y) - DUCT_CENTER_Y;
const dfloat radius = sqrt(dx*dx + dy*dy);

ux = 0.0;
uy = 0.0;
uz = 0.0;
rho = RHO_0;

if (radius < PIPE_RADIUS) {
    dfloat pos = (y < NY/2 ? y + 0.5 : NY - (y + 0.5));
    dfloat uz_log = (uc_f*U_TAU)*(pos/PIPE_RADIUS)*(pos/PIPE_RADIUS);
    uz = uz_log;

    // Same perturbation used by the curved-boundary case.
    const dfloat pert = 0.2;
    const int l = index;
    const int Nt = NUMBER_LBM_POP_NODES;
    uz += (ub_f*U_TAU)*pert*randomNumbers[l + z - Nt*((l + z)/Nt)];
    ux += (ub_f*U_TAU)*pert*randomNumbers[l + x - Nt*((l + x)/Nt)];
    uy += (ub_f*U_TAU)*pert*randomNumbers[l + y - Nt*((l + y)/Nt)];
}
