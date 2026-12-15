// Conformation-component collision shared by all six stored components.
// The including wrapper defines SCALAR_VAR and SCALAR_FLUX_X/Y/Z.
SCALAR_VAR = SCALAR_VAR;

SCALAR_FLUX_X = SCALAR_FLUX_X + CONF_OMEGA * (SCALAR_VAR * ux_t30 - SCALAR_FLUX_X);
SCALAR_FLUX_Y = SCALAR_FLUX_Y + CONF_OMEGA * (SCALAR_VAR * uy_t30 - SCALAR_FLUX_Y);
SCALAR_FLUX_Z = SCALAR_FLUX_Z + CONF_OMEGA * (SCALAR_VAR * uz_t30 - SCALAR_FLUX_Z);
