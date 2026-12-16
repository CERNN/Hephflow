// Previous-step neighbor values for finite differences.
//
// fMom is updated in place. Neighbors inside this block are still old here,
// because no lane stores its moments before a later block barrier. Neighbors in
// other blocks may already be new, so they come from gradientHalo. Neighbors
// across the Z ends of the GPU slab come from the macro halos.
const int gradientPlaneIdx = x + y * NX;

const auto gradientXm = [&](int moment, int component) {
    return (tx == 0) ? gradientHalo.X_1[g_idxGradientHaloX(ty, tz, component, bxm1, by, bz)] : fMom[idxMom(tx - 1, ty, tz, moment, bx, by, bz)];
};
const auto gradientXp = [&](int moment, int component) {
    return (tx == BLOCK_NX - 1 || x == NX - 1) ? gradientHalo.X_0[g_idxGradientHaloX(ty, tz, component, bxp1, by, bz)] : fMom[idxMom(tx + 1, ty, tz, moment, bx, by, bz)];
};
const auto gradientYm = [&](int moment, int component) {
    return (ty == 0) ? gradientHalo.Y_1[g_idxGradientHaloY(tx, tz, component, bx, bym1, bz)] : fMom[idxMom(tx, ty - 1, tz, moment, bx, by, bz)];
};
const auto gradientYp = [&](int moment, int component) {
    return (ty == BLOCK_NY - 1 || y == NY - 1) ? gradientHalo.Y_0[g_idxGradientHaloY(tx, tz, component, bx, byp1, bz)] : fMom[idxMom(tx, ty + 1, tz, moment, bx, by, bz)];
};
const auto gradientZm = [&](int moment, int component, const gpuDirection& macroHalo) {
    if (z_local == 0) return macroHalo.auxZ_1[gradientPlaneIdx];
    return (tz == 0) ? gradientHalo.Z_1[g_idxGradientHaloZ(tx, ty, component, bx, by, bzm1)] : fMom[idxMom(tx, ty, tz - 1, moment, bx, by, bz)];
};
const auto gradientZp = [&](int moment, int component, const gpuDirection& macroHalo) {
    if (z_local + 1 >= localNZ) return macroHalo.auxZ_0[gradientPlaneIdx];
    return (tz == BLOCK_NZ - 1) ? gradientHalo.Z_0[g_idxGradientHaloZ(tx, ty, component, bx, by, bzp1)] : fMom[idxMom(tx, ty, tz + 1, moment, bx, by, bz)];
};
