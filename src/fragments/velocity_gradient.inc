// Centered velocity differences, one-sided at walls.
const dfloat* uxHaloBack = stepParity ? macroInterfaceGPUux.auxZ_1 : macroInterfaceGPUuxCopy.auxZ_1;
const dfloat* uxHaloFront = stepParity ? macroInterfaceGPUux.auxZ_0 : macroInterfaceGPUuxCopy.auxZ_0;
const dfloat* uyHaloBack = stepParity ? macroInterfaceGPUuy.auxZ_1 : macroInterfaceGPUuyCopy.auxZ_1;
const dfloat* uyHaloFront = stepParity ? macroInterfaceGPUuy.auxZ_0 : macroInterfaceGPUuyCopy.auxZ_0;
const dfloat* uzHaloBack = stepParity ? macroInterfaceGPUuz.auxZ_1 : macroInterfaceGPUuzCopy.auxZ_1;
const dfloat* uzHaloFront = stepParity ? macroInterfaceGPUuz.auxZ_0 : macroInterfaceGPUuzCopy.auxZ_0;

dfloat ux_xm1 = gradientXm(M_UX_INDEX, 0);
dfloat uy_xm1 = gradientXm(M_UY_INDEX, 1);
dfloat uz_xm1 = gradientXm(M_UZ_INDEX, 2);

dfloat ux_xp1 = gradientXp(M_UX_INDEX, 0);
dfloat uy_xp1 = gradientXp(M_UY_INDEX, 1);
dfloat uz_xp1 = gradientXp(M_UZ_INDEX, 2);

dfloat ux_ym1 = gradientYm(M_UX_INDEX, 0);
dfloat uy_ym1 = gradientYm(M_UY_INDEX, 1);
dfloat uz_ym1 = gradientYm(M_UZ_INDEX, 2);

dfloat ux_yp1 = gradientYp(M_UX_INDEX, 0);
dfloat uy_yp1 = gradientYp(M_UY_INDEX, 1);
dfloat uz_yp1 = gradientYp(M_UZ_INDEX, 2);

dfloat ux_zm1 = gradientZm(M_UX_INDEX, 0, uxHaloBack);
dfloat uy_zm1 = gradientZm(M_UY_INDEX, 1, uyHaloBack);
dfloat uz_zm1 = gradientZm(M_UZ_INDEX, 2, uzHaloBack);

dfloat ux_zp1 = gradientZp(M_UX_INDEX, 0, uxHaloFront);
dfloat uy_zp1 = gradientZp(M_UY_INDEX, 1, uyHaloFront);
dfloat uz_zp1 = gradientZp(M_UZ_INDEX, 2, uzHaloFront);

dfloat duxdx_t30 = (ux_xp1 - ux_xm1) *0.5_df;
dfloat duydx_t30 = (uy_xp1 - uy_xm1) *0.5_df;
dfloat duzdx_t30 = (uz_xp1 - uz_xm1) *0.5_df;

dfloat duxdy_t30 = (ux_yp1 - ux_ym1) *0.5_df;
dfloat duydy_t30 = (uy_yp1 - uy_ym1) *0.5_df;
dfloat duzdy_t30 = (uz_yp1 - uz_ym1) *0.5_df;

dfloat duxdz_t30 = (ux_zp1 - ux_zm1) *0.5_df;
dfloat duydz_t30 = (uy_zp1 - uy_zm1) *0.5_df;
dfloat duzdz_t30 = (uz_zp1 - uz_zm1) *0.5_df;

if ((nodeType & 0b01010101) == 0b01010101) { // wall west
    duxdx_t30 = (ux_xp1 - ux_t30);
    duydx_t30 = (uy_xp1 - uy_t30);
    duzdx_t30 = (uz_xp1 - uz_t30);
}
if ((nodeType & 0b10101010) == 0b10101010) { // wall east
    duxdx_t30 = (ux_t30 - ux_xm1);
    duydx_t30 = (uy_t30 - uy_xm1);
    duzdx_t30 = (uz_t30 - uz_xm1);
}
if ((nodeType & 0b00110011) == 0b00110011) { // wall south
    duxdy_t30 = (ux_yp1 - ux_t30);
    duydy_t30 = (uy_yp1 - uy_t30);
    duzdy_t30 = (uz_yp1 - uz_t30);
}
if ((nodeType & 0b11001100) == 0b11001100) { // wall north
    duxdy_t30 = (ux_t30 - ux_ym1);
    duydy_t30 = (uy_t30 - uy_ym1);
    duzdy_t30 = (uz_t30 - uz_ym1);
}
if ((nodeType & 0b00001111) == 0b00001111) { // wall back
    duxdz_t30 = (ux_zp1 - ux_t30);
    duydz_t30 = (uy_zp1 - uy_t30);
    duzdz_t30 = (uz_zp1 - uz_t30);
}
if ((nodeType & 0b11110000) == 0b11110000) { // wall front
    duxdz_t30 = (ux_t30 - ux_zm1);
    duydz_t30 = (uy_t30 - uy_zm1);
    duzdz_t30 = (uz_t30 - uz_zm1);
}
