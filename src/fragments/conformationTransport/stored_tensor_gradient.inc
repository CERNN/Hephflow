// Centered finite differences of the transported symmetric tensor. Depending
// on CONF_REPRESENTATION, these components represent physical A or Psi=log(A).
// The full 3x3 derivative is required by nonlinear stress differentials and by
// the log-conformation Frechet force path.

// Fetch neighboring values for all six stored components.
const gpuDirection& AxxMacroHalo = stepParity ? macroInterfaceGPUAxx : macroInterfaceGPUAxxCopy;
const gpuDirection& AxyMacroHalo = stepParity ? macroInterfaceGPUAxy : macroInterfaceGPUAxyCopy;
const gpuDirection& AxzMacroHalo = stepParity ? macroInterfaceGPUAxz : macroInterfaceGPUAxzCopy;
const gpuDirection& AyyMacroHalo = stepParity ? macroInterfaceGPUAyy : macroInterfaceGPUAyyCopy;
const gpuDirection& AyzMacroHalo = stepParity ? macroInterfaceGPUAyz : macroInterfaceGPUAyzCopy;
const gpuDirection& AzzMacroHalo = stepParity ? macroInterfaceGPUAzz : macroInterfaceGPUAzzCopy;

dfloat Axx_xm1 = gradientXm(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT);
dfloat Axy_xm1 = gradientXm(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1);
dfloat Axz_xm1 = gradientXm(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2);
dfloat Ayy_xm1 = gradientXm(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3);
dfloat Ayz_xm1 = gradientXm(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4);
dfloat Azz_xm1 = gradientXm(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5);

dfloat Axx_xp1 = gradientXp(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT);
dfloat Axy_xp1 = gradientXp(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1);
dfloat Axz_xp1 = gradientXp(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2);
dfloat Ayy_xp1 = gradientXp(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3);
dfloat Ayz_xp1 = gradientXp(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4);
dfloat Azz_xp1 = gradientXp(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5);

dfloat Axx_ym1 = gradientYm(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT);
dfloat Axy_ym1 = gradientYm(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1);
dfloat Axz_ym1 = gradientYm(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2);
dfloat Ayy_ym1 = gradientYm(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3);
dfloat Ayz_ym1 = gradientYm(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4);
dfloat Azz_ym1 = gradientYm(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5);

dfloat Axx_yp1 = gradientYp(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT);
dfloat Axy_yp1 = gradientYp(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1);
dfloat Axz_yp1 = gradientYp(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2);
dfloat Ayy_yp1 = gradientYp(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3);
dfloat Ayz_yp1 = gradientYp(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4);
dfloat Azz_yp1 = gradientYp(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5);

dfloat Axx_zm1 = gradientZm(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT, AxxMacroHalo);
dfloat Axy_zm1 = gradientZm(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1, AxyMacroHalo);
dfloat Axz_zm1 = gradientZm(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2, AxzMacroHalo);
dfloat Ayy_zm1 = gradientZm(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3, AyyMacroHalo);
dfloat Ayz_zm1 = gradientZm(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4, AyzMacroHalo);
dfloat Azz_zm1 = gradientZm(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5, AzzMacroHalo);

dfloat Axx_zp1 = gradientZp(A_XX_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT, AxxMacroHalo);
dfloat Axy_zp1 = gradientZp(A_XY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 1, AxyMacroHalo);
dfloat Axz_zp1 = gradientZp(A_XZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 2, AxzMacroHalo);
dfloat Ayy_zp1 = gradientZp(A_YY_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 3, AyyMacroHalo);
dfloat Ayz_zp1 = gradientZp(A_YZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 4, AyzMacroHalo);
dfloat Azz_zp1 = gradientZp(A_ZZ_C_INDEX, GRADIENT_HALO_VELOCITY_COUNT + 5, AzzMacroHalo);

// Compute derivatives
dfloat dAxxdx = (Axx_xp1 - Axx_xm1) *0.5_df;
dfloat dAxydy = (Axy_yp1 - Axy_ym1) *0.5_df;
dfloat dAxzdz = (Axz_zp1 - Axz_zm1) *0.5_df;

dfloat dAxydx = (Axy_xp1 - Axy_xm1) *0.5_df;
dfloat dAyydy = (Ayy_yp1 - Ayy_ym1) *0.5_df;
dfloat dAyzdz = (Ayz_zp1 - Ayz_zm1) *0.5_df;

dfloat dAxzdx = (Axz_xp1 - Axz_xm1) *0.5_df;
dfloat dAyzdy = (Ayz_yp1 - Ayz_ym1) *0.5_df;
dfloat dAzzdz = (Azz_zp1 - Azz_zm1) *0.5_df;

// Remaining components are required by nonlinear stress differentials.
dfloat dAyydx = (Ayy_xp1 - Ayy_xm1) * 0.5_df;
dfloat dAzzdx = (Azz_xp1 - Azz_xm1) * 0.5_df;
dfloat dAyzdx = (Ayz_xp1 - Ayz_xm1) * 0.5_df;
dfloat dAxxdy = (Axx_yp1 - Axx_ym1) * 0.5_df;
dfloat dAxzdy = (Axz_yp1 - Axz_ym1) * 0.5_df;
dfloat dAzzdy = (Azz_yp1 - Azz_ym1) * 0.5_df;
dfloat dAxxdz = (Axx_zp1 - Axx_zm1) * 0.5_df;
dfloat dAxydz = (Axy_zp1 - Axy_zm1) * 0.5_df;
dfloat dAyydz = (Ayy_zp1 - Ayy_zm1) * 0.5_df;

if ((nodeType & 0b01010101) == 0b01010101) { // wall west
    dAxxdx = (Axx_xp1 - AxxVar);
    dAxydx = (Axy_xp1 - AxyVar);
    dAxzdx = (Axz_xp1 - AxzVar);
    dAyydx = (Ayy_xp1 - AyyVar);
    dAyzdx = (Ayz_xp1 - AyzVar);
    dAzzdx = (Azz_xp1 - AzzVar);
}
if ((nodeType & 0b10101010) == 0b10101010) { // wall east
    dAxxdx = (AxxVar - Axx_xm1);
    dAxydx = (AxyVar - Axy_xm1);
    dAxzdx = (AxzVar - Axz_xm1);
    dAyydx = (AyyVar - Ayy_xm1);
    dAyzdx = (AyzVar - Ayz_xm1);
    dAzzdx = (AzzVar - Azz_xm1);
}
if ((nodeType & 0b00110011) == 0b00110011) { // wall south
    dAxxdy = (Axx_yp1 - AxxVar);
    dAxydy = (Axy_yp1 - AxyVar);
    dAyydy = (Ayy_yp1 - AyyVar);
    dAyzdy = (Ayz_yp1 - AyzVar);
    dAxzdy = (Axz_yp1 - AxzVar);
    dAzzdy = (Azz_yp1 - AzzVar);
}
if ((nodeType & 0b11001100) == 0b11001100) { // wall north
    dAxxdy = (AxxVar - Axx_ym1);
    dAxydy = (AxyVar - Axy_ym1);
    dAyydy = (AyyVar - Ayy_ym1);
    dAyzdy = (AyzVar - Ayz_ym1);
    dAxzdy = (AxzVar - Axz_ym1);
    dAzzdy = (AzzVar - Azz_ym1);
}
if ((nodeType & 0b00001111) == 0b00001111) { // wall back
    dAxxdz = (Axx_zp1 - AxxVar);
    dAxydz = (Axy_zp1 - AxyVar);
    dAxzdz = (Axz_zp1 - AxzVar);
    dAyzdz = (Ayz_zp1 - AyzVar);
    dAzzdz = (Azz_zp1 - AzzVar);
    dAyydz = (Ayy_zp1 - AyyVar);
}
if ((nodeType & 0b11110000) == 0b11110000) { // wall front
    dAxxdz = (AxxVar - Axx_zm1);
    dAxydz = (AxyVar - Axy_zm1);
    dAxzdz = (AxzVar - Axz_zm1);
    dAyzdz = (AyzVar - Ayz_zm1);
    dAzzdz = (AzzVar - Azz_zm1);
    dAyydz = (AyyVar - Ayy_zm1);
}
