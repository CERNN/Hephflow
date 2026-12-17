// Listing A4 Esoteric Twist applied to block-face populations.  The final
// three diagonal pairs use ET's criss-cross axial offsets.
const dfloat* twistXPos = stepParity ? ghostInterface.X_0 : ghostInterface.X_1;
const dfloat* twistXNeg = stepParity ? ghostInterface.X_1 : ghostInterface.X_0;
const dfloat* twistYPos = stepParity ? ghostInterface.Y_0 : ghostInterface.Y_1;
const dfloat* twistYNeg = stepParity ? ghostInterface.Y_1 : ghostInterface.Y_0;
const dfloat* twistZPos = stepParity ? ghostInterface.Z_0 : ghostInterface.Z_1;
const dfloat* twistZNeg = stepParity ? ghostInterface.Z_1 : ghostInterface.Z_0;

// Same names as popLoad_standard.inc: the transported-field saves use them too.
const int top = params.numBlocksZ - 1;
const int bxAtWest  = (tx == 0)              ? bxm1 : bx;
const int bxAtEast  = (tx == (BLOCK_NX - 1) || x == NX - 1) ? bxp1 : bx;
const int byAtSouth = (ty == 0)              ? bym1 : by;
const int byAtNorth = (ty == (BLOCK_NY - 1) || y == NY - 1) ? byp1 : by;
const int bzAtBack  = (tz == 0)              ? bzm1 : bz;
const int bzAtFront = (tz == (BLOCK_NZ - 1) || z_local + 1 >= localNZ) ? bzp1 : bz;

if (tx == 0) {
    pop[ 1] = twistXPos[idxPopX(ty,   tz,   0, bx, by,             bz)];
    pop[ 7] = twistXPos[idxPopX(ty,   tz,   1, bx, by,             bz)];
    pop[ 9] = twistXPos[idxPopX(ty,   tz,   2, bx, by,             bz)];
    pop[13] = twistXPos[idxPopX(typ1, tz,   3, bx, byAtNorth, bz)];
    pop[15] = twistXPos[idxPopX(ty,   tzp1, 4, bx, by,             bzAtFront)];
}
if (tx == (BLOCK_NX - 1) || x == NX - 1) {
    pop[ 2] = twistXNeg[idxPopX(ty,   tz,   0, bxp1, by, bz)];
    pop[ 8] = twistXNeg[idxPopX(typ1, tz,   1, bxp1, byAtNorth, bz)];
    pop[10] = twistXNeg[idxPopX(ty,   tzp1, 2, bxp1, by, bzAtFront)];
    pop[14] = twistXNeg[idxPopX(ty,   tz,   3, bxp1, by, bz)];
    pop[16] = twistXNeg[idxPopX(ty,   tz,   4, bxp1, by, bz)];
}

if (ty == 0) {
    pop[ 3] = twistYPos[idxPopY(tx,   tz,   0, bx,             by, bz)];
    pop[ 7] = twistYPos[idxPopY(tx,   tz,   1, bx,             by, bz)];
    pop[11] = twistYPos[idxPopY(tx,   tz,   2, bx,             by, bz)];
    pop[14] = twistYPos[idxPopY(txp1, tz,   3, bxAtEast,  by, bz)];
    pop[17] = twistYPos[idxPopY(tx,   tzp1, 4, bx,             by, bzAtFront)];
}
if (ty == (BLOCK_NY - 1) || y == NY - 1) {
    pop[ 4] = twistYNeg[idxPopY(tx,   tz,   0, bx,            byp1, bz)];
    pop[ 8] = twistYNeg[idxPopY(txp1, tz,   1, bxAtEast, byp1, bz)];
    pop[12] = twistYNeg[idxPopY(tx,   tzp1, 2, bx,            byp1, bzAtFront)];
    pop[13] = twistYNeg[idxPopY(tx,   tz,   3, bx,            byp1, bz)];
    pop[18] = twistYNeg[idxPopY(tx,   tz,   4, bx,            byp1, bz)];
}

// Read the slots that popSave_esoteric_twist.inc overwrites. Both wrap in Z inside
// this GPU, so these schemes support one GPU only (see var.h).
if (tz == 0) {
    pop[ 5] = twistZPos[idxPopZ(tx,   ty,   0, bx,            by,             bz)];
    pop[ 9] = twistZPos[idxPopZ(tx,   ty,   1, bx,            by,             bz)];
    pop[11] = twistZPos[idxPopZ(tx,   ty,   2, bx,            by,             bz)];
    pop[16] = twistZPos[idxPopZ(txp1, ty,   3, bxAtEast, by,             bz)];
    pop[18] = twistZPos[idxPopZ(tx,   typ1, 4, bx,            byAtNorth, bz)];
}
if (tz == (BLOCK_NZ - 1) || z_local + 1 >= localNZ) {
    pop[ 6] = twistZNeg[idxPopZ(tx,   ty,   0, bx,            by,             bzp1)];
    pop[10] = twistZNeg[idxPopZ(txp1, ty,   1, bxAtEast, by,             bzp1)];
    pop[12] = twistZNeg[idxPopZ(tx,   typ1, 2, bx,            byAtNorth, bzp1)];
    pop[15] = twistZNeg[idxPopZ(tx,   ty,   3, bx,            by,             bzp1)];
    pop[17] = twistZNeg[idxPopZ(tx,   ty,   4, bx,            by,             bzp1)];
}
