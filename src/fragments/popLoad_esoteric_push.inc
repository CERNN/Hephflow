// Listing A6 Esoteric Push.  Even directions are local; each odd direction
// is displaced by the complete velocity of its even opposite.
const dfloat* pushXPos = stepParity ? ghostInterface.X_0 : ghostInterface.X_1;
const dfloat* pushXNeg = stepParity ? ghostInterface.X_1 : ghostInterface.X_0;
const dfloat* pushYPos = stepParity ? ghostInterface.Y_0 : ghostInterface.Y_1;
const dfloat* pushYNeg = stepParity ? ghostInterface.Y_1 : ghostInterface.Y_0;
const dfloat* pushZPos = stepParity ? ghostInterface.Z_0 : ghostInterface.Z_1;
const dfloat* pushZNeg = stepParity ? ghostInterface.Z_1 : ghostInterface.Z_0;

// Same names as popLoad_standard.inc: the transported-field saves use them too.
const int top = params.numBlocksZ - 1;
const int bxAtWest  = (tx == 0)              ? bxm1 : bx;
const int bxAtEast  = (tx == (BLOCK_NX - 1) || x == NX - 1) ? bxp1 : bx;
const int byAtSouth = (ty == 0)              ? bym1 : by;
const int byAtNorth = (ty == (BLOCK_NY - 1) || y == NY - 1) ? byp1 : by;
const int bzAtBack  = (tz == 0)              ? bzm1 : bz;
const int bzAtFront = (tz == (BLOCK_NZ - 1) || z_local + 1 >= localNZ) ? bzp1 : bz;

if (tx == 0) {
    pop[ 1] = pushXPos[idxPopX(ty,   tz,   0, bxm1, by,             bz)];
    pop[ 7] = pushXPos[idxPopX(tym1, tz,   1, bxm1, byAtSouth, bz)];
    pop[ 9] = pushXPos[idxPopX(ty,   tzm1, 2, bxm1, by,             bzAtBack)];
    pop[13] = pushXPos[idxPopX(typ1, tz,   3, bxm1, byAtNorth, bz)];
    pop[15] = pushXPos[idxPopX(ty,   tzp1, 4, bxm1, by,             bzAtFront)];
}
if (tx == (BLOCK_NX - 1) || x == NX - 1) {
    pop[ 2] = pushXNeg[idxPopX(ty, tz, 0, bx, by, bz)];
    pop[ 8] = pushXNeg[idxPopX(ty, tz, 1, bx, by, bz)];
    pop[10] = pushXNeg[idxPopX(ty, tz, 2, bx, by, bz)];
    pop[14] = pushXNeg[idxPopX(ty, tz, 3, bx, by, bz)];
    pop[16] = pushXNeg[idxPopX(ty, tz, 4, bx, by, bz)];
}

if (ty == 0) {
    pop[ 3] = pushYPos[idxPopY(tx,   tz,   0, bx,           bym1, bz)];
    pop[ 7] = pushYPos[idxPopY(txm1, tz,   1, bxAtWest, bym1, bz)];
    pop[11] = pushYPos[idxPopY(tx,   tzm1, 2, bx,           bym1, bzAtBack)];
    pop[14] = pushYPos[idxPopY(tx,   tz,   3, bx,           by,   bz)];
    pop[17] = pushYPos[idxPopY(tx,   tzp1, 4, bx,           bym1, bzAtFront)];
}
if (ty == (BLOCK_NY - 1) || y == NY - 1) {
    pop[ 4] = pushYNeg[idxPopY(tx, tz, 0, bx, by, bz)];
    pop[ 8] = pushYNeg[idxPopY(tx, tz, 1, bx, by, bz)];
    pop[12] = pushYNeg[idxPopY(tx, tz, 2, bx, by, bz)];
    pop[13] = pushYNeg[idxPopY(txm1, tz, 3, bxAtWest, byp1, bz)];
    pop[18] = pushYNeg[idxPopY(tx, tz, 4, bx, by, bz)];
}

// Read the slots that popSave_esoteric_push.inc overwrites. Both wrap in Z inside
// this GPU, so these schemes support one GPU only (see var.h).
if (tz == 0) {
    pop[ 5] = pushZPos[idxPopZ(tx,   ty,   0, bx,           by,            bzm1)];
    pop[ 9] = pushZPos[idxPopZ(txm1, ty,   1, bxAtWest, by,            bzm1)];
    pop[11] = pushZPos[idxPopZ(tx,   tym1, 2, bx,           byAtSouth, bzm1)];
    pop[16] = pushZPos[idxPopZ(tx,   ty,   3, bx,           by,            bz)];
    pop[18] = pushZPos[idxPopZ(tx,   ty,   4, bx,           by,            bz)];
}
if (tz == (BLOCK_NZ - 1) || z_local + 1 >= localNZ) {
    pop[ 6] = pushZNeg[idxPopZ(tx, ty, 0, bx, by, bz)];
    pop[10] = pushZNeg[idxPopZ(tx, ty, 1, bx, by, bz)];
    pop[12] = pushZNeg[idxPopZ(tx, ty, 2, bx, by, bz)];
    pop[15] = pushZNeg[idxPopZ(txm1, ty, 3, bxAtWest, by, bzp1)];
    pop[17] = pushZNeg[idxPopZ(tx, tym1, 4, bx, byAtSouth, bzp1)];
}
