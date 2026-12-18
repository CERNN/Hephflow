 const int planeIdx = x + y * NX;  

    #define SAVE_MACRO_FACE_0(field, moment, ...) macroInterfaceGPU##field.Z_0[planeIdx] = fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, moment, blockIdx.x, blockIdx.y, blockIdx.z)];
    #define SAVE_MACRO_FACE_1(field, moment, ...) macroInterfaceGPU##field.Z_1[planeIdx] = fMom[idxMom(threadIdx.x, threadIdx.y, threadIdx.z, moment, blockIdx.x, blockIdx.y, blockIdx.z)];

    if (tz == 0)
    { //b
            if  (bz == 0) {
                if constexpr (MACRO_HALOS_REQUIRED) {
                    HYDRO_MACRO_FIELDS(SAVE_MACRO_FACE_0)
                }
                SCALAR_MACRO_FIELDS(SAVE_MACRO_FACE_0)
            }
    }

    if (z_local + 1 >= localNZ)
    { //b
            if  (bz == params.numBlocksZ - 1) {
                if constexpr (MACRO_HALOS_REQUIRED) {
                    HYDRO_MACRO_FIELDS(SAVE_MACRO_FACE_1)
                }
                SCALAR_MACRO_FIELDS(SAVE_MACRO_FACE_1)
            }
    }

    #undef SAVE_MACRO_FACE_0
    #undef SAVE_MACRO_FACE_1
