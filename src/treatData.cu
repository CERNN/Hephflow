#include "treatData.cuh"

namespace {
    ReductionBuffers reductionBuffers;

    // The snapshot worker runs one report at a time, so the reports can share
    // the same buffers.
    ReductionBuffers& getReductionBuffers(){
        int device = 0;
        checkCudaErrors(cudaGetDevice(&device));
        if (reductionBuffers.blockSums != nullptr && reductionBuffers.device == device) return reductionBuffers;

        freeReductionBuffers();
        checkCudaErrors(cudaMalloc((void**)&reductionBuffers.blockSums, NUM_BLOCK * sizeof(dfloat)));
        checkCudaErrors(cudaMalloc((void**)&reductionBuffers.scratch, NUM_BLOCK * sizeof(dfloat)));
        reductionBuffers.device = device;
        return reductionBuffers;
    }

    // Adds the NUM_BLOCK values in blockSums. Overwrites both buffers.
    dfloat reduceBlockSumsToHost(const ReductionBuffers& buffers){
        constexpr size_t REDUCTION_THREADS = 256;

        dfloat* input = buffers.blockSums;
        dfloat* output = buffers.scratch;
        size_t remaining = NUM_BLOCK;

        while (remaining > 1) {
            const size_t outputCount = (remaining + REDUCTION_THREADS - 1) / REDUCTION_THREADS;
            sumReductionLinear<<<static_cast<unsigned int>(outputCount), static_cast<unsigned int>(REDUCTION_THREADS)>>>(input, output, remaining);
            remaining = outputCount;
            dfloat* previousInput = input;
            input = output;
            output = previousInput;
        }

        dfloat result = 0.0_df;
        checkCudaErrors(cudaMemcpy(&result, input, sizeof(dfloat), cudaMemcpyDeviceToHost));

        return result;
    }
}

__host__
void freeReductionBuffers(){
    if (reductionBuffers.blockSums == nullptr) return;
    int currentDevice = 0;
    checkCudaErrors(cudaGetDevice(&currentDevice));
    checkCudaErrors(cudaSetDevice(reductionBuffers.device));
    checkCudaErrors(cudaFree(reductionBuffers.blockSums));
    checkCudaErrors(cudaFree(reductionBuffers.scratch));
    checkCudaErrors(cudaSetDevice(currentDevice));
    reductionBuffers = ReductionBuffers{};
}

__host__
void treatData(const TreatDataParams* params)
{
    // Unpack parameters from struct
    dfloat* h_fMom = params->h_fMom;
    const unsigned int* h_nodeType = params->h_nodeType;
    #if MEAN_FLOW
        dfloat* fMom_mean = params->d_fMom_mean;
    #endif // MEAN_FLOW
    #ifdef BC_FORCES
        dfloat* d_BC_Fx = params->d_BC_Fx;
        dfloat* d_BC_Fy = params->d_BC_Fy;
        dfloat* d_BC_Fz = params->d_BC_Fz;
    #endif // BC_FORCES
    #ifdef SAVE_LOCAL_FORCES
        dfloat* d_Local_Fx = params->d_Local_Fx;
        dfloat* d_Local_Fy = params->d_Local_Fy;
        dfloat* d_Local_Fz = params->d_Local_Fz;
    #ifdef SECOND_DIST
            dfloat* d_Source_C = params->d_Source_C;
    #endif // SECOND_DIST
    #ifdef PHI_DIST
            dfloat* d_Source_Phi = params->d_Source_Phi;
    #endif // PHI_DIST
    #ifdef LAMBDA_DIST
            dfloat* d_Source_Lambda = params->d_Source_Lambda;
    #endif // LAMBDA_DIST
    #ifdef CONFORMATION_TENSOR
    #ifdef A_XX_DIST
                dfloat* d_Source_Gxx = params->d_Source_Gxx;
    #endif // A_XX_DIST
    #ifdef A_XY_DIST
                dfloat* d_Source_Gxy = params->d_Source_Gxy;
    #endif // A_XY_DIST
    #ifdef A_XZ_DIST
                dfloat* d_Source_Gxz = params->d_Source_Gxz;
    #endif // A_XZ_DIST
    #ifdef A_YY_DIST
                dfloat* d_Source_Gyy = params->d_Source_Gyy;
    #endif // A_YY_DIST
    #ifdef A_YZ_DIST
                dfloat* d_Source_Gyz = params->d_Source_Gyz;
    #endif // A_YZ_DIST
    #ifdef A_ZZ_DIST
                dfloat* d_Source_Gzz = params->d_Source_Gzz;
    #endif // A_ZZ_DIST
    #endif //CONFORMATION_TENSOR
    #endif //SAVE_LOCAL_FORCES
    unsigned int step = params->step;
    size_t zOffset = params->zOffset;

    #ifdef TREAT_DATA_INCLUDE
        #include CASE_TREAT_DATA
    #endif //TREAT_DATA_INCLUDE
}

__host__
void mean_moment(dfloat *fMom, dfloat *meanMom, int m_index, size_t step, int target){

    const ReductionBuffers& buffers = getReductionBuffers();

    sumReductionThread << <dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z), dim3(BLOCK_NX, BLOCK_NY, BLOCK_NZ) >> > (fMom, buffers.blockSums, m_index);
    dfloat temp = reduceBlockSumsToHost(buffers);

    if (m_index == M_RHO_INDEX){
        temp = temp / static_cast<dfloat>(static_cast<size_t>(NX) * NY * NZ);
    }else{
        temp = temp / static_cast<dfloat>(static_cast<size_t>(NX) * NY * NZ);
    }
                
    if (target == 0){
        checkCudaErrors(cudaMemcpy(meanMom, &temp, sizeof(dfloat), cudaMemcpyHostToDevice)); 
    }
    else{
        checkCudaErrors(cudaMemcpy(meanMom, &temp, sizeof(dfloat), cudaMemcpyHostToHost)); 
    }
}

__host__ 
void totalKineticEnergy(
    const dfloat *fMom,
    size_t step
){
    // treatData receives a decomposition-independent host snapshot. Reduce
    // physical cells directly instead of passing pinned host memory to a CUDA
    // kernel or including padded lanes in the result.
    dfloat total = 0.0_df;
    for (int z = 0; z < NZ; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const int tx = x % BLOCK_NX;
                const int ty = y % BLOCK_NY;
                const int tz = z % BLOCK_NZ;
                const int bx = x / BLOCK_NX;
                const int by = y / BLOCK_NY;
                const int bz = z / BLOCK_NZ;
                const dfloat rho = RHO_0 + fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
                const dfloat ux = fMom[idxMom(tx, ty, tz, M_UX_INDEX, bx, by, bz)] / F_M_I_SCALE;
                const dfloat uy = fMom[idxMom(tx, ty, tz, M_UY_INDEX, bx, by, bz)] / F_M_I_SCALE;
                const dfloat uz = fMom[idxMom(tx, ty, tz, M_UZ_INDEX, bx, by, bz)] / F_M_I_SCALE;
                total += 0.5_df * rho * (ux * ux + uy * uy + uz * uz);
            }
        }
    }

    const dfloat temp = total / static_cast<dfloat>(static_cast<size_t>(NX) * NY * NZ);

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    strDataInfo <<"step,"<< step<< "," << temp;// << "," << mean_counter;

    saveTreatData("_totalKineticEnergy",strDataInfo.str(),step);
}

__host__
void totalMassAndMomentum(
    const dfloat *fMom,
    size_t step
){
    // Sum in double precision: the drift to detect is far smaller than the
    // rounding error of a single-precision sum over the whole domain.
    double rhoDeviation = 0.0;
    double momentumX = 0.0;
    double momentumY = 0.0;
    double momentumZ = 0.0;
    for (int z = 0; z < NZ; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const int tx = x % BLOCK_NX;
                const int ty = y % BLOCK_NY;
                const int tz = z % BLOCK_NZ;
                const int bx = x / BLOCK_NX;
                const int by = y / BLOCK_NY;
                const int bz = z / BLOCK_NZ;
                const double deviation = fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
                const double rho = static_cast<double>(RHO_0) + deviation;
                rhoDeviation += deviation;
                momentumX += rho * fMom[idxMom(tx, ty, tz, M_UX_INDEX, bx, by, bz)];
                momentumY += rho * fMom[idxMom(tx, ty, tz, M_UY_INDEX, bx, by, bz)];
                momentumZ += rho * fMom[idxMom(tx, ty, tz, M_UZ_INDEX, bx, by, bz)];
            }
        }
    }

    const double nodes = static_cast<double>(static_cast<size_t>(NX) * NY * NZ);
    const double momentumScale = static_cast<double>(F_M_I_SCALE) * nodes;

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(12);
    strDataInfo << "step," << step << "," << rhoDeviation / nodes << "," << momentumX / momentumScale << "," << momentumY / momentumScale << "," << momentumZ / momentumScale;

    saveTreatData("_totalMassAndMomentum", strDataInfo.str(), step);
}

#ifdef CONVECTION_DIFFUSION_TRANSPORT
#ifdef CONFORMATION_TENSOR
__host__ 
void totalSpringEnergy(
    const dfloat *fMom,
    size_t step
){
    dfloat traceDeparture = 0.0_df;
    for (int z = 0; z < NZ; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const int tx = x % BLOCK_NX;
                const int ty = y % BLOCK_NY;
                const int tz = z % BLOCK_NZ;
                const int bx = x / BLOCK_NX;
                const int by = y / BLOCK_NY;
                const int bz = z / BLOCK_NZ;
                traceDeparture +=
                    fMom[idxMom(tx, ty, tz, A_XX_C_INDEX, bx, by, bz)] +
                    fMom[idxMom(tx, ty, tz, A_YY_C_INDEX, bx, by, bz)] +
                    fMom[idxMom(tx, ty, tz, A_ZZ_C_INDEX, bx, by, bz)] -
                    3.0_df - 3.0_df * CONF_ZERO;
            }
        }
    }

    const dfloat temp = 0.5_df * nu_p * inv_lambda * traceDeparture / static_cast<dfloat>(static_cast<size_t>(NX) * NY * NZ);

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    strDataInfo <<"step,"<< step<< "," << temp;// << "," << mean_counter;

    saveTreatData("_totalSpringEnergy",strDataInfo.str(),step);
}
#endif //CONFORMATION_TENSOR
#endif //CONVECTION_DIFFUSION_TRANSPORT

__host__ 
void turbulentKineticEnergy(
    dfloat *fMom, 
    dfloat *m_fMom, 
    size_t step
){

    const ReductionBuffers& buffers = getReductionBuffers();

    sumReductionThread_TKE << <dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z), dim3(BLOCK_NX, BLOCK_NY, BLOCK_NZ) >> > (fMom, buffers.blockSums, m_fMom);
    dfloat temp = reduceBlockSumsToHost(buffers);
    temp /= U_MAX * U_MAX * static_cast<dfloat>(static_cast<size_t>(NX) * NY * NZ);

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    strDataInfo <<"step,"<< step<< "," << temp;// << "," << mean_counter;

    saveTreatData("_turbulentKineticEnergy",strDataInfo.str(),step);
}


#ifdef SAVE_LOCAL_FORCES
void forceProfile(
    dfloat* d_Local_Fx,
    dfloat* d_Local_Fy,
    dfloat* d_Local_Fz,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    std::ostringstream strDataInfo;
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);
    strDataInfo << "step " << step;

    int x_loc, y_loc, z_loc;
    dfloat hostVal;
    std::stringstream name;

    switch (dir_index)
    {
    case 1: // force along y-direction at fixed x0, z0
        x_loc = x0;
        z_loc = z0;
        strDataInfo << " step " << step;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            // Save Fx component
            hostVal = d_Local_Fx[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "forceProfile_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str() + "_Fx", strDataInfo.str(), step);

        // Fy component
        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fy[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fy", strDataInfo.str(), step);

        // Fz component
        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fz[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fz", strDataInfo.str(), step);
        break;

    case 2: // force along x-direction at fixed y0, z0
        y_loc = y0;
        z_loc = z0;
        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fx[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "forceProfile_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str() + "_Fx", strDataInfo.str(), step);

        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fy[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fy", strDataInfo.str(), step);

        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fz[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fz", strDataInfo.str(), step);
        break;

    case 3: // force along z-direction at fixed x0, y0
        y_loc = y0;
        x_loc = x0;
        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fx[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "forceProfile_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str() + "_Fx", strDataInfo.str(), step);

        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fy[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fy", strDataInfo.str(), step);

        strDataInfo.str(""); strDataInfo.clear();
        strDataInfo << std::scientific << std::setprecision(6);
        strDataInfo << "step " << step;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = d_Local_Fz[idx];
            strDataInfo << "\t" << hostVal;
        }
        saveTreatData(name.str() + "_Fz", strDataInfo.str(), step);
        break;

    default:
        std::cerr << "forceProfile: unknown dir_index " << dir_index << std::endl;
        break;
    }
}

void sourceProfile(
    dfloat* dArray,
    const char* baseName,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    std::ostringstream strDataInfo;
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);
    strDataInfo << "step " << step;

    int x_loc, y_loc, z_loc;
    dfloat hostVal;
    std::stringstream name;
    name << baseName;

    switch (dir_index)
    {
    case 1: // along y-direction at fixed x0, z0
        x_loc = x0;
        z_loc = z0;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = dArray[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 2: // along x-direction at fixed y0, z0
        y_loc = y0;
        z_loc = z0;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = dArray[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 3: // along z-direction at fixed x0, y0
        y_loc = y0;
        x_loc = x0;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxScalarBlock(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = dArray[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    default:
        std::cerr << "sourceProfile: unknown dir_index " << dir_index << std::endl;
        break;
    }
}
#endif //SAVE_LOCAL_FORCES


void totalBcDrag(
    dfloat *d_BC_Fx, 
    dfloat* d_BC_Fy, 
    dfloat* d_BC_Fz, 
    size_t step
){
    const ReductionBuffers& buffers = getReductionBuffers();
    const auto sumOverDomain = [&](dfloat* field) {
        sumReductionScalar << <dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z), dim3(BLOCK_NX, BLOCK_NY, BLOCK_NZ) >> > (field, buffers.blockSums);
        return reduceBlockSumsToHost(buffers);
    };

    const dfloat temp_x = sumOverDomain(d_BC_Fx);
    const dfloat temp_y = sumOverDomain(d_BC_Fy);
    const dfloat temp_z = sumOverDomain(d_BC_Fz);

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    strDataInfo <<"step,"<< step<< "," << temp_x<< "," << temp_y<< "," << temp_z;// << "," << mean_counter;

    saveTreatData("_totalBcDrag",strDataInfo.str(),step);
};

__host__
void rhoProfile(
    dfloat* fMom,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    std::ostringstream strDataInfo;
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);
    strDataInfo << "step " << step;

    int x_loc, y_loc, z_loc;
    dfloat hostVal; // use a stack host variable for single-element copies
    std::stringstream name;

    switch (dir_index)
    {
    case 1: // rho on x-direction
        y_loc = y0;
        z_loc = z0;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 0, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "rhoProfile_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 2: // rho on y-direction
        x_loc = x0;
        z_loc = z0;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 0, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            // optional: validate idx if you have TOTAL_SIZE available
            hostVal = fMom[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "rhoProfile_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 3: // rho on z-direction
        y_loc = y0;
        x_loc = x0;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 0, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << hostVal;
        }
        name << "rhoProfile_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    default:
        std::cerr << "rhoProfile: unknown dir_index " << dir_index << std::endl;
        break;
    }
}

__host__
void velocityProfile(
    dfloat* fMom,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    std::ostringstream strDataInfo;
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);
    strDataInfo << "step " << step;

    int x_loc, y_loc, z_loc;
    dfloat hostVal; // use a stack host variable for single-element copies
    std::stringstream name;

    switch (dir_index)
    {
    case 1: // ux on y-direction
        x_loc = x0;
        z_loc = z0;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 1, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            // optional: validate idx if you have TOTAL_SIZE available
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_ux_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 2: // uy on y-direction
        x_loc = x0;
        z_loc = z0;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 2, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uy_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 3: // uz on y-direction
        x_loc = x0;
        z_loc = z0;
        for (y_loc = 0; y_loc < NY; ++y_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 3, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uz_dy_x" << x0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 4: // ux on x-direction
        y_loc = y0;
        z_loc = z0;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 1, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_ux_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 5: // uy on x-direction
        y_loc = y0;
        z_loc = z0;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 2, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uy_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 6: // uz on x-direction
        y_loc = y0;
        z_loc = z0;
        for (x_loc = 0; x_loc < NX; ++x_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 3, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uz_dx_y" << y0 << "_z" << z0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 7: // ux on z-direction
        y_loc = y0;
        x_loc = x0;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 1, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_ux_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 8: // uy on z-direction
        y_loc = y0;
        x_loc = x0;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 2, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uy_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    case 9: // uz on z-direction
        y_loc = y0;
        x_loc = x0;
        for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, 3, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            hostVal = fMom[idx];
            strDataInfo << "\t" << (hostVal / F_M_I_SCALE);
        }
        name << "velProfile_uz_dz_x" << x0 << "_y" << y0;
        saveTreatData(name.str(), strDataInfo.str(), step);
        break;

    default:
        std::cerr << "velocityProfile: unknown dir_index " << dir_index << std::endl;
        break;
    }
}

__host__
void omegaProfile(
    dfloat* fMom,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    #ifdef OMEGA_FIELD
        std::ostringstream strDataInfo;
        strDataInfo << std::scientific;
        strDataInfo << std::setprecision(6);
        strDataInfo << "step " << step;

        int x_loc, y_loc, z_loc;
        dfloat hostVal; // use a stack host variable for single-element copies
        std::stringstream name;

        switch (dir_index)
        {
            case 1: // omega on x-direction
            y_loc = y0;
            z_loc = z0;
            for (x_loc = 0; x_loc < NX; ++x_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M_OMEGA_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "omegaProfile_dx_y" << y0 << "_z" << z0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            case 2: // omega on y-direction
            x_loc = x0;
            z_loc = z0;
            for (y_loc = 0; y_loc < NY; ++y_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M_OMEGA_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
            // optional: validate idx if you have TOTAL_SIZE available
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "omegaProfile_dy_x" << x0 << "_z" << z0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            case 3: // omega on z-direction
            y_loc = y0;
            x_loc = x0;
            for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M_OMEGA_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "omegaProfile_dz_x" << x0 << "_y" << y0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            default:
            std::cerr << "omegaProfile: unknown dir_index " << dir_index << std::endl;
            break;
            }
    #endif //OMEGA_FIELD
}

__host__
void phiProfile(
    dfloat* fMom,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    #ifdef PHI_DIST
        std::ostringstream strDataInfo;
        strDataInfo << std::scientific;
        strDataInfo << std::setprecision(6);
        strDataInfo << "step " << step;

        int x_loc, y_loc, z_loc;
        dfloat hostVal;
        std::stringstream name;

        switch (dir_index)
        {
            case 1: // phi on x-direction
            y_loc = y0;
            z_loc = z0;
            for (x_loc = 0; x_loc < NX; ++x_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M3_PHI_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "phiProfile_dx_y" << y0 << "_z" << z0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            case 2: // phi on y-direction
            x_loc = x0;
            z_loc = z0;
            for (y_loc = 0; y_loc < NY; ++y_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M3_PHI_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "phiProfile_dy_x" << x0 << "_z" << z0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            case 3: // phi on z-direction
            y_loc = y0;
            x_loc = x0;
            for (z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
                size_t idx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, M3_PHI_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
                hostVal = fMom[idx];
                strDataInfo << "\t" << hostVal;
                }
            name << "phiProfile_dz_x" << x0 << "_y" << y0;
            saveTreatData(name.str(), strDataInfo.str(), step);
            break;

            default:
            std::cerr << "phiProfile: unknown dir_index " << dir_index << std::endl;
            break;
            }
    #endif //PHI_DIST
}

#ifdef CONFORMATION_TENSOR
__host__
void conformationProfile(
    dfloat* fMom,
    int dir_index,
    int x0, int y0, int z0,
    unsigned int step
){
    std::ostringstream strAxx;
    std::ostringstream strAxy;
    std::ostringstream strAxz;
    std::ostringstream strAyy;
    std::ostringstream strAyz;
    std::ostringstream strAzz;
    strAxx << std::scientific << std::setprecision(6) << "step " << step;
    strAxy << std::scientific << std::setprecision(6) << "step " << step;
    strAxz << std::scientific << std::setprecision(6) << "step " << step;
    strAyy << std::scientific << std::setprecision(6) << "step " << step;
    strAyz << std::scientific << std::setprecision(6) << "step " << step;
    strAzz << std::scientific << std::setprecision(6) << "step " << step;

    auto appendPoint = [&](int x_loc, int y_loc, int z_loc) {
        dfloat hostAxx;
        dfloat hostAxy;
        dfloat hostAxz;
        dfloat hostAyy;
        dfloat hostAyz;
        dfloat hostAzz;

        const size_t idxAxx = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_XX_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
        const size_t idxAxy = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_XY_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
        const size_t idxAxz = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_XZ_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
        const size_t idxAyy = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_YY_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
        const size_t idxAyz = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_YZ_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);
        const size_t idxAzz = idxMom(x_loc % BLOCK_NX, y_loc % BLOCK_NY, z_loc % BLOCK_NZ, A_ZZ_C_INDEX, x_loc / BLOCK_NX, y_loc / BLOCK_NY, z_loc / BLOCK_NZ);

        hostAxx = fMom[idxAxx];
        hostAxy = fMom[idxAxy];
        hostAxz = fMom[idxAxz];
        hostAyy = fMom[idxAyy];
        hostAyz = fMom[idxAyz];
        hostAzz = fMom[idxAzz];

        strAxx << "\t" << (hostAxx - CONF_ZERO);
        strAxy << "\t" << (hostAxy - CONF_ZERO);
        strAxz << "\t" << (hostAxz - CONF_ZERO);
        strAyy << "\t" << (hostAyy - CONF_ZERO);
        strAyz << "\t" << (hostAyz - CONF_ZERO);
        strAzz << "\t" << (hostAzz - CONF_ZERO);
    };

    std::stringstream suffix;
    switch (dir_index)
    {
    case 1:
        for (int y_loc = 0; y_loc < NY; ++y_loc) {
            appendPoint(x0, y_loc, z0);
        }
        suffix << "_dy_x" << x0 << "_z" << z0;
        break;

    case 2:
        for (int x_loc = 0; x_loc < NX; ++x_loc) {
            appendPoint(x_loc, y0, z0);
        }
        suffix << "_dx_y" << y0 << "_z" << z0;
        break;

    case 3:
        for (int z_loc = 0; z_loc < NZ_TOTAL; ++z_loc) {
            appendPoint(x0, y0, z_loc);
        }
        suffix << "_dz_x" << x0 << "_y" << y0;
        break;

    default:
        std::cerr << "conformationProfile: unknown dir_index " << dir_index << std::endl;
        return;
    }

    saveTreatData(std::string("confProfile_Axx") + suffix.str(), strAxx.str(), step);
    saveTreatData(std::string("confProfile_Axy") + suffix.str(), strAxy.str(), step);
    saveTreatData(std::string("confProfile_Axz") + suffix.str(), strAxz.str(), step);
    saveTreatData(std::string("confProfile_Ayy") + suffix.str(), strAyy.str(), step);
    saveTreatData(std::string("confProfile_Ayz") + suffix.str(), strAyz.str(), step);
    saveTreatData(std::string("confProfile_Azz") + suffix.str(), strAzz.str(), step);
}
#endif //CONFORMATION_TENSOR




__host__
void computeNusseltNumber(
    dfloat* h_fMom,
    dfloat* fMom,
    unsigned int step,
    size_t zOffset
){
    //copy full macroscopic field
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(h_fMom+zOffset, fMom, sizeof(dfloat) * NUMBER_LBM_NODES*NUMBER_MOMENTS, cudaMemcpyDeviceToHost));
    checkCudaErrors(cudaDeviceSynchronize());

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    #ifdef THERMAL_MODEL

    
        int x0 = 0;
        int x1 = 1;
        int x2 = NX-1;
        int x3 = NX-2;
        dfloat C_x0;
        dfloat C_x1;
        dfloat C_x2;
        dfloat C_x3;
        dfloat Nu_sum = 0.0_df;


        for (int z = 0; z <NZ_TOTAL; z++){
            for(int y = 0; y< NY-0;y++){
                C_x0 = h_fMom[idxMom(x0%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M2_C_INDEX, x0/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                C_x1 = h_fMom[idxMom(x1%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M2_C_INDEX, x1/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                C_x2 = h_fMom[idxMom(x2%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M2_C_INDEX, x2/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                C_x3 = h_fMom[idxMom(x3%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M2_C_INDEX, x3/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];

                Nu_sum +=-(C_x1 - C_x0);
                Nu_sum +=(C_x3 - C_x2);
                }
            }

        Nu_sum /= (2*(NY-2)*NZ_TOTAL);
        Nu_sum = Nu_sum/(T_DELTA_T/L);

        strDataInfo <<"step,"<< step<< "," << Nu_sum;// << "," << mean_counter;
        saveTreatData("_Nu_mean",strDataInfo.str(),step);

    #endif //THERMAL_MODEL
}


__host__
void computeTurbulentEnergies(
    dfloat* h_fMom,
    dfloat* fMom,
    dfloat* fMom_mean,
    unsigned int step
){

    std::ostringstream strDataInfo("");
    strDataInfo << std::scientific;
    strDataInfo << std::setprecision(6);

    //Curent values
    dfloat t_ux0, t_uy0,t_uz0;
    dfloat t_mxx0,t_mxy0,t_mxz0,t_myy0,t_myz0,t_mzz0;


    dfloat Sxx = 0;
    dfloat Sxy = 0;
    dfloat Sxz = 0;
    dfloat Syy = 0;
    dfloat Syz = 0;
    dfloat Szz = 0;
    dfloat SS = 0;
    int count = 0;



    //fluctuation values
    dfloat f_ux, f_uy, f_uz; //NO IDEA WHY IT GIVES A WARNING FOR USED

    dfloat f_Sxx = 0.0_df;
    dfloat f_Sxy = 0.0_df;
    dfloat f_Sxz = 0.0_df;
    dfloat f_Syy = 0.0_df;
    dfloat f_Syz = 0.0_df;
    dfloat f_Szz = 0.0_df;

    dfloat f_SS = 0.0_df;

    //mean values;
    dfloat m_ux = 0.0_df;
    dfloat m_uy = 0.0_df;
    dfloat m_uz = 0.0_df;

    dfloat m_Sxx = 0.0_df;
    dfloat m_Sxy = 0.0_df;
    dfloat m_Sxz = 0.0_df;
    dfloat m_Syy = 0.0_df;
    dfloat m_Syz = 0.0_df;
    dfloat m_Szz = 0.0_df;

#pragma warning(push)
#pragma warning(disable: 4804)
    dfloat mean_counter = 1.0_df/((dfloat)(step/MACR_SAVE)+1.0_df);
    count = 0;
#pragma warning(pop)

    //left side of the equation
    for (int z = 0 ; z <NZ_TOTAL; z++){
        for(int y = 0; y< NY;y++){
            for(int x = 0; x< NX;x++){
                t_ux0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_uy0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_uz0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];

                t_mxx0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_mxy0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_mxz0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_myy0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_myz0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                t_mzz0 = h_fMom[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MZZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];

                Sxx = (as2/(2*TAU))*(t_ux0*t_ux0-t_mxx0);
                Sxy = (as2/(2*TAU))*(t_ux0*t_uy0-t_mxy0);
                Sxz = (as2/(2*TAU))*(t_ux0*t_uz0-t_mxz0);

                Syy = (as2/(2*TAU))*(t_uy0*t_uy0-t_myy0);
                Syz = (as2/(2*TAU))*(t_uy0*t_uz0-t_myz0);

                Szz = (as2/(2*TAU))*(t_uz0*t_uz0-t_mzz0);
                SS += ( Sxx * Sxx + Syy * Syy + Szz * Szz + 2*( Sxy * Sxy + Sxz * Sxz + Syz * Syz)) ;

                //STORE AND UPDATE MEANS

                //retrive mean values
                m_ux = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_uy = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_uz = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                
                m_Sxx = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_Sxy = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_Sxz = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_Syy = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_Syz = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];
                m_Szz = fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MZZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)];

                //update and store mean values
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_ux + (t_ux0 - m_ux)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_uy + (t_uy0 - m_uy)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_UZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_uz + (t_uz0 - m_uz)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXX_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Sxx + (Sxx - m_Sxx)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Sxy + (Sxy - m_Sxy)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MXZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Sxz + (Sxz - m_Sxz)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYY_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Syy + (Syy - m_Syy)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MYZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Syz + (Syz - m_Syz)*(mean_counter);
                fMom_mean[idxMom(x%BLOCK_NX, y%BLOCK_NY, z%BLOCK_NZ, M_MZZ_INDEX, x/BLOCK_NX, y/BLOCK_NY, z/BLOCK_NZ)] = m_Szz + (Szz - m_Szz)*(mean_counter);
            
                f_ux = t_ux0 - m_ux;
                f_uy = t_uy0 - m_uy;
                f_uz = t_uz0 - m_uz;
                f_Sxx = Sxx - m_Sxx;
                f_Sxy = Sxy - m_Sxy;
                f_Sxz = Sxz - m_Sxz;
                f_Syy = Syy - m_Syy;
                f_Syz = Syz - m_Syz;
                f_Szz = Szz - m_Szz;

                f_SS += ( f_Sxx * f_Sxx + f_Syy * f_Syy + f_Szz * f_Szz + 2*( f_Sxy * f_Sxy + f_Sxz * f_Sxz + f_Syz * f_Syz));                        


                count++;
            }
        }
    }

    SS = SS/(NX*NY*NZ_TOTAL);
    f_SS = f_SS / (count);
    dfloat epsilon = 2.0_df*((TAU-0.5_df)/3.0_df)*f_SS;

    strDataInfo <<"step,"<< step<< "," << SS << "," << epsilon;
    saveTreatData("_turbulentData",strDataInfo.str(),step);
}
