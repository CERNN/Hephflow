/**
 *  @file particleField.cu
 *  Contributors history:
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @brief Particle field management class implementation
 *  @version 0.1.0
 *  @date 31/12/2025
 */

#include "particleField.cuh"
// #include "deviceField.cuh"

#ifdef PARTICLE_MODEL

ParticleField::ParticleField() 
    : particles(nullptr)
    , d_pwForces{}
    , memoryAllocated{}
    , streamsCreated{} {
    // Constructor - initialize pointers to null
}

ParticleField::~ParticleField() {
    // Destructor - ensure cleanup
    if (memoryAllocated) {
        freeMemory();
    }
    if (streamsCreated) {
        destroyStreams();
    }
}

void ParticleField::allocateMemory(int n_gpu) {
    if (memoryAllocated[n_gpu]) {
        printf("Warning: ParticleField memory already allocated for GPU %d\n", n_gpu);
        return;
    }

    // Allocate host memory for particles
    particles = new (std::nothrow) Particle[NUM_PARTICLES];
    if (particles == nullptr) {
        printf("Error: Failed to allocate memory for particles\n");
        exit(EXIT_FAILURE);
    }

    // Allocate device memory for particle-wall forces
    cudaError_t err = cudaMalloc((void**)&d_pwForces[n_gpu], sizeof(ParticleWallForces));
    checkCudaErrors(cudaMemset(d_pwForces[n_gpu], 0, sizeof(ParticleWallForces)));
    if (err != cudaSuccess) {
        printf("Error: Failed to allocate device memory for wall forces on GPU %d: %s\n",
            n_gpu, cudaGetErrorString(err));
        delete[] particles;
        particles = nullptr;
        exit(EXIT_FAILURE);
    }

    memoryAllocated[n_gpu] = true;
    printf("ParticleField memory allocated successfully for GPU %d\n", n_gpu);
    if (console_flush) fflush(stdout);
}

void ParticleField::setupStreams(int n_gpu) {
    if (streamsCreated[n_gpu]) {
        printf("Warning: ParticleField streams already created for GPU %d\n", n_gpu);
        return;
    }

    checkCudaErrors(cudaStreamCreate(&streamsPart[n_gpu]));
    checkCudaErrors(cudaEventCreateWithFlags(&ibmBarrier[n_gpu], cudaEventDisableTiming));
    streamsCreated[n_gpu] = true;
    
    printf("ParticleField streams created successfully for GPU %d\n", n_gpu);
    if (console_flush) fflush(stdout);
}

void ParticleField::initialize(int* step, dim3 gridBlock, dim3 threadBlock) {
    checkCudaErrors(cudaSetDevice(GPUS_TO_USE[0]));
    if (!memoryAllocated[0]) {
        printf("Error: ParticleField memory must be allocated before initialization\n");
        exit(EXIT_FAILURE);
    }

    printf("Creating particles...\t");
    if (console_flush) fflush(stdout);
    
    particlesSoA.createParticles(particles);
    
    printf("Particles created!\n");
    if (console_flush) fflush(stdout);

    particlesSoA.updateParticlesAsSoA(particles);
    
    printf("Update ParticlesAsSoA!\n");
    if (console_flush) fflush(stdout);

    int checkpoint_state = 0;
    
    // Check if checkpoint exists and should be loaded
    for(int g = 0; g < N_GPUS; g++){
        checkCudaErrors(cudaSetDevice(GPUS_TO_USE[g]));
        if (LOAD_CHECKPOINT) {
            checkpoint_state = loadSimCheckpointParticle(particlesSoA, step, g);
        } else {
            if (checkpoint_state != 0) {
                *step = INI_STEP;
                dim3 gridInit = gridBlock;
                // Initialize ghost nodes
                gridInit.z += 1;
                
                checkCudaErrors(cudaDeviceSynchronize());
    
                getLastCudaError("Particle initialization error");
            }
        }
    
    }
    
    printf("ParticleField initialized successfully\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::updateNodesGPUsField() {
    particlesSoA.updateNodesGPUs();
}

void ParticleField::simulationStep(dfloat* const* d_fMom, unsigned int step) {
    for (int g = 0; g < N_GPUS; g++)
        if (!memoryAllocated[g] || !streamsCreated[g]) {
            printf("Error: ParticleField not properly initialized for simulation\n");
            return;
        }
    
    particleSimulation(&particlesSoA, d_fMom, streamsPart, d_pwForces[0], step);
}

void ParticleField::saveInfo(unsigned int step, std::atomic<bool>& savingFlag) {
    // Wait for any previous saving operation to complete
    while (savingFlag) std::this_thread::yield();
    
    saveParticlesInfo(&particlesSoA, step, savingFlag);
}

void ParticleField::saveCheckpoint(unsigned int step) {
    printf("Starting saveSimCheckpointParticle...\t");
    if (console_flush) fflush(stdout);
    
    int step_int = static_cast<int>(step);
    saveSimCheckpointParticle(particlesSoA, &step_int);
    
    printf("done\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::exportWallForces(unsigned int step) {
    for(int g = 0; g < N_GPUS; g++){
        checkCudaErrors(cudaSetDevice(GPUS_TO_USE[g]));
        collectAndExportWallForces(d_pwForces[g], step, g);
    }
    
}

void ParticleField::waitForSaving(std::atomic<bool>& savingFlag) {
    while (savingFlag) std::this_thread::yield();
}

void ParticleField::freeMemory() {
    for(int g = 0; g < N_GPUS; g++){
        checkCudaErrors(cudaSetDevice(GPUS_TO_USE[g]));
        if (!memoryAllocated[0]) {
            return;
        }
    
        // Free particle structures
        if (particles != nullptr) {
            delete[] particles;
            particles = nullptr;
        }
    
        // Free device memory
        if (d_pwForces != nullptr) {
            cudaFree(d_pwForces);
            d_pwForces[g] = nullptr;
        }
        
        memoryAllocated[0] = false;
    }

    // Free SoA structures
    particlesSoA.freeNodesAndCenters();
    
    printf("ParticleField memory freed\n");
    if (console_flush) fflush(stdout);
    
}

void ParticleField::destroyStreams() {
    for(int g = 0; g < N_GPUS; g++){
        checkCudaErrors(cudaSetDevice(GPUS_TO_USE[g]));
        if (!streamsCreated[g]) {
            return;
        }
        checkCudaErrors(cudaEventDestroy(ibmBarrier[g]));
        cudaStreamDestroy(streamsPart[g]);
        streamsCreated[g] = false;
    }
    
    printf("ParticleField streams destroyed\n");
    if (console_flush) fflush(stdout);
}

ParticlesSoA* ParticleField::getParticlesSoA() {
    return &particlesSoA;
}

ParticleWallForces* ParticleField::getWallForcesDevice(int g) {
    return d_pwForces[g];
}

cudaStream_t* ParticleField::getStream() {
    return streamsPart;
}

cudaEvent_t* ParticleField::getIbmBarrier() {
    return ibmBarrier;
}


#endif // PARTICLE_MODEL
