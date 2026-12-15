/**
 *  @file particleField.cu
 *  Contributors history:
 *  @author Marco Aurelio Ferrari (e.marcoferrari@utfpr.edu.br)
 *  @brief Particle field management class implementation
 *  @version 0.1.0
 *  @date 31/12/2025
 */

#include "particleField.cuh"

#ifdef PARTICLE_MODEL

ParticleField::ParticleField() 
    : particles(nullptr)
    , d_pwForces(nullptr)
    , memoryAllocated(false)
    , streamsCreated(false) {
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

void ParticleField::allocateMemory() {
    if (memoryAllocated) throw std::logic_error("ParticleField memory is already allocated");

    // Allocate host memory for particles
    particles = new (std::nothrow) Particle[NUM_PARTICLES];
    if (particles == nullptr) throw std::runtime_error("Failed to allocate memory for particles");

    // Allocate device memory for particle-wall forces
    cudaError_t err = cudaMalloc((void**)&d_pwForces, sizeof(ParticleWallForces));
    if (err != cudaSuccess) {
        delete[] particles;
        particles = nullptr;
        throw std::runtime_error(std::string("Failed to allocate device memory for wall forces: ") + cudaGetErrorString(err));
    }

    memoryAllocated = true;
    printf("ParticleField memory allocated successfully\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::setupStreams() {
    if (streamsCreated) throw std::logic_error("ParticleField streams are already created");

    checkCudaErrors(cudaStreamCreate(&streamsPart[0]));
    streamsCreated = true;
    
    printf("ParticleField streams created successfully\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::initialize(int step) {
    if (!memoryAllocated) throw std::logic_error("ParticleField memory must be allocated before initialization");

    printf("Creating particles...\t");
    if (console_flush) fflush(stdout);
    
    particlesSoA.createParticles(particles);
    
    printf("Particles created!\n");
    if (console_flush) fflush(stdout);

    particlesSoA.updateParticlesAsSoA(particles);
    
    printf("Update ParticlesAsSoA!\n");
    if (console_flush) fflush(stdout);

    if (LOAD_CHECKPOINT) {
        loadSimCheckpointParticle(particlesSoA, step);
        printf("Loaded particle checkpoint: next step %d\n", step);
    }

    printf("ParticleField initialized successfully\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::simulationStep(dfloat* d_fMom, unsigned int step) {
    if (!memoryAllocated || !streamsCreated) throw std::logic_error("ParticleField must be allocated and have streams before simulationStep");

    particleSimulation(&particlesSoA, d_fMom, streamsPart, d_pwForces, step);
}

void ParticleField::saveInfo(unsigned int step, std::atomic<bool>& savingFlag) {
    // Wait for any previous saving operation to complete
    while (savingFlag) std::this_thread::yield();
    
    saveParticlesInfo(&particlesSoA, step, savingFlag);
}

void ParticleField::saveCheckpoint(unsigned int step) {
    printf("Starting saveSimCheckpointParticle...\t");
    if (console_flush) fflush(stdout);
    
    saveSimCheckpointParticle(particlesSoA, static_cast<int>(step));
    
    printf("done\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::exportWallForces(unsigned int step) {
    collectAndExportWallForces(d_pwForces, step);
    #if IBM_SLIP_DIAGNOSTICS
    collectAndExportIbmDiagnostics(&particlesSoA, step);
    #endif
}

void ParticleField::waitForSaving(std::atomic<bool>& savingFlag) {
    while (savingFlag) std::this_thread::yield();
}

void ParticleField::freeMemory() {
    if (!memoryAllocated) {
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
        d_pwForces = nullptr;
    }

    // Free SoA structures
    particlesSoA.freeNodesAndCenters();

    memoryAllocated = false;
    
    printf("ParticleField memory freed\n");
    if (console_flush) fflush(stdout);
}

void ParticleField::destroyStreams() {
    if (!streamsCreated) {
        return;
    }

    cudaStreamDestroy(streamsPart[0]);
    streamsCreated = false;
    
    printf("ParticleField streams destroyed\n");
    if (console_flush) fflush(stdout);
}

ParticlesSoA* ParticleField::getParticlesSoA() {
    return &particlesSoA;
}

ParticleWallForces* ParticleField::getWallForcesDevice() {
    return d_pwForces;
}

cudaStream_t* ParticleField::getStream() {
    return streamsPart;
}

#endif // PARTICLE_MODEL
