


#include "ibmNodes.cuh"
#include "../../class/Particle.cuh"
// #include "../../class/ParticleCenter.cuh"

#ifdef PARTICLE_MODEL
// Definitions class IbmNodes
__host__ __device__
IbmNodes::IbmNodes()
    : pos(), vel(), vel_old(), f(), deltaF(), S() {}

__host__ __device__ dfloat3 IbmNodes::getPos() const { return this->pos; }
__host__ __device__ dfloat IbmNodes::getPosX() const { return this->pos.x; }
__host__ __device__ dfloat IbmNodes::getPosY() const { return this->pos.y; }
__host__ __device__ dfloat IbmNodes::getPosZ() const { return this->pos.z; }
__host__ __device__ void IbmNodes::setPos(const dfloat3& Pos) { this->pos = Pos; }
__host__ __device__ void IbmNodes::setPosX(const dfloat& Pos_x) { this->pos.x = Pos_x; }
__host__ __device__ void IbmNodes::setPosY(const dfloat& Pos_y) { this->pos.y = Pos_y; }
__host__ __device__ void IbmNodes::setPosZ(const dfloat& Pos_z) { this->pos.z = Pos_z; }

__host__ __device__ dfloat3 IbmNodes::getVel() const { return this->vel; }
__host__ __device__ void IbmNodes::setVel(const dfloat3& vel) { this->vel = vel; }

__host__ __device__ dfloat3 IbmNodes::getVelOld() const { return this->vel_old; }
__host__ __device__ void IbmNodes::setVelOld(const dfloat3& vel_old) { this->vel_old = vel_old; }

__host__ __device__ dfloat3 IbmNodes::getF() const { return this->f;}
__host__ __device__ dfloat IbmNodes::getFX() const { return this->f.x;}
__host__ __device__ dfloat IbmNodes::getFY() const { return this->f.y;}
__host__ __device__ dfloat IbmNodes::getFZ() const { return this->f.z;}
__host__ __device__ void IbmNodes::setF(const dfloat3& f) { this->f = f;}
__host__ __device__ void IbmNodes::setFX(const dfloat& f_x) { this->f.x = f_x;}
__host__ __device__ void IbmNodes::setFY(const dfloat& f_y) { this->f.y = f_y;}
__host__ __device__ void IbmNodes::setFZ(const dfloat& f_z) { this->f.z = f_z;}

__host__ __device__ dfloat3 IbmNodes::getDeltaF() const { return this->deltaF; }
__host__ __device__ void IbmNodes::setDeltaF(const dfloat3& deltaF) { this->deltaF = deltaF; }

__host__ __device__ float IbmNodes::getS() const { return this->S; }
__host__ __device__ void IbmNodes::setS(const dfloat& S) { this->S = S; }

// Definitions class IbmNodesSoA

__host__ __device__
IbmNodesSoA::IbmNodesSoA(/* args */)
{
    this->S = nullptr;
    this->particleCenterIdx = nullptr;
    this->stencilBase = nullptr;
    this->stencilWeights = nullptr;
    this->numNodes = 0;
}

__host__ __device__
IbmNodesSoA::~IbmNodesSoA()
{
    this->S = nullptr;
    this->particleCenterIdx = nullptr;
    this->stencilBase = nullptr;
    this->stencilWeights = nullptr;
    this->numNodes = 0;
}

__host__ __device__ unsigned int IbmNodesSoA::getNumNodes() const { return  this->numNodes; }
__host__ __device__ void IbmNodesSoA::setNumNodes(const int numNodes) { this->numNodes = numNodes; }

__host__ __device__ const unsigned int* IbmNodesSoA::getParticleCenterIdx() const { return this->particleCenterIdx; }
__host__ __device__ unsigned int* IbmNodesSoA::getParticleCenterIdx() {return this->particleCenterIdx;}
__host__ __device__ void IbmNodesSoA::setParticleCenterIdx(unsigned int* particleCenterIdx) { this->particleCenterIdx = particleCenterIdx; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getPos() const { return this->pos; }
__host__ __device__ void IbmNodesSoA::setPos(const dfloat3SoA& pos) { this->pos = pos; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getVel() const { return this->vel; }
__host__ __device__ void IbmNodesSoA::setVel(const dfloat3SoA& vel) { this->vel = vel; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getVelOld() const { return this->vel_old; }
__host__ __device__ void IbmNodesSoA::setVelOld(const dfloat3SoA& vel_old) { this->vel_old = vel_old; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getF() const { return this->f; }
__host__ __device__ dfloat IbmNodesSoA::getFX() const { return this->f.x[0]; }
__host__ __device__ dfloat IbmNodesSoA::getFY() const { return this->f.y[0]; }
__host__ __device__ dfloat IbmNodesSoA::getFZ() const { return this->f.z[0]; }
__host__ __device__ void IbmNodesSoA::setF(const dfloat3SoA& f) { this->f = f; }
__host__ __device__ void IbmNodesSoA::setFX(const dfloat& fx) { this->f.x[0] = fx; }
__host__ __device__ void IbmNodesSoA::setFY(const dfloat& fy) { this->f.y[0] = fy; }
__host__ __device__ void IbmNodesSoA::setFZ(const dfloat& fz) { this->f.z[0] = fz; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getDeltaF() const { return this->deltaF; }
__host__ __device__ void IbmNodesSoA::setDeltaF(const dfloat3SoA& deltaF) { this->deltaF = deltaF; }

__host__ __device__ dfloat3SoA IbmNodesSoA::getOriginalRelativePos() const { return this->originalRelativePos; }
__host__ __device__ void IbmNodesSoA::setOriginalRelativePos(const dfloat3SoA& originalRelativePos) { this->originalRelativePos = originalRelativePos; }

// __host__ __device__ int3 IbmNodesSoA::getStencilBase() const { return this->stencilBase; }
// __host__ __device__ void IbmNodesSoA::setStencilBase(const int3& stencilBase) { this->stencilBase = stencilBase; }

// __host__ __device__ dfloat IbmNodesSoA::getStencilWeights() const { return this->stencilWeights; }
// __host__ __device__ void IbmNodesSoA::setStencilWeights(const dfloat stencilWeights) { this->stencilWeights = stencilWeights; }

__host__ __device__ dfloat* IbmNodesSoA::getS() const { return this->S; }
__host__ __device__ void IbmNodesSoA::setS(dfloat* S) { this->S = S; }

__host__ IbmNodesView IbmNodesSoA::getView() const
{
    return {
        this->numNodes,
        this->particleCenterIdx,
        {this->pos.x, this->pos.y, this->pos.z},
        {this->f.x, this->f.y, this->f.z},
        {this->deltaF.x, this->deltaF.y, this->deltaF.z},
        {this->originalRelativePos.x, this->originalRelativePos.y,
            this->originalRelativePos.z},
        this->S,
        this->stencilBase,
        this->stencilWeights
    };
}


__host__
void IbmNodesSoA::allocateMemory(unsigned int numMaxNodes)
{
    if (numMaxNodes == 0) return;

    this->pos.allocateMemory((size_t) numMaxNodes);
    this->vel.allocateMemory((size_t) numMaxNodes);
    this->vel_old.allocateMemory((size_t) numMaxNodes);
    this->f.allocateMemory((size_t) numMaxNodes);
    this->deltaF.allocateMemory((size_t) numMaxNodes);
    this->originalRelativePos.allocateMemory((size_t) numMaxNodes);

    checkCudaErrors(
        cudaMallocManaged((void**)&(this->S), sizeof(dfloat) * numMaxNodes));
    checkCudaErrors(
        cudaMallocManaged((void**)&(this->particleCenterIdx), sizeof(unsigned int) * numMaxNodes));
    checkCudaErrors(
        cudaMallocManaged((void**)&(this->stencilBase), sizeof(int3) * numMaxNodes));
    checkCudaErrors(
        cudaMallocManaged((void**)&(this->stencilWeights),
            sizeof(dfloat) * 3 * IBM_CACHED_STENCIL_WIDTH * numMaxNodes));
}

__host__
void IbmNodesSoA::freeMemory()
{
    this->numNodes = 0;

    this->pos.freeMemory();
    this->vel.freeMemory();
    this->vel_old.freeMemory();
    this->f.freeMemory();
    this->deltaF.freeMemory();
    this->originalRelativePos.freeMemory();

    if (this->S) cudaFree(this->S);
    if (this->particleCenterIdx) cudaFree(this->particleCenterIdx);
    if (this->stencilBase) cudaFree(this->stencilBase);
    if (this->stencilWeights) cudaFree(this->stencilWeights);
    this->S = nullptr;
    this->particleCenterIdx = nullptr;
    this->stencilBase = nullptr;
    this->stencilWeights = nullptr;
}

__host__ __device__
bool is_inside_gpu(dfloat3 pos, unsigned int n_gpu){
    return pos.z >= n_gpu*(NZ/N_GPUS) && pos.z < (n_gpu+1)*(NZ/N_GPUS);
}

__host__
void IbmNodesSoA::copyNodesFromParticle(Particle *p, unsigned int pCenterIdx, ParticleCenter* pArray, unsigned int n_gpu)
{
    const int baseIdx = this->numNodes;
    int nodesAdded = 0;
    IbmNodes* node = p->getNode();
    
    // Get particle center position for computing relative offsets
    dfloat3 pc_pos = pArray[pCenterIdx].getPos();

    for (int i = 0; i < p->getNumNodes(); i++)
    {

        if(!is_inside_gpu(node[i].getPos(), n_gpu))
            continue;

        this->particleCenterIdx[nodesAdded+baseIdx] = pCenterIdx;

        this->pos.copyValuesFromFloat3(node[i].getPos(), nodesAdded+baseIdx);
        
        // Compute and store relative offset (node position - particle center position)
        // This immutable reference prevents error accumulation
        dfloat3 node_pos = node[i].getPos();
        dfloat3 relative_pos = dfloat3(
            node_pos.x - pc_pos.x,
            node_pos.y - pc_pos.y,
            node_pos.z - pc_pos.z
        );
        this->originalRelativePos.copyValuesFromFloat3(relative_pos, nodesAdded+baseIdx);
        
        this->vel.copyValuesFromFloat3(node[i].getVel(), nodesAdded+baseIdx);
        this->vel_old.copyValuesFromFloat3(node[i].getVelOld(), nodesAdded+baseIdx);
        this->f.copyValuesFromFloat3(node[i].getF(), nodesAdded+baseIdx);
        this->deltaF.copyValuesFromFloat3(node[i].getDeltaF(), nodesAdded+baseIdx);
        this->S[nodesAdded+baseIdx] = node[i].getS();
        nodesAdded += 1;
    }

    this->numNodes += nodesAdded;
}

__host__ 
void IbmNodesSoA::leftShiftNodesSoA(int idx, int left_shift){
    this->particleCenterIdx[idx-left_shift] = this->particleCenterIdx[idx];
    this->S[idx-left_shift] = this->S[idx];
    this->pos.leftShift(idx, left_shift);
    this->vel.leftShift(idx, left_shift);
    this->vel_old.leftShift(idx, left_shift);
    this->f.leftShift(idx, left_shift);
    this->deltaF.leftShift(idx, left_shift);
    this->originalRelativePos.leftShift(idx, left_shift);
}


#endif //PARTICLE_MODEL
