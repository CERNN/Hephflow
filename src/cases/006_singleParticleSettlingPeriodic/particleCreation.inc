dfloat3 pos = {(NX-1)/2.0,(NY-1)/2.0,40};
dfloat3 pos_fixa  = {(NX - 1)/2.0,(NY - 1)/2.0,150};
dfloat3 vel = {0.0, 0.0, 0.0};
dfloat3 w = {0.0, 0.0, 0.0};


for (int i = 0; i<NUM_PARTICLES;i++){
    ParticleCenter& center = centerStorage[i];

    dfloat3 sa1 = {10, 0, 0};
    dfloat3 sa2 = {0, 10, 0};
    dfloat3 sa3 = {0, 0, 10};

    bool isMovable = (i == 0);
    dfloat3 pos_i  = isMovable ? pos : pos_fixa;

    this->pShape[i] = SPHERE;
    center.setPos(pos_i); //150 fixa 
    center.setPos_old(pos_i);
    center.setVel(vel);
    center.setVel_old(vel);
    center.setDensity(1.166666);
    center.setDiameter(15);
    center.setSemiAxis1(sa1);
    center.setSemiAxis2(sa2);
    center.setSemiAxis3(sa3);
    center.initializeSemiAxesFromCurrent();
    center.setMovable(isMovable); // false fixa
    center.setQ_pos(dfloat4(1,0,0,0));
        
    particles[i].setMethod(IBM);
    particles[i].setShape(&pShape[i]);
    particles[i].setPCenter(&center);
    particles[i].setCollideParticle(true);
    particles[i].setCollideWall(true);

}
