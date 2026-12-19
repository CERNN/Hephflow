/* ============================================================================
 * TEST METRIC
 * Case: 001_taylorGreen
 * Exact solution: 2D Taylor-Green vortex (TGV_2D), velocity decays as exp(-2 VISC t / L^2)
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    const double amplitude = std::exp(-2.0 * VISC * (step + 1.0) / (L * L));
    RelativeL2Error velocityError;
    double energy = 0.0;
    double exactEnergy = 0.0;
    double densityDeviation = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const double ux = getTestVelocity(hostField, x, y, z, M_UX_INDEX);
                const double uy = getTestVelocity(hostField, x, y, z, M_UY_INDEX);
                const double uz = getTestVelocity(hostField, x, y, z, M_UZ_INDEX);
                const double exactUx = amplitude * U_MAX * std::sin(x / L) * std::cos(y / L);
                const double exactUy = -amplitude * U_MAX * std::cos(x / L) * std::sin(y / L);
                velocityError.add(ux, exactUx);
                velocityError.add(uy, exactUy);
                velocityError.add(uz, 0.0);
                energy += ux * ux + uy * uy + uz * uz;
                exactEnergy += exactUx * exactUx + exactUy * exactUy;
                densityDeviation += getTestMoment(hostField, x, y, z, M_RHO_INDEX);
            }
        }
    }
    writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}, {"ENERGY_ERROR", std::fabs(energy / exactEnergy - 1.0)}, {"MASS_DRIFT", std::fabs(densityDeviation / ((double)NX * NY * NZ_TOTAL))}});
}

#endif // TESTS
