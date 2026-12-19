/* ============================================================================
 * TEST METRIC
 * Case: 001_parallelPlates_D3Q27
 * Exact solution: u_z(y) = FZ / (2 VISC) y (H - y), with H = NY - 1
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    RelativeL2Error velocityError;
    double maxVelocity = 0.0;
    double maxExact = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < (int)NY; ++y) {
            const double exact = FZ / (2.0 * VISC) * y * (NY - 1.0 - y);
            for (int x = 0; x < (int)NX; ++x) {
                const double uz = getTestVelocity(hostField, x, y, z, M_UZ_INDEX);
                velocityError.add(uz, exact);
                maxVelocity = std::fmax(maxVelocity, uz);
            }
            maxExact = std::fmax(maxExact, exact);
        }
    }
    writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}, {"MAX_VELOCITY_ERROR", std::fabs(maxVelocity / maxExact - 1.0)}});
}

#endif // TESTS
