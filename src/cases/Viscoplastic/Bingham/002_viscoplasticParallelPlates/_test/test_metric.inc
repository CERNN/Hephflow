/* ============================================================================
 * TEST METRIC
 * Case: 002_viscoplasticParallelPlates
 * Exact solution: Bingham channel flow with a rigid plug of half width S_Y / FZ
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    const double halfHeight = 0.5 * (NY - 1.0);
    const double shearedWidth = halfHeight - S_Y / FZ;
    auto exactVelocity = [&](int y) {
        const double wallDistance = halfHeight - std::fabs(y - halfHeight);
        const double remaining = std::fmax(shearedWidth - wallDistance, 0.0);
        return FZ / (2.0 * VISC) * (shearedWidth * shearedWidth - remaining * remaining);
    };

    RelativeL2Error velocityError;
    double maxVelocity = 0.0;
    double maxExact = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < (int)NY; ++y) {
            const double exact = exactVelocity(y);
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
