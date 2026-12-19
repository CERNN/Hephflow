/* ============================================================================
 * TEST METRIC
 * Case: 002_viscoplasticParallelPlates_HB
 * Exact solution: Herschel-Bulkley channel flow with a rigid plug of half width S_Y / FZ
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    const double halfHeight = 0.5 * (NY - 1.0);
    const double shearedWidth = halfHeight - S_Y / FZ;
    const double exponent = 1.0 + 1.0 / N_INDEX;
    const double prefactor = std::pow(FZ / K_CONSISTENCY, 1.0 / N_INDEX) / exponent;
    auto exactVelocity = [&](int y) {
        const double wallDistance = halfHeight - std::fabs(y - halfHeight);
        const double remaining = std::fmax(shearedWidth - wallDistance, 0.0);
        return prefactor * (std::pow(shearedWidth, exponent) - std::pow(remaining, exponent));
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
