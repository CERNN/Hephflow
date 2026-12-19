/* ============================================================================
 * TEST METRIC
 * Case: 001_squaredDuct
 * Exact solution: Fourier series for laminar flow in a square duct
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    const double halfWidth = 0.5 * (NX - 1.0);
    auto exactVelocity = [&](int x, int y) {
        double sum = 0.0;
        for (int n = 1; n < 200; n += 2) {
            const double k = 0.5 * n * M_PI / halfWidth;
            const double sign = (n / 2) % 2 == 0 ? 1.0 : -1.0;
            sum += sign / ((double)n * n * n) * (1.0 - std::cosh(k * (y - halfWidth)) / std::cosh(k * halfWidth)) * std::cos(k * (x - halfWidth));
        }
        return 16.0 * FZ * halfWidth * halfWidth / (M_PI * M_PI * M_PI * VISC) * sum;
    };

    RelativeL2Error velocityError;
    double flowRate = 0.0;
    double exactFlowRate = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const double uz = getTestVelocity(hostField, x, y, z, M_UZ_INDEX);
                const double exact = exactVelocity(x, y);
                velocityError.add(uz, exact);
                flowRate += uz;
                exactFlowRate += exact;
            }
        }
    }
    writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}, {"FLOW_RATE_ERROR", std::fabs(flowRate / exactFlowRate - 1.0)}});
}

#endif // TESTS
