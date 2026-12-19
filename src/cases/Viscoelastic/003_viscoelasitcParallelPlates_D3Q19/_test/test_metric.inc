/* ============================================================================
 * TEST METRIC
 * Case: 003_viscoelasitcParallelPlates_D3Q19
 * Exact solution: Oldroyd-B channel flow, Axy = LAMBDA du/dy, Axx = 1 + 2 Axy^2, Ayy = 1
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    RelativeL2Error velocityError;
    RelativeL2Error axxError;
    RelativeL2Error axyError;
    double ayyError = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < NY; ++y) {
            const double exactUx = 4.0 * U_C * y * (L - y) / (L * L);
            const double shearRate = 4.0 * U_C * (L - 2.0 * y) / (L * L);
            const double exactAxy = LAMBDA * shearRate;
            const double exactAxx = 1.0 + 2.0 * exactAxy * exactAxy;
            for (int x = 0; x < NX; ++x) {
                velocityError.add(getTestVelocity(hostField, x, y, z, M_UX_INDEX), exactUx);
                axxError.add(getTestMoment(hostField, x, y, z, A_XX_C_INDEX) - CONF_ZERO, exactAxx);
                axyError.add(getTestMoment(hostField, x, y, z, A_XY_C_INDEX) - CONF_ZERO, exactAxy);
                ayyError = std::fmax(ayyError, std::fabs(getTestMoment(hostField, x, y, z, A_YY_C_INDEX) - CONF_ZERO - 1.0));
            }
        }
    }
    writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}, {"AXX_L2", axxError.value()}, {"AXY_L2", axyError.value()}, {"AYY_MAX_ERROR", ayyError}});
}

#endif // TESTS
