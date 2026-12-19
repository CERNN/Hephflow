/* ============================================================================
 * TEST METRIC
 * Case: 001_pipeFlowCurved_D3Q19
 * Exact solution: u_z(r) = FZ / (4 VISC) (R^2 - r^2)
 * The curved wall lies between nodes, at r = OUTER_RADIUS.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    RelativeL2Error velocityError;
    double flowRate = 0.0;
    double exactFlowRate = 0.0;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const double dx = x - DUCT_CENTER_X;
                const double dy = y - DUCT_CENTER_Y;
                const double exact = FZ / (4.0 * VISC) * (OUTER_RADIUS * OUTER_RADIUS - dx * dx - dy * dy);
                if (exact <= 0.0) {
                    continue;
                }
                const double uz = getTestVelocity(hostField, x, y, z, M_UZ_INDEX);
                velocityError.add(uz, exact);
                flowRate += uz;
                exactFlowRate += exact;
            }
        }
    }
    writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}, {"FLOW_RATE_ERROR", std::fabs(flowRate / exactFlowRate - 1.0)}});
}

#endif // TESTS
