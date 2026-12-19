/* ============================================================================
 * TEST METRIC
 * Case: 005_thermalConduction
 * Exact solution: Fourier series for a square with one hot wall (NORTH) and three cold walls
 * The walls are on the boundary nodes, at index 0 and N - 1.
 * ========================================================================== */

#ifdef TESTS

if (step == N_STEPS - 1) {
    deviceField.copyMacroscopicDeviceField(hostField, devices.data());

    // The temperature jumps at the two hot corners, so the nodes next to them
    // keep an error that does not depend on the solver. Only the lower three
    // quarters of the domain are compared.
    const double width = NX - 1.0;
    auto exactTemperature = [&](int x, int y) {
        double sum = 0.0;
        for (int n = 1; n < 200; n += 2) {
            const double k = n * M_PI / width;
            sum += 4.0 / (n * M_PI) * std::sin(k * x) * std::sinh(k * y) / std::sinh(k * width);
        }
        return sum;
    };

    RelativeL2Error temperatureError;
    for (int z = 0; z < NZ_TOTAL; ++z) {
        for (int y = 1; y < 3 * NY / 4; ++y) {
            for (int x = 1; x < NX - 1; ++x) {
                const double temperature = (getTestMoment(hostField, x, y, z, M2_C_INDEX) - T_COLD) / T_DELTA_T;
                temperatureError.add(temperature, exactTemperature(x, y));
            }
        }
    }
    writeTestResults(step, {{"TEMPERATURE_L2", temperatureError.value()}});
}

#endif // TESTS
