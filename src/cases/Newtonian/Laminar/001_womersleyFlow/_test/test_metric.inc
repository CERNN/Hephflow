/* ============================================================================
 * TEST METRIC
 * Case: 001_womersleyFlow
 * Exact solution: channel flow driven by the force G_L cos(OMEGA_OSC t)
 * The walls are on the boundary nodes, at index 0 and NY - 1.
 * ========================================================================== */

#ifdef TESTS

{
    // Compare 16 instants of the last period, after the start-up has decayed.
    static RelativeL2Error velocityError;
    const int sampleInterval = std::max(1, (int)(T_OSC / 16.0));
    const int remainingSteps = N_STEPS - 1 - step;

    if (remainingSteps % sampleInterval == 0 && remainingSteps / sampleInterval < 16) {
        deviceField.copyMacroscopicDeviceField(hostField, devices.data());

        // Stored moments are post-collision, which places them half a step after the step index.
        const double time = step + 0.5;
        const double halfHeight = 0.5 * (NY - 1.0);
        const std::complex<double> k = std::sqrt(std::complex<double>(0.0, OMEGA_OSC / VISC));
        const std::complex<double> amplitude = (double)G_L / std::complex<double>(0.0, OMEGA_OSC) * std::polar(1.0, OMEGA_OSC * time);
        for (int y = 0; y < NY; ++y) {
            const double exact = std::real(amplitude * (1.0 - std::cosh(k * (y - halfHeight)) / std::cosh(k * halfHeight)));
            velocityError.add(getTestVelocity(hostField, NX / 2, y, NZ_TOTAL / 2, M_UX_INDEX), exact);
        }
    }
    if (remainingSteps == 0) {
        writeTestResults(step, {{"VELOCITY_L2", velocityError.value()}});
    }
}

#endif // TESTS
