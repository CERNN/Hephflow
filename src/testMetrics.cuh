/**
 * @file testMetrics.cuh
 * @brief Host-side helpers shared by the _test/test_metric.inc fragments.
 */
#ifndef TEST_METRICS_CUH
#define TEST_METRICS_CUH

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <initializer_list>

#include "hostField.cuh"
#include "globalFunctions.h"

/** @brief One named result. The runner compares it with <name>_TOL from tolerances.txt. */
struct TestMetric {
    const char* name;
    double value;
};

/** @brief Accumulates the L2 norm of an error relative to the L2 norm of the exact solution. */
struct RelativeL2Error {
    double errorSquared = 0.0;
    double exactSquared = 0.0;

    void add(double numerical, double exact) {
        errorSquared += (numerical - exact) * (numerical - exact);
        exactSquared += exact * exact;
    }

    double value() const { return std::sqrt(errorSquared / exactSquared); }
};

/** @brief Reads one stored moment of the host snapshot at a global node position. */
inline double getTestMoment(const HostField& hostField, int x, int y, int z, int moment) {
    return static_cast<double>(hostField.h_fMom[idxMom(x % BLOCK_NX, y % BLOCK_NY, z % BLOCK_NZ, moment, x / BLOCK_NX, y / BLOCK_NY, z / BLOCK_NZ)]);
}

/** @brief Reads one velocity component in lattice units at a global node position. */
inline double getTestVelocity(const HostField& hostField, int x, int y, int z, int moment) {
    return getTestMoment(hostField, x, y, z, moment) / static_cast<double>(F_M_I_SCALE);
}

/** @brief Writes test_results.txt in the working directory and prints the same values. */
inline void writeTestResults(int step, std::initializer_list<TestMetric> metrics) {
    FILE* file = fopen("test_results.txt", "w");
    if (file == nullptr) {
        printf("[TEST] Could not write test_results.txt\n");
        return;
    }
    fprintf(file, "STEP,%d\n", step + 1);
    for (const TestMetric& metric : metrics) {
        fprintf(file, "%s,%.15e\n", metric.name, metric.value);
        printf("[TEST] %s: %.8e\n", metric.name, metric.value);
    }
    fclose(file);
}

#endif // TEST_METRICS_CUH
