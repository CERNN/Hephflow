# Hephflow Physics Regression Test Suite

## Overview

Physics regression test suite that validates simulation accuracy after kernel modifications. Tests compare LBM numerical solutions against analytical or reference solutions using L2 error metrics.

## Test Framework Architecture

```
src/
├── main.cu                          # Main simulation loop with TESTS integration
├── include/case_definitions.h       # Includes CASE_TEST_METRIC macro
└── cases/{CATEGORY}/{CASE_NAME}/_test/
    ├── test_metric.inc              # Test computation logic (runs at final timestep)
    ├── tolerances.txt               # Error thresholds for pass/fail
    └── reference_data.txt           # Expected baseline values

tests/
├── run_tests.py                     # Python test orchestrator
└── PHYSICS_TESTS.md                 # This documentation
```

### How It Works

1. **Conditional Compilation**: Python runner temporarily adds `#define TESTS 1` to var.h during compilation
2. **Execution**: Test code included via `#ifdef TESTS` in main.cu, evaluates only at final timestep
3. **Validation**: L2 error compared against tolerances defined in tolerances.txt
4. **Output**: test_results.txt generated with detailed metrics and velocity profiles

## Currently Implemented Tests

### ✓ 001_parallelPlates_D3Q19 - Poiseuille Flow

**Physics**: Newtonian channel flow with analytical solution

**Metric**: L2 error of z-velocity profile across channel

**Analytical Solution**: 
```
u_z(y) = (FZ / 2*VISC) * y * (NY - y)
```

**Case Parameters**:
- FZ = 3.0e-5 (driving force)
- VISC = 1.0/6.0 (kinematic viscosity)
- NY = 64 (channel height)

**Tolerances**:
- Absolute L2 error: < 1e-4
- Relative L2 error: < 0.02 (2%)

**Current Results** (need tuning):
- L2 error (absolute): 4.66e-05 ✓ PASS
- L2 error (relative): 0.0182 ✗ FAIL (exceeds 1% tolerance, but < 2%)

### Repeatability (`repeat_viscoelastic`, `repeat_phase`, `repeat_lambda`)

**Purpose**: detect results that depend on GPU scheduling, such as a missing
barrier or a read of memory that the same kernel overwrites.

**Method**: build once, run four times, and compare `MOMENT_CHECKSUM`. The test
fails if any checksum differs. These cases need no `_test` folder.

A pass does not prove that there are no races, because a race may not show in a
few runs. Use `compute-sanitizer --tool racecheck` for shared memory.

Use a small grid (16^3, 2 steps) with the sanitizer: 64^3 gave no output in 40
minutes. Version 2024.3 also reports false races on correct code that uses
`cuda::barrier`. To check a report, replace `activeBarrier.arrive_and_wait()`
with `__syncthreads()` in a temporary copy, on a grid that is a multiple of the
block size. A real race is still reported there.

```bash
python tests/run_tests.py repeat_viscoelastic repeat_phase repeat_lambda
```

### Conservation (`conservation_<order>_<velocity set>`)

**Purpose**: detect a collision operator that gains or loses mass or momentum.
There is one entry for each order from `2nd` to `6th`, with `d3q19` and `d3q27`.

**Method**: run 001_taylorGreen in a periodic domain with a uniform flow added,
and compare the total mass and momentum of every report with the first one. The
uniform flow is needed because the vortex alone has zero total momentum.

The test runs in double precision. In single precision, rounding alone changed
the mean density by 2e-5 (2nd order, D3Q19) in 1500 steps, which would hide a
small real loss. The tolerance for both totals is 1e-11.

The test has no walls or body forces, so it does not cover boundary conditions
or the forcing terms.

```bash
python tests/run_tests.py conservation_2nd_d3q19 conservation_2nd_d3q27
```

## Usage

### Run Tests (Recommended)

```bash
cd /path/to/Hephflow

# Run single test case
python tests/run_tests.py 001_parallelPlates_D3Q19

# Run multiple cases
python tests/run_tests.py 001_parallelPlates_D3Q19 002_anotherCase

# View results
cat src/cases/Newtonian/Laminar/001_parallelPlates_D3Q19/_test/test_results.txt
```

The Python runner automatically:
- Temporarily modifies var.h to enable TESTS and set BC_PROBLEM
- Compiles with correct flags (D3Q19 011)
- Runs simulation from case directory
- Validates results against tolerances
- Restores var.h to original state

## Test Results Interpretation

test_results.txt contains:
- STEP, MAX_UZ_NUMERICAL, MAX_UZ_ANALYTICAL
- L2_ERROR_ABSOLUTE, L2_ERROR_RELATIVE
- Detailed velocity profile at each Y position

**Pass Criteria**:
- L2_ERROR_ABSOLUTE < 1e-4
- L2_ERROR_RELATIVE < 0.02

**Common Failure Causes**:
1. Kernel modifications affecting accuracy
2. Changed compilation flags
3. Incorrect BC_PROBLEM or mesh parameters

## Adding New Test Cases

1. Create `src/cases/{CATEGORY}/{NEW_CASE}/_test/` directory
2. Add `test_metric.inc` with test computation logic
3. Create `tolerances.txt` with acceptable thresholds
4. Create `reference_data.txt` with baseline values
5. Test with: `python tests/run_tests.py NEW_CASE`

## Windows-Specific Notes

- Test runner handles UTF-8 encoding automatically
- Temporarily edits var.h (restored in finally block)
- Executable runs from case directory, creates test_results.txt in `_test/` subdirectory
