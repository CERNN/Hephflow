# Hephflow Physics Regression Test Suite

## Overview

Physics regression test suite that validates simulation accuracy after kernel modifications. Tests compare LBM numerical solutions against analytical or reference solutions using L2 error metrics.

## Test Framework Architecture

```
src/
├── testMetrics.cuh                  # Helpers for the metrics: read moments, L2 error, write results
├── include/case_definitions.h       # Includes CASE_TEST_METRIC macro
└── cases/{CATEGORY}/{CASE_NAME}/_test/
    ├── test_metric.inc              # Compares the final field with the exact solution
    └── tolerances.txt               # Upper limit of each metric

tests/
├── run_tests.py                     # Builds, runs and checks the tests
└── PHYSICS_TESTS.md                 # This documentation
```

### How It Works

1. The runner builds the case with `-DTESTS=1` and `-DBC_PROBLEM=...`. No source file is edited.
2. Under `TESTS`, `constants.inc` selects a small grid and `output.inc` disables file output.
3. The executable runs in an empty temporary folder and writes `test_results.txt`.
4. Each `<NAME>_TOL` in `tolerances.txt` is compared with `<NAME>`. A missing or
   non-finite value fails the test.

## Currently Implemented Tests

### Exact solutions

| Test | Exact solution | Grid | Covers |
|---|---|---|---|
| `001_parallelPlates_D3Q19`, `001_parallelPlates_D3Q27` | Parabolic profile | 8x32x8 | Walls, body force |
| `001_squaredDuct` | Fourier series | 32x32x8 | Walls and edges |
| `001_pipeFlowCurved_D3Q19` | Parabolic profile in r | 96x96x8 | Curved wall |
| `001_womersleyFlow` | Oscillating channel flow, Wo = 4 | 8x32x8 | Time-dependent force |
| `001_taylorGreen` | 2D vortex decay | 64x64x8 | Viscosity, mass conservation |
| `002_viscoplasticParallelPlates` | Bingham plug flow | 8x32x8 | Yield stress |
| `002_viscoplasticParallelPlates_HB` | Herschel-Bulkley plug flow, n = 0.5 | 8x32x8 | Yield stress, shear thinning |
| `003_viscoelasitcCouette_D3Q19` | Oldroyd-B, Wi = 1 | 8x32x8 | Conformation in uniform shear |
| `003_viscoelasitcParallelPlates_D3Q19` | Oldroyd-B, Wi = 1 | 8x64x8 | Polymer stress in the momentum equation |
| `005_thermalConduction` | Fourier series | 32x32x8 | Scalar diffusion |

The walls are on the boundary nodes, so a channel of `NY` nodes has the height `NY - 1`.

**Known failure:** `001_pipeFlowCurved_D3Q19` has a velocity error of about 8%.
The flow behaves as if the pipe radius were one node smaller. The likely cause is
`curvedBoundaryExtrapolation` in `src/curvedBC.cu`: it returns
`2 * wallValue - u(delta)`, the value of a node at the distance `delta` outside the
wall, but the boundary nodes of this case are inside. With `u(delta)` the error
dropped to 0.3% in a trial.

To check that an error decreases with the grid, refine a test with `TEST_SCALE`.
Some errors stop decreasing in single precision, so add double precision:

```bash
HEPHFLOW_TEST_DEFINES="TEST_SCALE=2 DOUBLE_PRECISION DYNAMIC_SHARED_MEMORY" python tests/run_tests.py 001_squaredDuct
```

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
python tests/run_tests.py 001_parallelPlates_D3Q19 001_squaredDuct
```

## Adding New Test Cases

1. Add the small grid and number of steps to `constants.inc` under `#ifdef TESTS`.
   Multiply the grid by `TEST_SCALE` and keep the relaxation time near one.
2. Run for at least 10 times the slowest decay time, which is `H^2 / (pi^2 VISC)` for a channel.
3. Create `_test/test_metric.inc` and write the errors with `writeTestResults()`.
4. Run the test, check that the error decreases with `TEST_SCALE=2`, and only then
   set `_test/tolerances.txt` a little above the measured error.
5. Add the case to `TEST_SUITE` in `run_tests.py`.

## Windows-Specific Notes

- Test runner handles UTF-8 encoding automatically
- Compiling takes a few minutes per test, much longer than most runs
