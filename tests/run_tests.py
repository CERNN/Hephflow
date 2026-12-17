#!/usr/bin/env python3
"""
Test runner for Hephflow physics regression tests
Orchestrates compilation, execution, and result validation

Usage:
    # Run all configured tests in TEST_SUITE
    python tests/run_tests.py
    
    # Run specific test case(s)
    python tests/run_tests.py 001_parallelPlates_D3Q19
    python tests/run_tests.py 001_parallelPlates_D3Q19 001_parallelPlates_D3Q27
"""

import sys
import subprocess
import re
import csv
import math
import os
import shutil
import statistics
import stat
import tempfile
from pathlib import Path
from typing import Dict, Tuple

# Fix Unicode encoding on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Test suite configuration: maps case names to their compilation parameters
TEST_SUITE = {
    'phase_ch_regression': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_ch_regression_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'ch_regression': True,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_PLANAR',
                    'PHASE_TEST_STEPS=1000', 'PHASE_TEST_METHOD_CH',
                    'PHASE_TEST_FORCE_CHEMICAL']
    },
    'phase_ac_planar_chemical': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_planar_mu_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_PLANAR',
                    'PHASE_TEST_STEPS=1000', 'PHASE_TEST_FORCE_CHEMICAL']
    },
    'phase_ac_planar_csf': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_planar_csf_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_PLANAR',
                    'PHASE_TEST_STEPS=1000', 'PHASE_TEST_FORCE_CSF']
    },
    'phase_ac_planar_double': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_planar_double_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'double',
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_PLANAR',
                    'PHASE_TEST_STEPS=1000', 'PHASE_TEST_FORCE_CHEMICAL']
    },
    'phase_ac_stationary_droplet': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_drop_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'droplet_test': True,
        'curvature_test': True,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_DROPLET',
                    'PHASE_TEST_STEPS=2000', 'PHASE_TEST_FORCE_CSF']
    },
    'phase_ac_diagonal_translation': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_translate_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'translation_test': True,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_TRANSLATION',
                    'PHASE_TEST_STEPS=800', 'PHASE_TEST_FORCE_CHEMICAL']
    },
    'phase_ac_clipping_accounting': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_clip_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'clipping_test': True,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_PLANAR',
                    'PHASE_TEST_STEPS=100', 'PHASE_TEST_WIDTH=2.0_df',
                    'PHASE_TEST_MOBILITY=0.2_df', 'PHI_CLAMP_ENABLED=1']
    },
    'phase_ac_capillary_droplet': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_capillary_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'capillary_test': True,
        'droplet_test': True,
        'curvature_test': True,
        'mass_drift_tolerance': 2.0e-5,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_CAPILLARY_DROPLET',
                    'PHASE_TEST_STEPS=2000', 'PHASE_TEST_FORCE_CSF']
    },
    'phase_ac_capillary_chemical': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_capillary_mu_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'capillary_test': True,
        'droplet_test': True,
        'mass_drift_tolerance': 2.0e-5,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_CAPILLARY_DROPLET',
                    'PHASE_TEST_STEPS=2000',
                    'PHASE_TEST_FORCE_CHEMICAL']
    },
    'phase_ac_multigpu_interface': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'acv_multigpu_',
        'block_size': (8, 8, 8),
        'validation': 'phase_field',
        'precision': 'single',
        'required_gpus': 2,
        'droplet_test': True,
        'curvature_test': True,
        'defines': ['PHASE_TEST_SCENARIO=PHASE_TEST_DROPLET',
                    'PHASE_TEST_STEPS=500', 'PHASE_TEST_FORCE_CSF',
                    'HEPHFLOW_N_GPUS=2']
    },
    '001_parallelPlates_D3Q19': {
        'case_dir': 'Newtonian/Laminar/001_parallelPlates_D3Q19',
        'velocity_set': 'D3Q19',
        'case_number': '011',
        'block_size': (8, 8, 8)  # (BLOCK_NX, BLOCK_NY, BLOCK_NZ)
    },
    '001_parallelPlates_D3Q27': {
        'case_dir': 'Newtonian/Laminar/001_parallelPlates_D3Q27',
        'velocity_set': 'D3Q27',
        'case_number': '011',
        'block_size': (8, 8, 4)  # Smaller blocks for D3Q27 to fit shared memory
    },
    '001_taylorGreen': {
        'case_dir': 'Newtonian/Laminar/001_taylorGreen',
        'velocity_set': 'D3Q19',
        'case_number': '001_tgv_validation_',
        'block_size': (8, 8, 8)
    },
    '006_singleParticleSettling': {
        'case_dir': 'ImmersedBoundaries/Settling/006_singleParticleSettling',
        'velocity_set': 'D3Q19',
        'case_number': '006_settling_test_',
        'block_size': (8, 8, 8),
        'validation': 'particle_trajectory',
        'output_dir': 'SingleParticleSettling/test'
    },
    # Repeatability: the same executable must give the same MOMENT_CHECKSUM on
    # every run. A difference means that the result depends on GPU scheduling.
    'repeat_viscoelastic': {
        'case_dir': 'Viscoelastic/003_viscoelasticTaylorGreen',
        'velocity_set': 'D3Q19',
        'case_number': 'repeat_ve_',
        'block_size': (8, 8, 8),
        'validation': 'repeatability',
        'precision': 'single',
        'defines': ['HEPHFLOW_N_STEPS_OVERRIDE=200',
                    'HEPHFLOW_VTK_SAVE_OVERRIDE=false']
    },
    'repeat_phase': {
        'case_dir': 'Multiphase/007_phaseFieldVerification',
        'velocity_set': 'D3Q19',
        'case_number': 'repeat_phase_',
        'block_size': (8, 8, 8),
        'validation': 'repeatability',
        'precision': 'single',
        'defines': ['PHASE_TEST_STEPS=1000']
    },
    'repeat_lambda': {
        'case_dir': 'ScalarTransport/004_lambdaTransport',
        'velocity_set': 'D3Q19',
        'case_number': 'repeat_lambda_',
        'block_size': (8, 8, 8),
        'validation': 'repeatability',
        'precision': 'single'
    },
    # One entry per collision order and velocity set. D3Q27 uses a thinner
    # block because an 8x8x8 block exceeds the default shared memory limit.
    **{
        f'conservation_{order.lower()}_{velocity_set.lower()}': {
            'case_dir': 'Newtonian/Laminar/001_taylorGreen',
            'velocity_set': velocity_set,
            'case_number': f'conserve_{order.lower()}_',
            'block_size': block_size,
            'validation': 'conservation',
            # Rounding in single precision hides a real loss below about 1e-5.
            'precision': 'double',
            # Equal to TGV_MEAN_UX, TGV_MEAN_UY and TGV_MEAN_UZ in the case.
            'mean_velocity': (0.02, -0.01, 0.015),
            # The case reads the velocity set from this define. The
            # velocity_set entry only names the executable.
            'defines': [velocity_set, 'TGV_CONSERVATION_TEST', 'TGV_GRID_N=64',
                        'TGV_REYNOLDS=1.0', 'TGV_N_STEPS=2001',
                        f'COLLISION_TYPE=MR_LBM_{order}_ORDER',
                        f'BLOCK_NZ={block_size[2]}']
        }
        for order in ('2ND', '3RD', '4TH', '5TH', '6TH')
        for velocity_set, block_size in (('D3Q19', (8, 8, 8)), ('D3Q27', (8, 8, 4)))
    },
    # Add more test cases here as needed:
    # '001_lidDrivenCavity_2D': {
    #     'velocity_set': 'D3Q19',
    #     'case_number': '001',
    #     'block_size': (8, 8, 8)
    # },
}

# Largest accepted drift of the domain averages, see PHYSICS_TESTS.md.
CONSERVATION_MASS_TOLERANCE = 1.0e-11
CONSERVATION_MOMENTUM_TOLERANCE = 1.0e-11

class TestRunner:
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root
        self.src_dir = repo_root / "src"
        self.cases_dir = self.src_dir / "cases"
        self.bin_dir = repo_root / "bin"
        
    def run_test_case(self, case_name: str) -> Tuple[bool, Dict]:
        """
        Run a single test case
        Returns: (passed, results_dict)
        """
        config = TEST_SUITE.get(case_name, {})
        if not config:
            print(f"[FAIL] Unknown test case: {case_name}")
            return False, {
                'case': case_name, 'status': 'FAILED', 'passed': False,
                'errors': ['Unknown test case']
            }
        required_gpus = config.get('required_gpus', 1)
        available_gpus = self._available_gpu_count()
        if available_gpus < required_gpus:
            print(f"[SKIP] {case_name} requires {required_gpus} GPUs; "
                  f"found {available_gpus}")
            return None, {}
        if config.get('validation') == 'repeatability':
            return self._run_repeatability_test(case_name, config)
        if config.get('validation') == 'conservation':
            return self._run_conservation_test(case_name, config)
        case_dir = self.cases_dir / config.get('case_dir', case_name)
        test_dir = case_dir / "_test"
        
        if not test_dir.exists():
            print(f"⊘ Skipping {case_name} - no _test folder")
            return None, {}
        
        print(f"\n{'='*70}", flush=True)
        print(f"Testing: {case_name}", flush=True)
        print(f"{'='*70}", flush=True)
        
        results = {
            'case': case_name,
            'status': 'FAILED',
            'passed': False,
            'errors': []
        }
        
        # Step 1: Load test configuration
        print(f"[1/4] Loading test configuration...", flush=True)
        tolerances = self._load_tolerances(test_dir / "tolerances.txt")
        reference = self._load_reference(test_dir / "reference_data.txt")
        
        if not tolerances or not reference:
            results['errors'].append("Failed to load test configuration")
            return False, results
        
        # Step 2: Compile with TESTS enabled
        print(f"[2/4] Compiling {case_name} with TESTS enabled...", flush=True)
        if not self._compile_case(case_name):
            results['errors'].append("Compilation failed")
            return False, results
        
        # Step 3: Run simulation
        print(f"[3/4] Running simulation...", flush=True)
        if not self._run_simulation(case_dir, case_name):
            results['errors'].append("Simulation failed or timed out")
            return False, results
        
        # Step 4: Parse results and compare
        print(f"[4/4] Validating results...", flush=True)
        # Try both locations for test_results.txt
        test_result_paths = [
            case_dir / "test_results.txt",
            case_dir / "_test" / "test_results.txt"
        ]
        
        test_results = None
        for path in test_result_paths:
            test_results = self._parse_test_results(path)
            if test_results:
                print(f"  Found test results at: {path}")
                break
        
        if not test_results:
            results['errors'].append("Failed to parse test results")
            return False, results
        
        config = TEST_SUITE[case_name]
        if config.get('validation') == 'particle_trajectory':
            passed, comparison = self._validate_particle_trajectory(
                case_dir, config, test_results, reference, tolerances)
        elif config.get('validation') == 'phase_field':
            passed, comparison = self._validate_phase_results(
                test_results, tolerances, config)
        else:
            passed, comparison = self._validate_results(
                test_results, reference, tolerances)
        
        results.update(comparison)
        results['passed'] = passed
        results['status'] = 'PASSED' if passed else 'FAILED'
        
        return passed, results

    def _run_repeatability_test(self, case_name: str, config: Dict) -> Tuple[bool, Dict]:
        """Run one executable several times and compare the final moment checksums."""
        print(f"\n{'='*70}\nTesting: {case_name}\n{'='*70}", flush=True)
        results = {'case': case_name, 'status': 'FAILED', 'passed': False, 'errors': []}

        print("[1/2] Compiling...", flush=True)
        if not self._compile_phase_case(config):
            results['errors'].append("Compilation failed")
            return False, results
        executable = self._find_executable(config)
        if not executable.exists():
            results['errors'].append(f"Executable not found: {executable}")
            return False, results

        runs = config.get('runs', 4)
        print(f"[2/2] Running {runs} times...", flush=True)
        checksums = []
        for run in range(runs):
            output, _, error = self._run_in_empty_folder(executable)
            if error:
                results['errors'].append(f"Run {run + 1}: {error}")
                return False, results
            match = re.search(r'MOMENT_CHECKSUM: ([0-9a-f]{16})', output)
            if not match:
                results['errors'].append(f"Run {run + 1}: no MOMENT_CHECKSUM in the output")
                return False, results
            checksums.append(match.group(1))
            print(f"  Run {run + 1}: {match.group(1)}", flush=True)

        is_repeatable = len(set(checksums)) == 1
        if not is_repeatable:
            results['errors'].append(f"{len(set(checksums))} different checksums in {runs} runs")
        results['passed'] = is_repeatable
        results['status'] = 'PASSED' if is_repeatable else 'FAILED'
        return is_repeatable, results

    def _run_conservation_test(self, case_name: str, config: Dict) -> Tuple[bool, Dict]:
        """Check that total mass and momentum stay constant in a periodic domain."""
        print(f"\n{'='*70}\nTesting: {case_name}\n{'='*70}", flush=True)
        results = {'case': case_name, 'status': 'FAILED', 'passed': False, 'errors': []}

        print("[1/2] Compiling...", flush=True)
        if not self._compile_phase_case(config):
            results['errors'].append("Compilation failed")
            return False, results
        executable = self._find_executable(config)
        if not executable.exists():
            results['errors'].append(f"Executable not found: {executable}")
            return False, results

        print("[2/2] Running...", flush=True)
        _, files, error = self._run_in_empty_folder(executable)
        totals = [text for name, text in files.items() if name.endswith('_totalMassAndMomentum.txt')]
        if not error and not any(f"Velocity set: {config['velocity_set']}" in text for text in files.values()):
            error = f"the executable does not use {config['velocity_set']}"
        if not error and len(totals) != 1:
            error = f"expected one file with the totals, found {len(totals)}"
        if error:
            results['errors'].append(error)
            return False, results
        rows = [[float(value) for value in line.split(',')[1:]] for line in totals[0].splitlines() if line.startswith('step,')]
        if len(rows) < 2:
            results['errors'].append(f"Expected at least 2 reports, found {len(rows)}")
            return False, results

        # max() can skip a NaN, so reject a diverged run first.
        if not all(math.isfinite(value) for row in rows for value in row):
            results['errors'].append("The totals are not finite")
            return False, results

        # Density deviation is relative to a mean density of 1. Momentum is
        # relative to the magnitude of the uniform flow.
        mean_velocity = config['mean_velocity']
        speed = math.sqrt(sum(value * value for value in mean_velocity))
        first = rows[0]
        mass_drift = max(abs(row[1] - first[1]) for row in rows)
        momentum_drift = max(abs(row[axis + 2] - first[axis + 2]) / speed for row in rows for axis in range(3))
        initial_error = max(abs(first[axis + 2] - mean_velocity[axis]) / speed for axis in range(3))
        checks = {
            'mass drift': (mass_drift, CONSERVATION_MASS_TOLERANCE),
            'momentum drift': (momentum_drift, CONSERVATION_MOMENTUM_TOLERANCE),
            'momentum of the first report': (initial_error, CONSERVATION_MOMENTUM_TOLERANCE),
        }
        for name, (value, tolerance) in checks.items():
            is_within = value <= tolerance
            print(f"  [{'PASS' if is_within else 'FAIL'}] {name}: {value:.3e} (tolerance {tolerance:.1e})", flush=True)
            if not is_within:
                results['errors'].append(f"{name} {value:.3e} exceeds {tolerance:.1e}")
        results['passed'] = not results['errors']
        results['status'] = 'PASSED' if results['passed'] else 'FAILED'
        return results['passed'], results

    @staticmethod
    def _run_in_empty_folder(executable: Path) -> Tuple[str, Dict[str, str], str]:
        """
        Run a copy of the executable in a temporary folder
        Returns: (console output, content of each text file by name, error).
        The error is None on success.
        """
        # Output goes next to the executable, so every run gets its own copy
        # in an empty folder and cannot reuse a checkpoint.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            run_executable = shutil.copy2(executable, folder)
            try:
                result = subprocess.run([str(run_executable)], cwd=folder, capture_output=True, timeout=600)
            except subprocess.TimeoutExpired:
                return '', {}, "timed out"
            output = result.stdout.decode('utf-8', errors='ignore')
            if 'launch failed' in output or 'launch failed' in result.stderr.decode('utf-8', errors='ignore'):
                return output, {}, "a CUDA kernel failed to launch"
            if result.returncode != 0:
                return output, {}, f"failed with exit code {result.returncode}"
            files = {path.name: path.read_text(errors='ignore') for path in Path(folder).rglob('*.txt')}
            return output, files, None

    def _find_executable(self, config: Dict) -> Path:
        """Return the executable built for a configuration, for any GPU architecture."""
        pattern = f"{config['case_number']}sim_{config['velocity_set']}_sm"
        candidates = [path for path in self.bin_dir.glob(f"{pattern}*") if path.suffix in ('', '.exe')]
        return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else self.bin_dir / pattern

    @staticmethod
    def _available_gpu_count() -> int:
        """Return the number of GPUs visible to CUDA test executables."""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                capture_output=True, text=True, timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return 0
        if result.returncode != 0:
            return 0
        return len([line for line in result.stdout.splitlines() if line.strip()])
    
    def _load_tolerances(self, tol_file: Path) -> Dict:
        """Parse tolerances.txt file"""
        tolerances = {}
        try:
            with open(tol_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    if '=' in line:
                        key, value = line.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        try:
                            # Try to convert to float
                            tolerances[key] = float(value)
                        except ValueError:
                            # Keep as string
                            tolerances[key] = value
            
            return tolerances
        except FileNotFoundError:
            print(f"✗ Tolerances file not found: {tol_file}")
            return None
    
    def _load_reference(self, ref_file: Path) -> Dict:
        """Parse reference_data.txt file"""
        reference = {}
        try:
            with open(ref_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    if ',' in line:
                        key, value = line.split(',', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        try:
                            reference[key] = float(value)
                        except ValueError:
                            reference[key] = value
            
            return reference
        except FileNotFoundError:
            print(f"✗ Reference file not found: {ref_file}")
            return None
    
    def _compile_case(self, case_name: str) -> bool:
        """Compile case with TESTS define"""
        # Get compilation configuration for this case
        if case_name not in TEST_SUITE:
            print(f"  [ERROR] Case {case_name} not in TEST_SUITE configuration")
            return False
        
        config = TEST_SUITE[case_name]
        case_path = config.get('case_dir', case_name)
        if config.get('validation') == 'phase_field':
            return self._compile_phase_case(config)
        velocity_set = os.environ.get('HEPHFLOW_TEST_VELOCITY_SET', config['velocity_set'])
        case_number = config['case_number']
        block_nx, block_ny, block_nz = config['block_size']
        if velocity_set == 'D3Q27':
            block_nx, block_ny, block_nz = (8, 8, 4)
        
        var_h_path = self.src_dir / "var.h"
        memory_layout_path = self.src_dir / "include" / "memory_layout.h"
        
        try:
            # Read original files
            with open(var_h_path, 'r') as f:
                var_h_original = f.read()
            with open(memory_layout_path, 'r') as f:
                memory_layout_original = f.read()
            
            # Update BC_PROBLEM definition
            var_h_modified = re.sub(
                r'^#define BC_PROBLEM\s+\S+',
                f'#define BC_PROBLEM {case_path}\n#define TESTS 1',
                var_h_original,
                count=1,
                flags=re.MULTILINE
            )
            
            # Write modified var.h
            with open(var_h_path, 'w') as f:
                f.write(var_h_modified)
            
            # Modify memory_layout.h with block dimensions
            memory_layout_modified = re.sub(
                r'#define BLOCK_NX \d+',
                f'#define BLOCK_NX {block_nx}',
                memory_layout_original
            )
            memory_layout_modified = re.sub(
                r'#define BLOCK_NY \d+',
                f'#define BLOCK_NY {block_ny}',
                memory_layout_modified
            )
            memory_layout_modified = re.sub(
                r'#define BLOCK_NZ \d+',
                f'#define BLOCK_NZ {block_nz}',
                memory_layout_modified
            )
            
            with open(memory_layout_path, 'w') as f:
                f.write(memory_layout_modified)
            
            print(f"  Updated BC_PROBLEM to {case_path} and enabled TESTS in var.h", flush=True)
            print(f"  Updated block size to {block_nx}x{block_ny}x{block_nz} in memory_layout.h", flush=True)
            print(f"  Compiling with output prefix {case_number}...", flush=True)
            
            # Run compile script with case-specific parameters
            result = subprocess.run(
                ["bash", str(self.src_dir / "compile.sh"), case_number],
                cwd=str(self.src_dir),
                capture_output=True,
                timeout=300
            )
            
            if result.returncode != 0:
                print(f"  [FAIL] Compilation failed with exit code {result.returncode}")
                stderr_output = result.stderr.decode('utf-8', errors='ignore')
                stdout_output = result.stdout.decode('utf-8', errors='ignore')
                
                # Show last 20 lines of output for debugging
                print(f"\n  Last lines of compilation output:")
                all_output = stdout_output + stderr_output
                for line in all_output.split('\n')[-20:]:
                    if line.strip():
                        print(f"    {line}")
                return False
            else:
                # Print ALL compilation output to see debug messages
                output = result.stdout.decode('utf-8', errors='ignore')
                if output:
                    for line in output.split('\n'):
                        if "Test" in line or "Block" in line or "Max registers" in line:
                            print(f"  {line}")
            
            print(f"  [PASS] Compilation successful", flush=True)
            return True
            
        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] Compilation timed out")
            return False
        except Exception as e:
            print(f"  [ERROR] Compilation error: {e}")
            return False
        finally:
            # Restore var.h to original state
            try:
                with open(var_h_path, 'w') as f:
                    f.write(var_h_original)
                
                print(f"  Restored var.h exactly")
            except Exception as e:
                print(f"  [WARNING] Failed to restore var.h: {e}")
            
            # Restore memory_layout.h to original state
            try:
                with open(memory_layout_path, 'w') as f:
                    f.write(memory_layout_original)
                
                print(f"  Restored memory_layout.h to original block size")
            except Exception as e:
                print(f"  [WARNING] Failed to restore memory_layout.h: {e}")

    def _compile_phase_case(self, config: Dict) -> bool:
        """Compile a phase, repeatability or conservation variant without rewriting tracked configuration."""
        environment = os.environ.copy()
        definitions = [f"BC_PROBLEM={config['case_dir']}", *config.get('defines', [])]
        if config.get('validation') == 'phase_field':
            definitions.extend(['TESTS=1', 'PHASE_DIAGNOSTICS'])
        compile_timeout = 300 if config.get('validation') == 'phase_field' else 900
        if config.get('precision') == 'double':
            definitions.extend(['DOUBLE_PRECISION', 'DYNAMIC_SHARED_MEMORY'])
        environment['NVCC_APPEND_FLAGS'] = ' '.join(
            f'-D{definition}' for definition in definitions)
        environment['VELOCITY_SET_OVERRIDE'] = config['velocity_set']
        # Repeatability and conservation cases need the register limit that compile.sh applies.
        # Without it, large kernels build but fail to launch.
        if sys.platform == 'win32' and config.get('validation') == 'phase_field':
            nvcc = shutil.which('nvcc')
            if not nvcc:
                print("  [FAIL] nvcc is not available")
                return False
            cuda_arch = os.environ.get('HEPHFLOW_TEST_CUDA_ARCH', '86')
            output = self.bin_dir / (
                f"{config['case_number']}sim_{config['velocity_set']}_"
                f"sm{cuda_arch}.exe")
            sources = sorted(str(path) for path in self.src_dir.rglob('*.cu'))
            # Same limit as compile.sh. A kernel above it builds but cannot start.
            block_nx, block_ny, block_nz = config['block_size']
            max_registers = min(255, 65536 // (block_nx * block_ny * block_nz))
            command = [
                nvcc, '--std=c++17',
                '-gencode', f'arch=compute_{cuda_arch},code=sm_{cuda_arch}',
                '-rdc=true', '-O3', f'--maxrregcount={max_registers}',
                f'-DSM_{cuda_arch}',
                *[f'-D{definition}' for definition in definitions],
                '-I', str(self.src_dir), *sources,
                '-diag-suppress', '39', '-diag-suppress', '179',
                '-lcudadevrt', '-lcurand', '-o', str(output),
            ]
            try:
                result = subprocess.run(command, cwd=str(self.src_dir),
                                        capture_output=True, timeout=compile_timeout)
            except subprocess.TimeoutExpired:
                print("  [TIMEOUT] Compilation timed out")
                return False
            if result.returncode != 0:
                text = (result.stdout + result.stderr).decode('utf-8', errors='ignore')
                print("  [FAIL] Compilation failed")
                print('\n'.join(text.splitlines()[-30:]))
                return False
            print("  [PASS] Compilation successful")
            return True
        try:
            result = subprocess.run(
                ["bash", str(self.src_dir / "compile.sh"), config['case_number']],
                cwd=str(self.src_dir), env=environment, capture_output=True,
                timeout=compile_timeout)
        except subprocess.TimeoutExpired:
            print("  [TIMEOUT] Compilation timed out")
            return False
        if result.returncode != 0:
            output = (result.stdout + result.stderr).decode('utf-8', errors='ignore')
            print("  [FAIL] Compilation failed")
            print('\n'.join(output.splitlines()[-30:]))
            return False
        print("  [PASS] Compilation successful")
        return True
    
    def _run_simulation(self, case_dir: Path, case_name: str) -> bool:
        """Run simulation executable"""
        try:
            # Determine executable name based on case configuration
            config = TEST_SUITE[case_name]
            velocity_set = os.environ.get('HEPHFLOW_TEST_VELOCITY_SET', config['velocity_set'])
            case_number = config['case_number']
            cuda_arch = os.environ.get('HEPHFLOW_TEST_CUDA_ARCH', '86')
            executable_suffix = '.exe' if sys.platform == 'win32' else ''
            sim_executable = self.bin_dir / (
                f"{case_number}sim_{velocity_set}_sm{cuda_arch}{executable_suffix}")
            if not sim_executable.exists() and config.get('validation') == 'phase_field':
                candidates = [
                    path for path in self.bin_dir.glob(
                        f"{case_number}sim_{velocity_set}_sm*")
                    if path.suffix in ('', '.exe')
                ]
                if candidates:
                    sim_executable = max(candidates,
                                         key=lambda path: path.stat().st_mtime)

            output_dir = config.get('output_dir')
            if output_dir:
                output_path = self.bin_dir / output_dir
                if output_path.exists():
                    def remove_readonly(function, path, _error):
                        os.chmod(path, stat.S_IWRITE)
                        function(path)

                    shutil.rmtree(output_path, onerror=remove_readonly)
            
            if not sim_executable.exists():
                print(f"  [ERROR] Executable not found: {sim_executable}")
                return False
            
            result = subprocess.run(
                [str(sim_executable)],
                cwd=str(case_dir),
                capture_output=True,
                timeout=600  # 10 minute timeout
            )
            
            # Check for test output in stdout
            output = result.stdout.decode('utf-8', errors='ignore')
            stderr = result.stderr.decode('utf-8', errors='ignore')
            
            # Look for test output
            has_test_output = False
            for line in output.split('\n'):
                if "[TEST]" in line:
                    print(f"    TEST OUTPUT: {line}")
                    has_test_output = True
            
            if not has_test_output:
                print(f"  No [TEST] output found in simulation")
                # Print last few lines of output for debugging
                output_lines = output.split('\n')[-10:]
                for line in output_lines:
                    if line.strip():
                        print(f"    {line}")
            
            if result.returncode != 0:
                print(f"  [FAIL] Simulation failed (exit code: {result.returncode})")
                if stderr:
                    print(f"  stderr: {stderr[-500:]}")
                return False
            
            print(f"  [PASS] Simulation completed", flush=True)
            return True
            
        except subprocess.TimeoutExpired:
            print(f"  [TIMEOUT] Simulation timed out (>10 min)")
            return False
        except Exception as e:
            print(f"  [ERROR] Simulation error: {e}")
            return False
    
    def _parse_test_results(self, results_file: Path) -> Dict:
        """Parse test_results.txt file generated by test_metric.inc"""
        results = {}
        try:
            with open(results_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    
                    if ',' in line and not any(c.isalpha() for c in line.split(',')[0]):
                        # Skip data rows (Y_INDEX,...)
                        continue
                    
                    if ',' in line:
                        key, value = line.split(',', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        try:
                            results[key] = float(value)
                        except ValueError:
                            results[key] = value
            
            return results if results else None
            
        except FileNotFoundError:
            print(f"  [ERROR] Test results file not found: {results_file}")
            return None
    
    def _validate_results(self, test_results: Dict, reference: Dict, 
                         tolerances: Dict) -> Tuple[bool, Dict]:
        """Compare test results with reference and tolerances"""
        comparison = {
            'test_metrics': test_results,
            'reference_metrics': reference,
            'violations': []
        }
        
        # Check L2 error absolute
        if 'L2_ERROR_ABSOLUTE' in test_results and 'EXPECTED_L2_ERROR_ABSOLUTE' in reference:
            measured = test_results['L2_ERROR_ABSOLUTE']
            expected = reference['EXPECTED_L2_ERROR_ABSOLUTE']
            tolerance = tolerances.get('L2_ERROR_ABSOLUTE_TOL', expected * 0.05)
            
            if measured > tolerance:
                comparison['violations'].append(
                    f"L2_ERROR_ABSOLUTE: {measured:.2e} > tolerance {tolerance:.2e}"
                )
                print(f"  ✗ L2 Error (absolute): {measured:.2e} (tolerance: {tolerance:.2e})")
            else:
                print(f"  ✓ L2 Error (absolute): {measured:.2e} (tolerance: {tolerance:.2e})")
        
        passed = len(comparison['violations']) == 0
        return passed, comparison

    def _validate_phase_results(self, measured: Dict, tolerances: Dict,
                                config: Dict) -> Tuple[bool, Dict]:
        """Validate AC conservation, boundedness, and scenario invariants."""
        comparison = {'test_metrics': measured, 'violations': []}
        precision = config.get('precision', 'single')
        phase_tolerance = tolerances[
            'MASS_DRIFT_FP64_TOL' if precision == 'double'
            else 'MASS_DRIFT_FP32_TOL']
        phase_tolerance = config.get('mass_drift_tolerance', phase_tolerance)
        profile_tolerance = tolerances[
            'PROFILE_L2_FP64_TOL' if precision == 'double'
            else 'PROFILE_L2_FP32_TOL']

        checks = [
            ('FINITE_COUNT', measured.get('FINITE_COUNT', math.inf),
             tolerances['FINITE_COUNT_TOL']),
            ('PHASE_DRIFT', measured.get('PHASE_DRIFT', math.inf),
             phase_tolerance),
            ('SOURCE_SUM_NORMALIZED',
             measured.get('SOURCE_SUM_NORMALIZED', math.inf),
             tolerances['SOURCE_SUM_NORMALIZED_TOL']),
            ('COMPRESSION_SUM_NORMALIZED',
             measured.get('COMPRESSION_SUM_NORMALIZED', math.inf),
             tolerances['SOURCE_SUM_NORMALIZED_TOL']),
        ]
        if not config.get('clipping_test'):
            checks.append(('PHI_OVERSHOOT',
                           measured.get('PHI_OVERSHOOT', math.inf),
                           tolerances['PHI_OVERSHOOT_TOL']))
        definitions = config.get('defines', [])
        if (not config.get('clipping_test') and
                not config.get('ch_regression') and
                any('PHASE_TEST_PLANAR' in item for item in definitions)):
            checks.append(('PROFILE_L2', measured.get('PROFILE_L2', math.inf),
                           profile_tolerance))
        if config.get('droplet_test'):
            checks.append(('RADIUS_REL_DRIFT',
                           measured.get('RADIUS_REL_DRIFT', math.inf),
                           tolerances['RADIUS_REL_DRIFT_TOL']))
        if config.get('curvature_test'):
            checks.append(('CURVATURE_REL_ERROR',
                           measured.get('CURVATURE_REL_ERROR', math.inf),
                           tolerances['CURVATURE_REL_ERROR_TOL']))
        if config.get('translation_test'):
            checks.append(('PROFILE_L2', measured.get('PROFILE_L2', math.inf),
                           tolerances['TRANSLATION_L2_TOL']))
        if config.get('clipping_test'):
            checks.append(('CLIP_ACCOUNTING_ERROR',
                           measured.get('CLIP_ACCOUNTING_ERROR', math.inf),
                           tolerances['CLIP_ACCOUNTING_ERROR_TOL']))
            if measured.get('CLIP_ABSOLUTE_CORRECTION', 0.0) <= 0.0:
                comparison['violations'].append(
                    'clipping test did not trigger any clipping correction')
        if config.get('capillary_test'):
            checks.extend([
                ('LAPLACE_REL_ERROR', measured.get('LAPLACE_REL_ERROR', math.inf),
                 tolerances['LAPLACE_REL_ERROR_TOL']),
                ('MAX_VELOCITY', measured.get('MAX_VELOCITY', math.inf),
                 tolerances['SPURIOUS_VELOCITY_TOL']),
            ])
            if measured.get('PRESSURE_JUMP', -math.inf) <= 0.0:
                comparison['violations'].append(
                    'capillary pressure jump has the wrong sign')

        for name, value, limit in checks:
            print(f"  {name}: {value:.6e} (limit {limit:.6e})")
            if not math.isfinite(value) or value > limit:
                comparison['violations'].append(
                    f"{name}: {value:.6e} > {limit:.6e}")
        return len(comparison['violations']) == 0, comparison

    def _validate_particle_trajectory(
            self, case_dir: Path, config: Dict, test_results: Dict,
            reference: Dict, tolerances: Dict) -> Tuple[bool, Dict]:
        reference_path = case_dir / "_test" / "reference_trajectory.csv"
        output_path = self.bin_dir / config['output_dir']
        output_files = sorted(output_path.glob("*pCenters*.csv"))

        with open(reference_path, newline='') as handle:
            reference_rows = list(csv.DictReader(handle))
        measured_rows = []
        for path in output_files:
            with open(path, newline='') as handle:
                measured_rows.append(next(csv.DictReader(handle)))

        measured_steps = [int(row['step']) for row in measured_rows]
        measured_step_set = set(measured_steps)
        reference_rows = [
            row for row in reference_rows
            if int(row['step']) in measured_step_set
        ]

        comparison = {
            'test_metrics': test_results,
            'reference_metrics': reference,
            'violations': [],
            'requires_literature_review': False
        }
        if len(reference_rows) != len(measured_rows):
            comparison['violations'].append(
                f"trajectory sample count: {len(measured_rows)} != {len(reference_rows)}")
            return False, comparison

        reference_steps = [int(row['step']) for row in reference_rows]
        if reference_steps != measured_steps:
            comparison['violations'].append(
                f"trajectory sample steps: {measured_steps} != {reference_steps}")
            return False, comparison

        ref_vel = [float(row['vel_y']) for row in reference_rows]
        got_vel = [float(row['vel_y']) for row in measured_rows]
        ref_pos = [float(row['pos_y']) for row in reference_rows]
        got_pos = [float(row['pos_y']) for row in measured_rows]
        steps = reference_steps
        diameter = tolerances.get('PARTICLE_DIAMETER', 15.0)
        radius = diameter / 2.0

        velocity_l2 = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(ref_vel, got_vel)) /
            max(sum(value ** 2 for value in ref_vel), 1.0e-30))
        ref_peak = max(map(abs, ref_vel))
        got_peak = max(map(abs, got_vel))
        peak_change = (got_peak - ref_peak) / max(ref_peak, 1.0e-30)
        max_position_diff = max(
            abs(a - b) for a, b in zip(ref_pos, got_pos))

        def first_contact_index(position):
            return next(
                (index for index, y in enumerate(position) if y <= radius), None)

        ref_contact_index = first_contact_index(ref_pos)
        got_contact_index = first_contact_index(got_pos)
        if ref_contact_index is None or got_contact_index is None:
            contact_difference = (
                0 if ref_contact_index == got_contact_index else math.inf)
        else:
            contact_difference = abs(
                steps[got_contact_index] - steps[ref_contact_index])

        # Estimate terminal settling speed from the pre-contact plateau.  The
        # final samples are a wall-rest state with near-zero velocity, where a
        # relative metric would amplify harmless floating-point noise.
        plateau_end = (
            max(ref_contact_index - 2, 1)
            if ref_contact_index is not None else len(ref_vel))
        plateau_start = max(1, plateau_end - 5)
        ref_terminal = statistics.mean(
            map(abs, ref_vel[plateau_start:plateau_end]))
        got_terminal = statistics.mean(
            map(abs, got_vel[plateau_start:plateau_end]))
        terminal_change = (
            (got_terminal - ref_terminal) / max(ref_terminal, 1.0e-30))

        metrics = {
            'VELOCITY_L2_REL': velocity_l2,
            'PEAK_VELOCITY_REL_CHANGE': peak_change,
            'TERMINAL_VELOCITY_REL_CHANGE': terminal_change,
            'MAX_POSITION_DIFF': max_position_diff,
            'CONTACT_STEP_DIFFERENCE': contact_difference,
            'FINAL_REST_POSITION_DIFF': abs(got_pos[-1] - ref_pos[-1])
        }
        comparison['trajectory_metrics'] = metrics

        checks = [
            ('VELOCITY_L2_REL', velocity_l2,
             tolerances['VELOCITY_L2_REL_TOL']),
            ('PEAK_VELOCITY_REL_CHANGE', abs(peak_change),
             tolerances['PEAK_VELOCITY_REL_TOL']),
            ('TERMINAL_VELOCITY_REL_CHANGE', abs(terminal_change),
             tolerances['TERMINAL_VELOCITY_REL_TOL']),
            ('MAX_POSITION_DIFF_DIAMETER', max_position_diff / diameter,
             tolerances['MAX_POSITION_DIFF_DIAMETER_TOL']),
            ('CONTACT_STEP_DIFFERENCE', contact_difference,
             tolerances['CONTACT_STEP_TOL']),
            ('FINAL_REST_POSITION_DIFF', abs(got_pos[-1] - ref_pos[-1]),
             tolerances['FINAL_REST_POSITION_TOL'])
        ]
        for name, value, limit in checks:
            print(f"  {name}: {value:.6e} (limit {limit:.6e})")
            if not math.isfinite(value) or value > limit:
                comparison['violations'].append(
                    f"{name}: {value:.6e} > {limit:.6e}")

        report_threshold = tolerances['VELOCITY_INCREASE_REPORT_THRESHOLD']
        if peak_change >= report_threshold or terminal_change >= report_threshold:
            comparison['requires_literature_review'] = True
            comparison['violations'].append(
                "settling velocity increased by at least 10%; literature review required")

        if test_results.get('FINITE_STATE') != 1.0:
            comparison['violations'].append("final particle state is non-finite")

        return len(comparison['violations']) == 0, comparison
    
    def run_all_tests(self, test_cases: list = None) -> Tuple[int, int]:
        """Run all specified test cases"""
        if test_cases is None:
            test_cases = ['001_parallelPlates_D3Q19']
        
        passed_count = 0
        failed_count = 0
        skipped_count = 0
        
        results_summary = []
        
        for case in test_cases:
            result = self.run_test_case(case)
            if result[0] is None:
                skipped_count += 1
            elif result[0]:
                passed_count += 1
                results_summary.append(result[1])
            else:
                failed_count += 1
                results_summary.append(result[1])
        
        # Print summary
        print(f"\n\n{'='*70}", flush=True)
        print(f"TEST SUMMARY", flush=True)
        print(f"{'='*70}", flush=True)
        print(f"Passed:  {passed_count}")
        print(f"Failed:  {failed_count}")
        print(f"Skipped: {skipped_count}")
        print(f"Total:   {passed_count + failed_count + skipped_count}")
        
        for result in results_summary:
            status_symbol = "✓" if result['passed'] else "✗"
            print(f"\n{status_symbol} {result['case']}: {result['status']}")
            if result['errors']:
                for error in result['errors']:
                    print(f"    - {error}")
            if 'violations' in result and result['violations']:
                for violation in result['violations']:
                    print(f"    - {violation}")
        
        print(f"\n{'='*70}\n")
        
        return passed_count, failed_count

def main():
    # Detect repository root
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent if script_dir.name == 'tests' else script_dir
    
    print(f"Repository root: {repo_root}", flush=True)
    print(f"Test directory: {script_dir}\n", flush=True)
    
    runner = TestRunner(repo_root)
    
    # Run tests - use command line args or run all configured tests
    if len(sys.argv) > 1:
        test_cases = sys.argv[1:]
    else:
        # Run all tests in TEST_SUITE by default
        test_cases = list(TEST_SUITE.keys())
        print(f"Running all configured tests: {', '.join(test_cases)}\n", flush=True)
    
    passed, failed = runner.run_all_tests(test_cases)
    
    # Exit with appropriate code
    sys.exit(0 if failed == 0 else 1)

if __name__ == '__main__':
    main()
