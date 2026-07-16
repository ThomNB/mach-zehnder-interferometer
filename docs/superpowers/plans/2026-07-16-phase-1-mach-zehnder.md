# Ideal Mach–Zehnder Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify an ideal two-path, single-photon Mach–Zehnder laboratory with deterministic physics, reproducible Monte Carlo sampling, saved analysis artifacts, and a minimal Streamlit interface.

**Architecture:** Use pure functions and deeply immutable frozen dataclasses. `core` owns mathematical primitives and validation, `experiments` owns deterministic matrix evolution, `simulation` owns RNG-driven sampling, and `visualization` only renders precomputed result objects.

**Tech Stack:** Python 3.11+, NumPy, Matplotlib, pytest, Streamlit, setuptools with a `src` package layout.

## Global Constraints

- Use exactly the beam splitter `[[sqrt(R), i*sqrt(1-R)], [i*sqrt(1-R), sqrt(R)]]`.
- Apply operators in the explicit order `B2 @ P @ B1 @ input_state` through named intermediate states.
- Apply phase to the lower path and interpret phase in radians.
- At `R1=R2=0.5, phi=0`, `D0` is dark and `D1` is bright.
- Use `numpy.complex128` for all states and operators and `DEFAULT_ATOL = 1e-12` with zero relative tolerance for physical invariants.
- Reject malformed or non-normalized input states; never silently normalize them.
- Use injected `numpy.random.Generator` instances or local seeds; never use global RNG state.
- Visualization consumes result dataclasses and never recalculates physical quantities.
- Do not add any Phase 2 bomb, absorber, Zeno, noise, loss, density-matrix, or detector-imperfection code.
- Every public function and class has a docstring and type annotations.

---

## File map

- `pyproject.toml`: package metadata, dependencies, pytest configuration.
- `requirements.txt`: direct runtime and test dependencies for simple setup.
- `.gitignore`: Python, test, and Streamlit local artifacts; generated scientific results remain tracked-capable.
- `src/quantum_counterfactuality/core/states.py`: fresh path-basis states.
- `src/quantum_counterfactuality/core/validation.py`: scalar, state, probability, trial, and RNG validation.
- `src/quantum_counterfactuality/core/operators.py`: beam splitter and phase shifter.
- `src/quantum_counterfactuality/experiments/mach_zehnder.py`: immutable deterministic MZI and phase-scan results.
- `src/quantum_counterfactuality/simulation/monte_carlo.py`: immutable sampling results and trial APIs.
- `src/quantum_counterfactuality/visualization/probability_plots.py`: figures built only from result objects.
- `scripts/run_phase_1_analysis.py`: phase-scan/convergence orchestration and CSV serialization.
- `app.py`: Streamlit adapter over public package APIs.
- `tests/test_states.py`: basis-state invariants.
- `tests/test_operators.py`: operator validation and unitarity.
- `tests/test_mach_zehnder.py`: deterministic evolution, analytical fringes, conservation, and invalid inputs.
- `tests/test_monte_carlo.py`: RNG injection, reproducibility, statistics, and invalid trials.
- `tests/test_visualization.py`: result-only plotting and immutable inputs.
- `tests/test_analysis_script.py`: generated PNG and CSV artifacts.
- `tests/test_app.py`: import smoke test and state-display helper.
- `README.md`: physics convention, setup, usage, roadmap, scope, and limitations.

### Task 1: Project foundation and mathematical core

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/quantum_counterfactuality/__init__.py`
- Create: `src/quantum_counterfactuality/core/__init__.py`
- Create: `src/quantum_counterfactuality/core/states.py`
- Create: `src/quantum_counterfactuality/core/validation.py`
- Create: `src/quantum_counterfactuality/core/operators.py`
- Create: `tests/test_states.py`
- Create: `tests/test_operators.py`

**Interfaces:**
- Consumes: no project code.
- Produces: `DEFAULT_ATOL`, `upper_path_state()`, `lower_path_state()`, `beam_splitter(reflectivity)`, `phase_shifter(phase)`, and validation helpers used by every later task.

- [ ] **Step 1: Add package/test configuration and failing core tests**

Configure setuptools to find packages below `src`, require Python 3.11+, declare NumPy, Matplotlib, and Streamlit runtime dependencies plus pytest test dependencies, and configure pytest with `pythonpath = ["src"]`. Add tests equivalent to:

```python
def test_path_basis_is_orthonormal() -> None:
    upper = upper_path_state()
    lower = lower_path_state()
    assert upper.dtype == np.complex128
    assert np.vdot(upper, upper) == pytest.approx(1.0)
    assert np.vdot(lower, lower) == pytest.approx(1.0)
    assert np.vdot(upper, lower) == pytest.approx(0.0)

@pytest.mark.parametrize("reflectivity", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_beam_splitter_is_unitary(reflectivity: float) -> None:
    operator = beam_splitter(reflectivity)
    np.testing.assert_allclose(
        operator.conj().T @ operator,
        np.eye(2),
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )

@pytest.mark.parametrize("phase", [0.0, np.pi / 4, np.pi / 2, np.pi, 2*np.pi])
def test_phase_shifter_is_unitary(phase: float) -> None:
    operator = phase_shifter(phase)
    np.testing.assert_allclose(
        operator.conj().T @ operator,
        np.eye(2),
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
```

Also parameterize invalid reflectivities below zero, above one, NaN, infinity,
strings, and booleans; invalid phases include NaN, infinity, strings, and
booleans. Assert the fresh state factories do not share storage.

- [ ] **Step 2: Run the tests and verify the intended import failure**

Run: `python -m pytest tests/test_states.py tests/test_operators.py -q`

Expected: collection fails because the package/core functions do not exist.

- [ ] **Step 3: Implement minimal validated states and operators**

Use fresh `np.array(..., dtype=np.complex128)` values in each state factory.
Implement scalar validators with `numbers.Real`, explicit boolean rejection,
`np.isfinite`, and inclusive reflectivity bounds. Implement:

```python
DEFAULT_ATOL: Final[float] = 1e-12

def beam_splitter(reflectivity: float) -> NDArray[np.complex128]:
    value = validate_reflectivity(reflectivity)
    reflected_amplitude = np.sqrt(value)
    transmitted_amplitude = 1j * np.sqrt(1.0 - value)
    return np.array(
        [[reflected_amplitude, transmitted_amplitude],
         [transmitted_amplitude, reflected_amplitude]],
        dtype=np.complex128,
    )

def phase_shifter(phase: float) -> NDArray[np.complex128]:
    value = validate_phase(phase)
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * value)]], dtype=np.complex128)
```

Add `validate_atol`, `validate_state`, `validate_trial_count`, `validate_seed`,
and `validate_probabilities`. `validate_state` requires exact shape `(2,)`,
finite components, and `np.isclose(norm, 1, rtol=0, atol=atol)`. Probability
validation clips only boundary-sized roundoff, rejects significant violations,
checks exactly `D0`/`D1`, and removes a total error no larger than `atol`.

- [ ] **Step 4: Run core tests and verify they pass**

Run: `python -m pytest tests/test_states.py tests/test_operators.py -q`

Expected: all basis-state, validation, and unitarity tests pass.

- [ ] **Step 5: Commit the mathematical core**

```bash
git add pyproject.toml requirements.txt .gitignore src/quantum_counterfactuality tests/test_states.py tests/test_operators.py
git commit -m "feat: add validated quantum path primitives"
```

### Task 2: Deterministic Mach–Zehnder evolution

**Files:**
- Create: `src/quantum_counterfactuality/experiments/__init__.py`
- Create: `src/quantum_counterfactuality/experiments/mach_zehnder.py`
- Create: `tests/test_mach_zehnder.py`
- Modify: `src/quantum_counterfactuality/__init__.py`

**Interfaces:**
- Consumes: `beam_splitter`, `phase_shifter`, state/parameter/probability validators, and `DEFAULT_ATOL`.
- Produces: frozen `MachZehnderResult`, frozen `PhaseScanResult`, `simulate_mach_zehnder`, `theoretical_probabilities`, and `scan_phases`.

- [ ] **Step 1: Write failing deterministic-physics tests**

Add parameterized conservation tests across multiple `R1`, `R2`, and phase
values; default-port tests; intermediate-state tests; immutable-result tests;
and analytical cross-checks:

```python
@pytest.mark.parametrize("phase", np.linspace(0.0, 2.0*np.pi, 17))
def test_balanced_probabilities_match_analytical_fringe(phase: float) -> None:
    probabilities = theoretical_probabilities(0.5, 0.5, phase)
    assert probabilities["D0"] == pytest.approx(np.sin(phase / 2.0) ** 2, abs=DEFAULT_ATOL)
    assert probabilities["D1"] == pytest.approx(np.cos(phase / 2.0) ** 2, abs=DEFAULT_ATOL)

def test_default_phase_has_d0_dark_and_d1_bright() -> None:
    result = simulate_mach_zehnder()
    assert result.detector_probabilities["D0"] == pytest.approx(0.0, abs=DEFAULT_ATOL)
    assert result.detector_probabilities["D1"] == pytest.approx(1.0, abs=DEFAULT_ATOL)

def test_operator_order_exposes_expected_intermediate_states() -> None:
    result = simulate_mach_zehnder(0.5, 0.5, np.pi / 3)
    expected_after_b1 = beam_splitter(0.5) @ upper_path_state()
    expected_after_phase = phase_shifter(np.pi / 3) @ expected_after_b1
    expected_output = beam_splitter(0.5) @ expected_after_phase
    np.testing.assert_allclose(result.after_first_beam_splitter, expected_after_b1)
    np.testing.assert_allclose(result.after_phase_shifter, expected_after_phase)
    np.testing.assert_allclose(result.output_state, expected_output)
```

Test `phi=pi` swaps bright/dark ports, `phi=pi/3` gives `(0.25, 0.75)`, scan
arrays are complementary/read-only, and malformed phases/states/scans fail.

- [ ] **Step 2: Run deterministic tests and confirm failure**

Run: `python -m pytest tests/test_mach_zehnder.py -q`

Expected: collection fails because `experiments.mach_zehnder` is absent.

- [ ] **Step 3: Implement frozen results and the single matrix truth path**

Create read-only array/mapping helpers, then implement the explicit evolution:

```python
input_vector = upper_path_state() if input_state is None else validate_state(input_state, atol=atol)
first_operator = beam_splitter(first_reflectivity)
after_first = first_operator @ input_vector
phase_operator = phase_shifter(phase)
after_phase = phase_operator @ after_first
second_operator = beam_splitter(second_reflectivity)
output = second_operator @ after_phase
probabilities = validate_probabilities(
    {"D0": float(abs(output[0]) ** 2), "D1": float(abs(output[1]) ** 2)},
    atol=atol,
)
```

`theoretical_probabilities` delegates to this function and returns a fresh
dict. `scan_phases` validates a finite, non-empty, one-dimensional phase array
and fills arrays by calling `simulate_mach_zehnder` for each phase. Dataclass
post-initialization makes defensive array copies read-only and mapping copies
read-only.

- [ ] **Step 4: Run deterministic tests and the core regression suite**

Run: `python -m pytest tests/test_states.py tests/test_operators.py tests/test_mach_zehnder.py -q`

Expected: all deterministic physics and core tests pass.

- [ ] **Step 5: Commit deterministic physics**

```bash
git add src/quantum_counterfactuality tests/test_mach_zehnder.py
git commit -m "feat: implement ideal Mach-Zehnder evolution"
```

### Task 3: Reproducible Monte Carlo simulation

**Files:**
- Create: `src/quantum_counterfactuality/simulation/__init__.py`
- Create: `src/quantum_counterfactuality/simulation/monte_carlo.py`
- Create: `tests/test_monte_carlo.py`
- Modify: `src/quantum_counterfactuality/__init__.py`

**Interfaces:**
- Consumes: `theoretical_probabilities`, state validation, trial/seed validation, and `DEFAULT_ATOL`.
- Produces: frozen `MonteCarloResult`, `run_single_trial`, and `run_trials`.

- [ ] **Step 1: Write failing RNG and statistical tests**

```python
def test_same_seed_reproduces_counts() -> None:
    first = run_trials(10_000, phase=np.pi / 3, seed=42)
    second = run_trials(10_000, phase=np.pi / 3, seed=42)
    assert first.counts == second.counts

def test_monte_carlo_agrees_with_theory_within_five_sigma() -> None:
    result = run_trials(100_000, phase=np.pi / 3, seed=20260716)
    for detector in ("D0", "D1"):
        assert result.absolute_errors[detector] <= 5.0 * result.standard_errors[detector]

@pytest.mark.parametrize("bad_count", [0, -1, 1.5, True, "100"])
def test_invalid_trial_counts_raise(bad_count: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        run_trials(bad_count)  # type: ignore[arg-type]
```

Also test that injected generators are reproducible, `rng` and `seed` together
raise, invalid generator/seed values raise, `run_single_trial` returns a valid
detector, counts sum to `N`, and every result mapping is read-only.

- [ ] **Step 2: Run Monte Carlo tests and confirm failure**

Run: `python -m pytest tests/test_monte_carlo.py -q`

Expected: collection fails because the simulation module is absent.

- [ ] **Step 3: Implement local/injected RNG sampling**

Resolve RNGs with this contract:

```python
def _resolve_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Provide either rng or seed, not both.")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")
        return rng
    return np.random.default_rng(validate_seed(seed) if seed is not None else None)
```

`run_single_trial` samples `("D0", "D1")` from one uniform/choice operation.
`run_trials` uses `generator.multinomial(n_trials, [p0, p1])`, derives counts,
frequencies, absolute errors, and `sqrt(p*(1-p)/N)` standard errors, and stores
defensive read-only mapping copies in `MonteCarloResult`.

- [ ] **Step 4: Run Monte Carlo and deterministic regression tests**

Run: `python -m pytest tests/test_monte_carlo.py tests/test_mach_zehnder.py -q`

Expected: all sampling, statistics, and deterministic physics tests pass.

- [ ] **Step 5: Commit Monte Carlo simulation**

```bash
git add src/quantum_counterfactuality tests/test_monte_carlo.py
git commit -m "feat: add reproducible photon sampling"
```

### Task 4: Result-only visualizations and reproducible analysis artifacts

**Files:**
- Create: `src/quantum_counterfactuality/visualization/__init__.py`
- Create: `src/quantum_counterfactuality/visualization/probability_plots.py`
- Create: `scripts/run_phase_1_analysis.py`
- Create: `tests/test_visualization.py`
- Create: `tests/test_analysis_script.py`
- Create: `results/data/.gitkeep`
- Create: `results/figures/.gitkeep`

**Interfaces:**
- Consumes: `PhaseScanResult`, `MonteCarloResult`, `scan_phases`, and `run_trials`.
- Produces: phase-scan, probability-comparison, convergence, and save-figure APIs plus the three required result artifacts.

- [ ] **Step 1: Write failing result-only plotting and script tests**

Use Matplotlib's non-interactive backend in tests. Construct result dataclasses
from experiment/simulation calls before invoking visualization:

```python
def test_phase_scan_figure_uses_supplied_result() -> None:
    scan = scan_phases(np.linspace(0.0, 2.0*np.pi, 9))
    figure = phase_scan_figure(scan)
    axes = figure.axes[0]
    assert len(axes.lines) == 2
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), scan.d0_probabilities)
    np.testing.assert_array_equal(axes.lines[1].get_ydata(), scan.d1_probabilities)

def test_analysis_script_writes_required_artifacts(tmp_path: Path) -> None:
    artifacts = run_analysis(output_root=tmp_path, seed=20260716)
    assert artifacts.phase_scan_figure.is_file()
    assert artifacts.convergence_figure.is_file()
    assert artifacts.convergence_csv.is_file()
    with artifacts.convergence_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["photon_count"]) for row in rows] == [10, 100, 1000, 10000]
```

Also assert the visualization module source does not import experiment physics
functions, plot labels/titles/legends exist, saving creates parent directories,
and convergence plots accept only `D0`/`D1`.

- [ ] **Step 2: Run visualization/script tests and confirm failure**

Run: `python -m pytest tests/test_visualization.py tests/test_analysis_script.py -q`

Expected: collection fails because visualization and analysis modules are absent.

- [ ] **Step 3: Implement figures from precomputed fields**

`phase_scan_figure` plots `result.phases` against the two probability arrays.
`probability_comparison_figure` plots supplied theoretical and observed mapping
values. `convergence_figure` reads trial counts, theoretical probabilities,
observed frequencies, and absolute errors from its supplied results and uses a
logarithmic x-axis. `save_figure` creates the parent directory and saves at
publication-readable DPI without selecting custom colors.

- [ ] **Step 4: Implement the analysis orchestration**

Define a frozen `AnalysisArtifacts` path dataclass and:

```python
def run_analysis(output_root: str | Path = "results", seed: int = 20260716) -> AnalysisArtifacts:
    root = Path(output_root)
    scan = scan_phases(np.linspace(0.0, 2.0*np.pi, 361))
    scan_path = save_figure(phase_scan_figure(scan), root / "figures/mzi_phase_scan.png")
    rng = np.random.default_rng(seed)
    convergence = [run_trials(n, phase=np.pi / 3, rng=rng) for n in (10, 100, 1_000, 10_000)]
    convergence_path = save_figure(
        convergence_figure(convergence, detector="D0"),
        root / "figures/mzi_monte_carlo_convergence.png",
    )
    csv_path = write_convergence_csv(convergence, root / "data/mzi_monte_carlo_convergence.csv")
    return AnalysisArtifacts(scan_path, convergence_path, csv_path, tuple(convergence))
```

Write CSV columns for count, theoretical probability, observed frequency,
absolute error, and standard error for both detectors. The CLI prints artifact
paths and all numerical rows.

- [ ] **Step 5: Run artifact tests and the actual analysis**

Run: `python -m pytest tests/test_visualization.py tests/test_analysis_script.py -q`

Expected: all plotting and artifact tests pass.

Run: `python scripts/run_phase_1_analysis.py`

Expected: exit code 0 and all three files exist below `results`.

- [ ] **Step 6: Commit visualizations and analysis**

```bash
git add src/quantum_counterfactuality/visualization scripts results tests/test_visualization.py tests/test_analysis_script.py
git commit -m "feat: generate Mach-Zehnder analysis artifacts"
```

### Task 5: Streamlit laboratory and project documentation

**Files:**
- Create: `app.py`
- Create: `tests/test_app.py`
- Create: `README.md`

**Interfaces:**
- Consumes: all public experiment, simulation, and visualization APIs.
- Produces: the Phase 1 interactive page, documented setup/usage, and an importable state-display helper.

- [ ] **Step 1: Write failing application smoke tests**

Keep page execution behind `main()` so module import is side-effect-free. Test
the pure display-row helper:

```python
def test_state_rows_expose_complex_amplitudes_and_probabilities() -> None:
    rows = state_rows(np.array([1/np.sqrt(2), 1j/np.sqrt(2)], dtype=np.complex128))
    assert [row["path"] for row in rows] == ["upper", "lower"]
    assert rows[0]["amplitude"] == "0.707107+0.000000j"
    assert rows[1]["probability"] == pytest.approx(0.5)

def test_app_import_is_side_effect_free() -> None:
    module = importlib.import_module("app")
    assert callable(module.main)
```

- [ ] **Step 2: Run app tests and confirm failure**

Run: `python -m pytest tests/test_app.py -q`

Expected: collection fails because `app.py` is absent.

- [ ] **Step 3: Implement the minimal Streamlit adapter**

Create sidebar controls for `R1`, `R2`, phase in `[0, 2*pi]`, positive photon
count, and non-negative seed. On `Run experiment`, call
`simulate_mach_zehnder`, `run_trials`, and `scan_phases`; show all four states
with amplitudes and path probabilities, theory/count/frequency/error tables,
the precomputed probability-comparison figure, and the precomputed phase-scan
figure. Use the exact required title and no Phase 2 controls or classes.

- [ ] **Step 4: Write README with physics and operational truth**

Document project purpose and roadmap, state that AI assists development only,
show the basis/operator/order equations, identify `D0` dark and `D1` bright at
default `phi=0`, explain editable installation, tests, analysis script,
Streamlit startup, result paths, current idealized limitations, and Phase 2 as
future Elitzur–Vaidman work. Do not claim hardware realism.

- [ ] **Step 5: Run app tests and import smoke check**

Run: `python -m pytest tests/test_app.py -q`

Expected: all app helper/import tests pass.

Run: `python -c "import app; assert callable(app.main)"`

Expected: exit code 0 with no output.

- [ ] **Step 6: Commit app and README**

```bash
git add app.py tests/test_app.py README.md
git commit -m "feat: add Phase 1 Streamlit laboratory"
```

### Task 6: Full verification and scope audit

**Files:**
- Modify only files implicated by verification failures.

**Interfaces:**
- Consumes: the complete Phase 1 project.
- Produces: fresh verification evidence and a clean, Phase-1-only repository.

- [ ] **Step 1: Install the local package without fetching dependencies**

Run: `python -m pip install -e . --no-deps`

Expected: editable package installation succeeds.

- [ ] **Step 2: Run the complete test suite**

Run: `python -m pytest -q`

Expected: all tests pass with zero failures, errors, skips, or warnings caused by project code.

- [ ] **Step 3: Regenerate and inspect numerical artifacts**

Run: `python scripts/run_phase_1_analysis.py`

Expected: exit code 0; phase-scan PNG, convergence PNG, and convergence CSV are freshly generated and non-empty. Confirm `phi=pi/3` theory is `D0=0.25`, `D1=0.75` and record actual seeded counts/frequencies.

- [ ] **Step 4: Smoke-start Streamlit**

Run: `streamlit run app.py --server.headless true --server.port 8765`

Expected: logs report a local URL and no import/runtime exception. Stop the
server after startup evidence is captured.

- [ ] **Step 5: Audit whitespace, public API documentation, and forbidden scope**

Run: `git diff --check`

Expected: no output and exit code 0.

Run: `rg -n "bomb|absor|zeno|dark.?count|decoher|density.?matrix|machine.?learning" src app.py`

Expected: no matches in implementation code.

Inspect every public function/class for type annotations and non-empty
docstrings, and confirm visualization imports only result types, Matplotlib,
NumPy where needed for display geometry, and standard-library utilities.

- [ ] **Step 6: Commit any verification-only corrections**

If verification required changes, stage only those fixes and tests, then run:

```bash
git commit -m "fix: complete Phase 1 verification"
```

If no corrections were required, do not create an empty commit.
