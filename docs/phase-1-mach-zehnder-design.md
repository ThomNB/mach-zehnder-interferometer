# Phase 1 Design: Ideal Mach–Zehnder Interferometer

## 1. Scope

Phase 1 implements an ideal, single-photon Mach–Zehnder interferometer in a
two-dimensional path Hilbert space. It provides complex state evolution,
lossless optical operators, Born-rule detector probabilities, reproducible
Monte Carlo sampling, phase scans, convergence artifacts, and a minimal
Streamlit teaching interface.

The implementation uses pure functions and frozen result dataclasses. There is
no mutable `MachZehnderInterferometer` object and no general quantum-circuit
framework. The module boundary is deliberately narrow: `core` contains pure
mathematics and validation, `experiments` contains deterministic MZI physics,
`simulation` contains random sampling, and `visualization` renders already
computed results.

## 2. Explicit non-scope

This phase does not implement bombs, absorbers, absorbed states,
interaction-free success metrics, repeated interrogation, the quantum Zeno
effect, optical loss, detector inefficiency, dark counts, partial absorption,
decoherence, density matrices, multi-photon sources, quantum erasers, Hardy's
paradox, machine learning, authentication, deployment, or unused placeholder
classes for any of these features.

Phase 2 may add an ideal Elitzur–Vaidman absorbing-bomb experiment as a separate
experiment module that reuses the validated Phase 1 state and operator
functions. Phase 1 does not pre-implement that module.

## 3. Physics convention

### 3.1 Hilbert space and input state

The ordered path basis is

```math
|u\rangle = \begin{pmatrix}1\\0\end{pmatrix},\qquad
|l\rangle = \begin{pmatrix}0\\1\end{pmatrix}.
```

Array index 0 is the upper path and detector `D0`; array index 1 is the lower
path and detector `D1`. The default input is $`|\psi_0\rangle=|u\rangle`$.
States and operators use `numpy.complex128`.

### 3.2 Beam splitter and phase shifter

`reflectivity` is the probability reflectivity represented by the diagonal
matrix elements; transmissivity is $`1-R`$. The lossless beam splitter is

```math
B(R)=\begin{pmatrix}
\sqrt R & i\sqrt{1-R}\\
i\sqrt{1-R} & \sqrt R
\end{pmatrix},\qquad 0\le R\le1.
```

The lower-path phase shifter, with phase in radians, is

```math
P(\phi)=\begin{pmatrix}1&0\\0&e^{i\phi}\end{pmatrix}.
```

Both operators are unitary. Tests use $`B^\dagger B=I`$ and
$`P^\dagger P=I`$ with zero relative tolerance and an absolute tolerance of
$`10^{-12}`$.

### 3.3 Operator order and detector convention

Matrix multiplication acts on column vectors from right to left. The code will
spell out every intermediate state in this exact order:

```math
|\psi_1\rangle=B(R_1)|\psi_0\rangle,
\quad |\psi_2\rangle=P(\phi)|\psi_1\rangle,
\quad |\psi_{\mathrm{out}}\rangle=B(R_2)|\psi_2\rangle.
```

Thus

```math
|\psi_{\mathrm{out}}\rangle=B(R_2)P(\phi)B(R_1)|\psi_0\rangle.
```

For the default input, the output amplitudes are

```math
a_0=\sqrt{R_1R_2}-\sqrt{(1-R_1)(1-R_2)}e^{i\phi},
```

```math
a_1=i\left[\sqrt{R_1(1-R_2)}+
\sqrt{(1-R_1)R_2}e^{i\phi}\right].
```

The Born probabilities are $`P(D_0)=|a_0|^2`$ and
$`P(D_1)=|a_1|^2`$. For $`R_1=R_2=1/2`$,

```math
P(D_0)=\sin^2(\phi/2),\qquad
P(D_1)=\cos^2(\phi/2).
```

At the default phase $`\phi=0`$, `D0` is the dark port and `D1` is the bright
port: $`P(D_0)=0`$ and $`P(D_1)=1`$. At $`\phi=\pi`$, the ports exchange roles.
These labels and the default phase are fixed across code, tests, README, the
analysis script, and the Streamlit interface.

## 4. Immutable result structures

All result dataclasses are declared with `@dataclass(frozen=True)`. NumPy arrays
stored in results are defensive copies with `writeable=False`; mappings are
defensive copies exposed through read-only mapping proxies. This makes the
contents immutable as well as preventing field reassignment.

### 4.1 `MachZehnderResult`

Fields:

- `first_beam_splitter_reflectivity: float`
- `second_beam_splitter_reflectivity: float`
- `phase: float`
- `input_state: NDArray[np.complex128]`
- `after_first_beam_splitter: NDArray[np.complex128]`
- `after_phase_shifter: NDArray[np.complex128]`
- `output_state: NDArray[np.complex128]`
- `detector_probabilities: Mapping[str, float]`

The probability mapping has exactly the keys `D0` and `D1`.

### 4.2 `PhaseScanResult`

Fields:

- `first_beam_splitter_reflectivity: float`
- `second_beam_splitter_reflectivity: float`
- `phases: NDArray[np.float64]`
- `d0_probabilities: NDArray[np.float64]`
- `d1_probabilities: NDArray[np.float64]`

The three arrays have the same one-dimensional, non-empty shape and are
read-only.

### 4.3 `MonteCarloResult`

Fields:

- `first_beam_splitter_reflectivity: float`
- `second_beam_splitter_reflectivity: float`
- `phase: float`
- `n_trials: int`
- `counts: Mapping[str, int]`
- `observed_frequencies: Mapping[str, float]`
- `theoretical_probabilities: Mapping[str, float]`
- `absolute_errors: Mapping[str, float]`
- `standard_errors: Mapping[str, float]`

Each mapping has exactly the keys `D0` and `D1`. Standard error is
$`\sqrt{p(1-p)/N}`$. Confidence intervals are not added because they are
optional and the standard error supplies the required convergence scale.

## 5. Public function contracts

### 5.1 `core`

```python
def upper_path_state() -> NDArray[np.complex128]: ...
def lower_path_state() -> NDArray[np.complex128]: ...
def beam_splitter(reflectivity: float) -> NDArray[np.complex128]: ...
def phase_shifter(phase: float) -> NDArray[np.complex128]: ...
def validate_state(
    state: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]: ...
```

State factory functions return fresh arrays so callers cannot mutate shared
global state. Operator functions validate their scalar inputs before creating
matrices.

### 5.2 `experiments`

```python
def simulate_mach_zehnder(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> MachZehnderResult: ...

def theoretical_probabilities(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> dict[str, float]: ...

def scan_phases(
    phases: ArrayLike,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> PhaseScanResult: ...
```

`simulate_mach_zehnder` is the single authoritative matrix-evolution path.
`theoretical_probabilities` delegates to it and returns a fresh dictionary.
`scan_phases` repeatedly calls the same deterministic physics path; it does not
introduce a second probability formula.

### 5.3 `simulation`

```python
def run_single_trial(
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    atol: float = DEFAULT_ATOL,
) -> Literal["D0", "D1"]: ...

def run_trials(
    n_trials: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    atol: float = DEFAULT_ATOL,
) -> MonteCarloResult: ...
```

Both functions obtain probabilities only through
`theoretical_probabilities`. Sampling never uses NumPy's global random state.
Callers may supply an existing `numpy.random.Generator`, or a non-negative
integer `seed` from which the function creates one. Supplying both is an error.
An injected generator is consumed in place, which is NumPy's explicit RNG
contract; no other mutable state is retained. `run_trials` uses one vectorized
multinomial draw and returns all derived statistics in an immutable result.

### 5.4 `visualization`

```python
def phase_scan_figure(result: PhaseScanResult) -> matplotlib.figure.Figure: ...
def probability_comparison_figure(
    result: MonteCarloResult,
) -> matplotlib.figure.Figure: ...
def convergence_figure(
    results: Sequence[MonteCarloResult],
    detector: Literal["D0", "D1"] = "D0",
) -> matplotlib.figure.Figure: ...
def save_figure(figure: Figure, output_path: str | Path) -> Path: ...
```

These functions accept computed result objects. They may calculate only visual
coordinates such as bar positions; they do not call MZI physics functions or
recompute amplitudes, probabilities, frequencies, errors, or standard errors.
The analysis script alone serializes the already-computed convergence fields to
CSV.

## 6. Validation and floating-point policy

`DEFAULT_ATOL = 1e-12` is the shared absolute tolerance. Public APIs reject a
non-finite or non-positive tolerance. Relative tolerance is zero in physical
invariant checks so behavior does not scale silently with magnitude.

- Reflectivities must be finite real scalars in the closed interval `[0, 1]`.
  Booleans are rejected even though Python treats them as integers.
- Phase must be a finite real scalar in radians. Any finite real value is
  accepted; no automatic wrapping is performed.
- An input state must convert to a finite `complex128` array with exact shape
  `(2,)` and norm within `DEFAULT_ATOL` of one. Invalid states raise; states are
  never automatically normalized.
- Trial count must be a positive integer and not a boolean.
- Seed must be a non-negative integer and not a boolean.
- Phase-scan inputs must form a non-empty, one-dimensional array of finite real
  values.

Born probabilities are first calculated as real squared magnitudes. `atol` only
decides whether a set of probabilities is acceptable: a negative value, a value
above one, or a total outside tolerance raises a clear `ValueError`. An accepted
set is divided by its total to remove roundoff.

`atol` never erases a small probability. Until Phase 2, values below `1e-12`
were snapped to zero, which hid real dark-port leaks such as
$`\sin^2(\phi/2)\approx2.5\times10^{-13}`$ at $`\phi=10^{-6}`$. Now only values
below `PROBABILITY_ROUNDOFF` (about `3e-30`, the square of the amplitude
roundoff) are reported as exactly zero.

## 7. Data and control flow

1. `core` validates parameters and constructs fresh states/operators.
2. `simulate_mach_zehnder` applies `B1`, then `P`, then `B2`, retaining every
   state and deriving detector probabilities once from the final state.
3. `theoretical_probabilities` exposes those probabilities as a fresh mapping.
4. `simulation` requests the theoretical mapping, samples with an injected or
   locally seeded generator, and calculates observed statistics.
5. The analysis script creates phase-scan and Monte Carlo result objects,
   passes them to visualization, and writes their fields to the requested files.
6. Streamlit calls the same experiment, simulation, phase-scan, and
   visualization APIs; it contains no duplicate physics formulas.

## 8. Test strategy

Tests are written before implementation and cover:

- basis-state normalization and orthogonality;
- beam-splitter unitarity for `R = 0, 0.2, 0.5, 0.8, 1`;
- phase-shifter unitarity for `0, pi/4, pi/2, pi, 2*pi`;
- probability conservation over parameter combinations;
- the default `phi=0` convention (`D0` dark, `D1` bright) and the swapped
  `phi=pi` convention;
- the 50:50 analytical fringe formulas
  `sin(phi/2)**2` and `cos(phi/2)**2` versus the independent matrix path at
  representative phases;
- complementary phase-scan arrays and their shape/immutability;
- seeded Monte Carlo reproducibility;
- agreement at `phi=pi/3`, where `P(D0)=1/4` and `P(D1)=3/4`, using a fixed
  seed and a tolerance expressed as several binomial standard errors;
- invalid reflectivity, phase, state, tolerance, phase scan, RNG/seed, and trial
  inputs;
- visualization functions consuming precomputed dataclasses and returning
  figures without modifying inputs;
- analysis-script artifact generation and import/smoke coverage for `app.py`.

The analytical formula appears only as a test oracle and documentation. The
production implementation retains one matrix-based source of physical truth.

## 9. Project and artifact layout

The current directory is the project root. It will contain `pyproject.toml`,
`requirements.txt`, `README.md`, `app.py`, a `src/quantum_counterfactuality`
package with the four prescribed module groups, `tests`, and
`scripts/run_phase_1_analysis.py`.

The analysis script writes:

- `results/figures/mzi_phase_scan.png`;
- `results/figures/mzi_monte_carlo_convergence.png`;
- `results/data/mzi_monte_carlo_convergence.csv`.

The phase scan uses 361 inclusive points from `0` to `2*pi`. The convergence
experiment uses `phi=pi/3`, trial counts `10`, `100`, `1_000`, and `10_000`,
and a fixed seed. The CSV records both detectors' theoretical probabilities,
observed frequencies, counts, absolute errors, and standard errors.

## 10. Acceptance criteria

Phase 1 is accepted only when the package installs or runs directly, all tests
pass, operator unitarity and probability conservation hold, the documented
bright/dark convention is reproduced, seeded statistics agree with theory, all
three analysis artifacts are generated, the Streamlit application passes a
startup smoke test, public APIs have type annotations and docstrings, and
`git diff --check` reports no whitespace errors when a Git repository is
available.

The README will explicitly describe this as an ideal two-path state model, not
a complete laboratory-hardware simulation, and will state that AI is only a
development aid. Phase 2 remains unimplemented.
