# Quantum Counterfactuality Lab

Quantum Counterfactuality Lab is a project focused on quantum physics modeling and numerical experiments, with the long-term goal of studying interaction-free measurement and its quantum Zeno enhancements. The repository currently implements **Phase 1: an ideal single-photon Mach–Zehnder interferometer simulation engine** and **Phase 1.5: an interactive Pygame visualization layer**.

AI is used only to assist with coding, testing, debugging, documentation, and visualization. AI is not the subject of this project, and the project does not include machine learning functionality.

## Long-Term Roadmap

1. Ideal single-photon Mach–Zehnder interferometer (current stage).
2. Ideal Elitzur–Vaidman bomb tester.
3. Interaction-free measurement under nonideal conditions.
4. Quantum Zeno-enhanced bomb tester.
5. Comparison of the original EV and Zeno schemes across different loss, noise, and experimental parameters.

The next phase will introduce an ideal absorbing bomb for the Elitzur–Vaidman experiment. Phase 2 is **not yet implemented**.

## Implemented in Phase 1

- A two-dimensional upper/lower path Hilbert space with complex probability amplitudes.
- Lossless beam splitters with arbitrary probability reflectivity.
- Phase evolution on the lower path.
- Explicit three-step MZI state evolution.
- Theoretical `D0` and `D1` probabilities calculated using the Born rule.
- Single and repeated single-photon sampling with an injectable `numpy.random.Generator` or seed.
- Counts, observed frequencies, absolute errors, and binomial standard errors.
- A phase scan, a Monte Carlo convergence CSV, and two result figures.
- A minimal Streamlit interface for teaching and research.
- Automated tests for physical invariants, invalid inputs, and statistical consistency.

## Phase 1.5: Interactive Pygame Lab

Phase 1.5 adds a 1280 × 800 interactive lab interface on top of the existing simulation engine. The window displays the photon source, BS1, upper/lower paths, mirrors, lower-path phase shifter, BS2, and `D0`/`D1` detectors. It provides:

- Sliders for `R1`, `R2`, and `phi`.
- A photon count input constrained to `1 <= N <= 1_000_000`.
- An `Animate 1` single-photon animation.
- A `Run N` Monte Carlo batch experiment.
- The current stage label, a read-only state vector, path amplitudes, and detector probabilities.
- Theoretical probabilities, observed counts, observed frequencies, and absolute errors.

After BS1, the single-photon animation displays amplitude packets on both unmeasured paths simultaneously; it does not randomly depict one path as the photon's "actual path." Packet opacity is only a qualitative representation of the amplitude magnitude in the existing stage state. It is neither a path probability nor an additional path measurement. When `R1=0`, `R1=1`, or a path amplitude is near zero, the corresponding packet is hidden or substantially dimmed to avoid suggesting that the photon always splits equally between the two paths.

The single-photon detector outcome is sampled once by the existing `run_single_trial` function when the animation starts. The animation then proceeds deterministically. This detection is shown only in a separate last-click display and is not included in batch statistics. Batch statistics are generated exclusively when `Run N` calls the existing `run_trials` function. In IDLE mode, the inspector always displays the `output_state` for the current parameters and refreshes immediately when those parameters change.

Launch the graphical interface:

```bash
quantum-mzi-pygame
```

Alternatively, run the module directly:

```bash
python -m quantum_counterfactuality.visualization.pygame_app
```

The Pygame layer does not define beam-splitter or phase-shifter matrices, evolve quantum states, recalculate detector probabilities, or perform sampling in the renderer. Detector probabilities are read directly from `MachZehnderResult.detector_probabilities`. All physics calculations remain in `core/`, `experiments/`, and `simulation/`.

## Physics Conventions

The ordered path basis is

\[
|u\rangle=\begin{pmatrix}1\\0\end{pmatrix},\qquad
|l\rangle=\begin{pmatrix}0\\1\end{pmatrix},
\]

The default input is \(|\psi_0\rangle=|u\rangle\). Index 0 corresponds to the upper path and `D0`; index 1 corresponds to the lower path and `D1`. All states and operators use `numpy.complex128`.

### Beam splitter

`R` is the probability reflectivity associated with the matrix's diagonal amplitudes, and the transmissivity is `1-R`:

\[
B(R)=\begin{pmatrix}
\sqrt R&i\sqrt{1-R}\\
i\sqrt{1-R}&\sqrt R
\end{pmatrix}.
\]

The implementation and tests verify \(B^\dagger B=I\).

### Phase shifter

The phase is expressed in radians and acts only on the lower path:

\[
P(\phi)=\begin{pmatrix}1&0\\0&e^{i\phi}\end{pmatrix}.
\]

The implementation and tests verify \(P^\dagger P=I\).

### Operator order and port definitions

Operators act on column vectors from right to left. The code explicitly preserves the following three steps:

\[
|\psi_1\rangle=B(R_1)|\psi_0\rangle,
\quad |\psi_2\rangle=P(\phi)|\psi_1\rangle,
\quad |\psi_{\mathrm{out}}\rangle=B(R_2)|\psi_2\rangle.
\]

The full evolution is

\[
|\psi_{\mathrm{out}}\rangle=B(R_2)P(\phi)B(R_1)|\psi_0\rangle.
\]

For `R1=R2=0.5`:

\[
P(D_0)=\sin^2(\phi/2),\qquad P(D_1)=\cos^2(\phi/2).
\]

At the default `phi=0`, `D0` is therefore the **dark port**, with theoretical probability 0, and `D1` is the **bright port**, with theoretical probability 1. The ports swap at `phi=pi`. The code, tests, result figures, and interface consistently follow this convention.

## Software Architecture

```text
src/quantum_counterfactuality/
├── core/            # States, operators, and shared validation
├── experiments/     # Purely deterministic Mach–Zehnder physics
├── simulation/      # RNG injection and Monte Carlo statistics
└── visualization/   # Matplotlib/Pygame; consumes precomputed results only
```

The core interfaces are pure functions. State evolution, phase scans, and Monte Carlo simulations return frozen dataclasses. NumPy arrays and mappings within the results are also protected by read-only defensive copies. There is no mutable interferometer object or general-purpose quantum circuit framework.

See [`docs/phase-1-mach-zehnder-design.md`](docs/phase-1-mach-zehnder-design.md) for the detailed design.

## Installation

Requires Python 3.11 or a compatible newer version.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[test]"
```

Alternatively, install from the dependency list:

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-deps
```

## Running Tests

```bash
python3 -m pytest -q
```

The tests cover path-basis orthogonality, beam-splitter and phase-shifter unitarity, probability conservation, bright/dark ports, analytical interference fringes, immutable results, RNG reproducibility, statistical consistency, and invalid inputs.

Automated Pygame tests require only SDL dummy mode; `tests/conftest.py` configures a headless driver for pytest. You can also explicitly run a smoke test with a limited number of frames:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -c "from quantum_counterfactuality.visualization.pygame_app import run_pygame_app; raise SystemExit(run_pygame_app(max_frames=5))"
```

Normal windowed mode is intended for a local manual smoke test and is not a mandatory automated CI acceptance check:

```bash
python -m quantum_counterfactuality.visualization.pygame_app
```

## Generating Phase 1 Results

```bash
python3 scripts/run_phase_1_analysis.py
```

The script generates:

- `results/figures/mzi_phase_scan.png`;
- `results/figures/mzi_monte_carlo_convergence.png`;
- `results/data/mzi_monte_carlo_convergence.csv`.

The convergence experiment uses `phi=pi/3`, where the theoretical probabilities are `P(D0)=0.25` and `P(D1)=0.75`. It uses a fixed seed to simulate batches of 10, 100, 1,000, and 10,000 photons.

## Launching Streamlit

```bash
streamlit run app.py
```

The interface lets you adjust `R1`, `R2`, `phi`, the photon count, and the random seed. It displays complex amplitudes and path probabilities at each stage, theoretical and observed detector statistics, comparison bar charts, and interference fringes.

## Current Limitations

This project provides an ideal two-dimensional path-state numerical model and educational/experimental visualizations, rather than a complete simulation of real experimental hardware. It currently assumes single-photon input, lossless optical components, perfect coherence, ideal detectors, and precise phase control. It does not include an absorber, a bomb object, interaction-free measurement success outcomes, quantum Zeno dynamics, detector efficiency or dark counts, optical loss, partial absorption, decoherence, density matrices, or multiphoton sources. Phase 2 is not yet implemented.

These limitations are deliberate boundaries of the current phase, not placeholder implementations awaiting integration.
