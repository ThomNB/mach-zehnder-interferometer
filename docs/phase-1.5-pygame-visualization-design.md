# Phase 1.5 Design: Interactive Pygame Mach–Zehnder Visualization

## 1. Scope

Phase 1.5 adds a desktop visual experiment layer above the validated Phase 1
numerical engine. It renders an ideal Mach–Zehnder interferometer, animates one
photon as two unmeasured path-amplitude packets followed by one detector click,
and displays existing deterministic and Monte Carlo results.

The existing `core`, `experiments`, and `simulation` implementations are not
rewritten. Phase 1.5 adds no alternative state evolution, probability formula,
random sampler, or validation policy.

The selected window is a 1280 × 800 laboratory layout:

- top: `R1`, `R2`, lower-path phase `phi`, and photon-count controls;
- left: a large optical bench with source, BS1, upper/lower paths, two mirrors,
  lower-path phase shifter, BS2, D0, and D1;
- right: current state vector, complex amplitudes, and detector probabilities;
- bottom: single-photon/batch controls and observed statistics.

## 2. Explicit non-scope

This phase does not add an Elitzur–Vaidman bomb, absorption, interaction-free
success, repeated interrogation, Quantum Zeno dynamics, loss, detector
imperfections, decoherence, density matrices, multi-photon quantum states, or a
general optical scene/circuit framework. It does not replace the existing
Streamlit page or Matplotlib result plots.

## 3. Immutable physics contract

Pygame consumes the existing convention unchanged:

\[
B(R)=
\begin{pmatrix}
\sqrt R&i\sqrt{1-R}\\
i\sqrt{1-R}&\sqrt R
\end{pmatrix},
\qquad
P(\phi)=
\begin{pmatrix}
1&0\\
0&e^{i\phi}
\end{pmatrix}.
\]

\[
|\psi_{\mathrm{out}}\rangle=B(R_2)P(\phi)B(R_1)|u\rangle.
\]

For `R1=R2=0.5`:

\[
P(D_0)=\sin^2(\phi/2),\qquad
P(D_1)=\cos^2(\phi/2).
\]

At `phi=0`, D0 is the dark port and D1 is the bright port. The Pygame layer
does not implement these matrices or formulas. It calls:

```python
simulate_mach_zehnder(...)
run_single_trial(...)
run_trials(...)
```

and reads `MachZehnderResult` and `MonteCarloResult`.

## 4. Module boundaries

All new interactive code lives under `visualization`:

```text
src/quantum_counterfactuality/visualization/
├── probability_plots.py     # existing Matplotlib output, unchanged
├── pygame_models.py         # frozen presentation state and enums
├── pygame_controller.py     # engine delegation and pure state transitions
├── pygame_renderer.py       # Pygame drawing and screen geometry only
└── pygame_app.py            # Pygame lifecycle, events, clock, and entry point
```

### 4.1 `pygame_models.py`

This module defines presentation state without calculating physics:

```python
class AnimationStage(str, Enum):
    IDLE = "idle"
    SOURCE_TO_BS1 = "source_to_bs1"
    DUAL_PATH_TO_MIRRORS = "dual_path_to_mirrors"
    DUAL_PATH_TO_BS2 = "dual_path_to_bs2"
    BS2_TO_DETECTOR = "bs2_to_detector"
    DETECTOR_CLICK = "detector_click"

@dataclass(frozen=True)
class VisualizationParameters:
    first_reflectivity: float = 0.5
    second_reflectivity: float = 0.5
    phase: float = 0.0
    photon_count: int = 1_000

@dataclass(frozen=True)
class PhotonAnimation:
    stage: AnimationStage
    elapsed_seconds: float
    detected_at: Literal["D0", "D1"] | None

@dataclass(frozen=True)
class PygameUIState:
    active_slider: Literal["R1", "R2", "phase"] | None
    photon_count_buffer: str
    photon_count_focused: bool

@dataclass(frozen=True)
class PygameAppState:
    parameters: VisualizationParameters
    experiment: MachZehnderResult
    batch_result: MonteCarloResult | None
    animation: PhotonAnimation
    ui: PygameUIState
    status_message: str
```

The app replaces frozen instances rather than mutating them. Pygame surfaces,
fonts, rectangles, and the clock remain runtime drawing resources and are not
stored inside the result state.

### 4.2 `pygame_controller.py`

The controller is the only new module that calls the numerical engine. Its
public operations are:

```python
def create_initial_state(
    parameters: VisualizationParameters = VisualizationParameters(),
) -> PygameAppState: ...

def update_parameters(
    state: PygameAppState,
    parameters: VisualizationParameters,
) -> PygameAppState: ...

def start_single_photon(
    state: PygameAppState,
    *,
    rng: np.random.Generator,
) -> PygameAppState: ...

def advance_animation(
    state: PygameAppState,
    delta_seconds: float,
) -> PygameAppState: ...

def run_batch_experiment(
    state: PygameAppState,
    *,
    rng: np.random.Generator,
) -> PygameAppState: ...

def reset_statistics(state: PygameAppState) -> PygameAppState: ...
def current_state_vector(state: PygameAppState) -> NDArray[np.complex128]: ...
```

`create_initial_state` and physical parameter changes call
`simulate_mach_zehnder`. `start_single_photon` calls `run_single_trial`.
`run_batch_experiment` calls `run_trials`. No other physical computation occurs.

Changing `R1`, `R2`, or phase cancels an animation, refreshes the deterministic
result, and clears old batch statistics. Changing only photon count cancels an
animation and clears batch statistics but retains the still-valid deterministic
result. Invalid controller inputs propagate the existing engine's clear
exceptions; the UI prevents invalid values from being submitted normally.

### 4.3 `pygame_renderer.py`

The renderer accepts a Pygame surface and a `PygameAppState`. It draws:

- a photon source;
- two diagonal beam splitters;
- upper and lower path polylines;
- two mirrors;
- a lower-path phase plate;
- D0 and D1 detectors;
- top controls, right inspector, bottom buttons, and statistics;
- amplitude packets and detector highlights selected by animation stage.

It may interpolate screen coordinates and format existing complex numbers. It
does not import quantum operators, derive amplitudes, square magnitudes, compute
probabilities, or sample detectors. Packet brightness is decorative and fixed;
the numerical amplitude is shown as text from the existing state vector.

### 4.4 `pygame_app.py`

The app owns Pygame initialization, the 60 FPS clock, mouse/keyboard events, and
one locally created `numpy.random.Generator`. It forwards semantic actions to
controller functions and passes resulting state to the renderer.

`run_pygame_app(max_frames: int | None = None, rng: Generator | None = None)`
supports automated finite-frame smoke tests. The CLI `main()` uses an unlimited
frame count and a fresh local generator.

## 5. Animation semantics

One animation takes these stages:

1. `SOURCE_TO_BS1`: one packet travels from source to BS1; the panel shows
   `input_state`.
2. `DUAL_PATH_TO_MIRRORS`: two synchronized packets leave BS1 toward the upper
   and lower mirrors; the panel shows `after_first_beam_splitter`.
3. `DUAL_PATH_TO_BS2`: packets travel from the mirrors toward BS2; the lower
   packet passes the phase plate; the panel shows `after_phase_shifter`.
4. `BS2_TO_DETECTOR`: packets visually recombine at BS2, then one output packet
   travels to the detector already sampled by `run_single_trial`; the panel
   shows `output_state`.
5. `DETECTOR_CLICK`: D0 or D1 glows briefly before returning to `IDLE`.

No upper/lower path is sampled or recorded. The two packets depict unmeasured
path amplitudes, not two photons. The final click is the only sampled outcome.

Animation timing is based on `delta_seconds`; the controller carries excess time
across stage boundaries. Controls are disabled during an animation. Escape
cancels the animation and returns to a state consistent with current parameters.

## 6. Controls and experiment mode

- `R1` and `R2` sliders cover `[0, 1]` in increments of `0.01`.
- The phase slider covers `[0, 2*pi]` radians in increments of `0.01`.
- Photon count is a focused numeric field. Digits edit the buffer; Enter or
  focus loss submits it.
- Empty, zero, negative, or non-integer photon counts leave the last valid value
  unchanged and display a status message.
- `Animate photon` starts the single-photon state machine.
- `Run N photons` calls `run_trials` once and displays theory, counts, observed
  frequencies, and absolute errors. It does not animate every trial.
- `Reset statistics` clears only the batch result.

The right inspector always shows the stage-appropriate state vector, both
complex amplitudes, and final D0/D1 probabilities read from
`MachZehnderResult.detector_probabilities`.

## 7. Dependencies and entry points

Add `pygame>=2.5` to `pyproject.toml` and `requirements.txt`. Add:

```toml
[project.scripts]
quantum-mzi-pygame = "quantum_counterfactuality.visualization.pygame_app:main"
```

Users can launch with either:

```bash
quantum-mzi-pygame
python3 -m quantum_counterfactuality.visualization.pygame_app
```

Pygame initialization failures produce a clear error and a non-zero CLI exit.
Window close exits cleanly.

## 8. Test strategy

Tests set `SDL_VIDEODRIVER=dummy` before importing Pygame.

- Import/entry tests verify all new modules import and the app runs a finite
  number of headless frames.
- Controller tests compare its deterministic, single-trial, and batch results
  with direct calls to the existing engine using identical parameters and
  independently seeded generators.
- State-machine tests verify stage order, stage-to-state-vector mapping,
  parameter-change cancellation, statistic clearing, and delta-time carryover.
- Renderer tests draw every stage onto a dummy 1280 × 800 surface without
  mutating the supplied immutable state.
- Physics-boundary tests parse the new modules with `ast`: they reject imports
  of beam splitters, phase shifters, or core operators; matrix multiplication;
  squared-magnitude or trigonometric probability expressions; and calls to
  `abs`, `sin`, `cos`, `sqrt`, or `exp`.
- The full Phase 1 suite remains green.

## 9. Acceptance criteria

Phase 1.5 is accepted when:

1. Pygame imports and starts in dummy and normal video modes.
2. The 1280 × 800 selected laboratory layout contains all specified optical
   components and controls.
3. Single-photon animation uses dual unmeasured amplitude packets and a final
   engine-sampled detector click.
4. State-vector and detector panels consume `MachZehnderResult`.
5. Batch mode consumes `MonteCarloResult`.
6. Controller outputs match direct Phase 1 engine calls for fixed parameters and
   seeds.
7. AST tests find no duplicate quantum calculations in Pygame modules.
8. README documents Phase 1.5, installation, controls, launch commands, and the
   strict visualization/physics boundary.
9. The complete test suite and `git diff --check` pass.
10. Phase 2 remains unimplemented.
