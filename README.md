# Quantum Counterfactuality Lab

A numerical laboratory for **interaction-free measurement**: detecting an
absorbing object with a photon that the object did not absorb.

![A photon passes both arms of the interferometer, is not absorbed, and clicks detector D0, which reveals the object](docs/images/pygame-lab.gif)

With the lower arm empty, interference keeps detector `D0` dark. An absorber in
that arm destroys the interference, so a `D0` click reveals the object even
though the photon was not absorbed. This is the Elitzur–Vaidman experiment.

## Results

### One photon finds the object 25% of the time

With balanced beam splitters, half of the photons are absorbed, a quarter reveal
the object at `D0`, and a quarter are inconclusive. Changing the first beam
splitter trades success against the risk of absorption.

![Left: outcome probabilities against R1. Right: efficiency rising toward 50 percent](results/figures/ev_reflectivity_tradeoff.png)

| R1 | R2 | Found, not absorbed | Absorbed | Inconclusive | Efficiency | Photons needed |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.90 | 9% | 90% | 1% | 9.1% | 1.01 |
| 0.50 | 0.50 | 25% | 50% | 25% | 33.3% | 1.33 |
| 0.90 | 0.10 | 9% | 10% | 81% | 47.4% | 5.26 |
| 0.99 | 0.01 | 0.99% | 1% | 98.01% | 49.7% | 50.25 |

*Efficiency* is the chance of finding the object without absorption when photons
are sent until one is conclusive. It approaches 50% only as the number of photons
diverges. The quantum Zeno scheme below gets past that limit.

### A phase error turns proof into evidence

If the interferometer drifts by a phase φ, `D0` also clicks when the arm is empty.
With R2 = 1 − R1, one click then multiplies the odds that an object is there by
1 / (4 sin²(φ/2)), whatever R1 is. At φ = π/3 that factor is 1 and a click carries
no information. Detuning R2 recovers less than a factor of two.

![Left: D0 click rates with and without the object. Right: confidence after a click for three priors](results/figures/ev_phase_error.png)

### With real equipment, the best setting in theory is worthless

Lossy optics and detectors that miss photons lower the 50% limit. Dark counts do
something worse: they erase the meaning of a click exactly where the efficiency is
highest.

![Left: efficiency limits for three detection efficiencies. Right: evidence per click falling toward 1 as R1 approaches 1](results/figures/noise_reflectivity.png)

Efficiency alone hides this. Across the whole range below it stays near 25%, while
the evidence from one click falls by a factor of 100.

![Left: a flat efficiency map. Right: evidence falling with lost visibility and dark counts](results/figures/noise_evidence_map.png)

For an illustrative apparatus (1% lost visibility, 5% loss per arm, 70% detector
efficiency, one dark count per 10,000 windows) and balanced beam splitters, a
click multiplies the odds by 49.5. An object with a 1% prior is then only 33%
likely to be there. Unequal loss can be tuned away with R2; lost visibility cannot.
Derivations are in the [Phase 3 notes](docs/phase-3-realistic-noise-design.md).

### Many weak looks beat the 50% limit

Replace the two beam splitters by N weak ones. With an empty arm their small turns
add up and move the photon to the other arm. An object in that arm interrupts every
turn, so the photon stays where it started: the quantum Zeno effect. Without
imperfections, the chance of finding the object unharmed approaches 100%.

![Left: the photon leaves its arm when the other is empty and stays when an object is there. Right: ideal efficiency rising from 33 to 100 percent](results/figures/zeno_principle.png)

Every pass also loses photons, so there is a best number of passes: about 1.59
divided by the loss per pass. With 1% loss that is 159 beam splitters and 96.3%
efficiency.

![Left: efficiency against N for four losses, each with a peak. Right: the best N follows 1.59 over loss](results/figures/zeno_loss.png)

### But the interferometer can mistake itself for an object

Lost visibility disturbs the photon just as an object would, so an empty arm starts
to click `D0` as well. More passes make this worse.

![Left: false alarms growing with N. Right: evidence per click peaking near N = 3 and then fading](results/figures/zeno_evidence.png)

For the illustrative apparatus above, with its optical noise in every pass, going
from 2 to 5 beam splitters doubles the efficiency from 25% to 53% at almost no cost
in evidence. At N = 32 the efficiency reaches 78%, but a click multiplies the odds
only by 12.4 instead of 49.5. Details are in the
[Phase 4 notes](docs/phase-4-quantum-zeno-design.md).

### The empty interferometer

![Complementary D0 and D1 fringes against phase](results/figures/mzi_phase_scan.png)

## Install

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[test]"
```

## Use

**Desktop laboratory** (Pygame): place or remove the object, tune the optics,
animate single photons, and run up to 1,000,000 at once.

```bash
quantum-mzi-pygame
```

**Browser laboratory** (Streamlit), including imperfect equipment and the Zeno scheme:

```bash
streamlit run app.py
```

**Python:**

```python
from quantum_counterfactuality import (
    assess_interaction_free_measurement,
    simulate_elitzur_vaidman,
)

simulate_elitzur_vaidman().outcome_probabilities
# D0: 0.25, D1: 0.25, ABSORBED: 0.5

assess_interaction_free_measurement(phase=0.1).posterior_object_probability
# 0.990: one D0 click, starting from a 50% prior
```

```python
from quantum_counterfactuality import NoiseModel, assess_noisy_measurement

noise = NoiseModel(dephasing=0.01, detector_efficiency=0.7)
assess_noisy_measurement(noise=noise).likelihood_ratio
# 50.0: how much one D0 click multiplies the odds
```

```python
from quantum_counterfactuality import find_best_beam_splitters

noise = NoiseModel(upper_loss=0.01, lower_loss=0.01)
find_best_beam_splitters(noise=noise, minimum_likelihood_ratio=10).beam_splitters
# 159
```

**Reproduce the figures and tables, and run the tests:**

```bash
python3 scripts/run_phase_1_analysis.py
python3 scripts/run_phase_2_analysis.py
python3 scripts/run_phase_3_analysis.py
python3 scripts/run_phase_4_analysis.py
python3 -m pytest -q
```

## Model and conventions

The photon lives in a two-path space with $`|u\rangle=(1,0)^T`$ (upper, `D0`) and
$`|l\rangle=(0,1)^T`$ (lower, `D1`). It enters in $`|u\rangle`$.

```math
B(R)=\begin{pmatrix}\sqrt{R}&i\sqrt{1-R}\\ i\sqrt{1-R}&\sqrt{R}\end{pmatrix},
\qquad
P(\phi)=\begin{pmatrix}1&0\\ 0&e^{i\phi}\end{pmatrix}
```

$`R`$ is a probability reflectivity and $`\phi`$ is in radians. With the arm empty,

```math
|\psi_{\mathrm{out}}\rangle=B(R_2)\,P(\phi)\,B(R_1)\,|u\rangle,
```

so for $`R_1=R_2=1/2`$, $`P(D_0)=\sin^2(\phi/2)`$ and $`P(D_1)=\cos^2(\phi/2)`$: `D0`
is the dark port and `D1` the bright port at $`\phi=0`$. The object is a perfect
absorber between $`P(\phi)`$ and $`B(R_2)`$, which projects a surviving photon onto
$`|u\rangle`$.

Imperfections act on a four-level density matrix (two arms, lost, absorbed), in the
order phase, dephasing, object, arm loss, second beam splitter, detectors.

## Structure

```text
src/quantum_counterfactuality/
├── core/            States, operators, density matrices, channels, validation
├── experiments/     Deterministic single-pass and Zeno interferometers
├── analysis/        Efficiency, false alarms, evidence, optimal settings
├── simulation/      Seeded sampling and convergence statistics
└── visualization/   Matplotlib and Pygame, drawing precomputed results only
```

Results are immutable. The interfaces never compute quantum states or
probabilities themselves, and tests enforce that boundary.

Design notes: [Phase 1](docs/phase-1-mach-zehnder-design.md) ·
[Phase 1.5](docs/phase-1.5-pygame-visualization-design.md) ·
[Phase 2](docs/phase-2-elitzur-vaidman-design.md) ·
[Phase 3](docs/phase-3-realistic-noise-design.md) ·
[Phase 4](docs/phase-4-quantum-zeno-design.md)

## Roadmap

- [x] Phase 1: ideal single-photon Mach–Zehnder interferometer
- [x] Phase 1.5: interactive Pygame laboratory
- [x] Phase 2: ideal Elitzur–Vaidman interaction-free measurement
- [x] Phase 3: loss, dephasing, detector efficiency, dark counts, and faint objects
- [x] Phase 4: quantum Zeno interrogation and its optimal number of passes
- [ ] Phase 5: when does the Zeno scheme beat Elitzur–Vaidman under real imperfections?

Still idealized: exactly one photon per window, noise statistics that do not drift,
and an object that announces every absorption.

AI tools assist with coding, testing, and documentation.
