# Phase 4 Design: Quantum Zeno Interrogation

## 1. Question and scope

One pass through an interferometer finds an object without absorption at most half
the time. Can many weak looks do better, and how many are best once the equipment
is imperfect?

Phase 4 replaces the two beam splitters by $`N`$ weak ones, reuses the density-matrix
engine and noise model of Phase 3, and searches for the best $`N`$. It keeps the
turning angle at its ideal value. [Phase 5](phase-5-comparison-design.md) shows that
turning less is better with noise, and compares all schemes at equal certainty. The
Pygame laboratory still shows a single pass.

## 2. Scheme

```text
BS → [phase → dephasing → object → arm loss → BS]  repeated N − 1 times → detectors
```

Every beam splitter has $`R=\cos^2\theta`$ with $`\theta=\pi/(2N)`$.

- **Empty arm.** The rotations add up to $`\pi/2`$. The photon ends in the lower arm and
  clicks `D1`.
- **Object in the lower arm.** Every pass asks "is the photon here?". The answer is
  almost always no, which resets the photon to the upper arm. It ends at `D0`.

This is the quantum Zeno effect: frequent observation stops the evolution. As in
earlier phases, a `D0` click is the sign of an object.

$`N=2`$ is exactly the balanced interferometer of Phases 2 and 3. A test checks this
for random noise. The noise values of the optics apply to **each** pass; detector
efficiency and dark counts apply once, at the end.

## 3. Ideal results

With $`C=\cos^2\theta`$ and a perfect absorber:

```math
P(D_0)=C^N,\qquad P(D_1)=C^{N-1}(1-C),\qquad P(\mathrm{absorbed})=1-C^{N-1}.
```

For large $`N`$ the efficiency approaches $`1-\pi^2/(4N)`$. It passes the single-pass limit
of 50% at $`N=4`$.

**Faint objects.** Phase 3 found that one pass cannot find a semi-transparent object
gently. Many passes can: an object that absorbs 10% per pass is found with 91%
efficiency at $`N=1000`$. This agrees with Mitchison and Massar, who proved that a
fully transparent object can always be told from a partly transparent one with
vanishing absorption. Phase 5 adds the fair comparison: direct light may also cross a
faint object many times, which narrows the gap when the optics are lossy.

## 4. Loss creates an optimal number of passes

Let both arms lose a photon with probability $`a`$ per pass, and let $`s=C(1-a)`$. Then

```math
P(D_0)=\eta_d\,C\,s^{N-1},\qquad
P(\mathrm{absorbed})=(1-C)\,\frac{1-s^{N-1}}{1-s}.
```

For small $`a`$ and $`x=aN`$, the ratio of the two approaches

```math
\frac{4\eta_d}{\pi^2a}\,\frac{x^2}{e^x-1},
```

which peaks at $`x=1.594`$. Hence

```math
N^*\approx\frac{1.59}{a},\qquad
\eta^*\approx\frac{1}{1+a/(0.2625\,\eta_d)}.
```

| Loss per pass | Best $`N`$ | Efficiency there | Photons until conclusive |
|---:|---:|---:|---:|
| 0.1% | 1593 | 99.6% | 4.9 |
| 1% | 159 | 96.3% | 4.8 |
| 5% | 32 | 83.5% | 4.4 |

The optimum does not depend on the detector efficiency. Equal loss alone never makes
an empty arm click `D0`.

## 5. The interferometer can mistake itself for an object

Anything that disturbs the build-up acts like an object. With an empty arm:

| Disturbance | Chance of a false `D0` click |
|---|---|
| Dephasing $`\gamma`$ per pass, $`N\gamma\ll1`$ | $`N\gamma/4`$ |
| Dephasing, $`N\to\infty`$ | tends to 1 |
| Phase error $`\phi`$ per pass, $`N\phi\ll1`$ | $`(N\phi/\pi)^2`$ for large $`N`$ |
| 1% loss in the lower arm only | 2% at $`N=100`$, 43% at $`N=1000`$ |

Dephasing is itself a weak observation, so it produces a Zeno effect with nothing in
the arm. The likelihood ratio of a click peaks at $`N=3`$ for small $`\gamma`$ and then
falls roughly as $`4/(N\gamma)`$. The phase must stay stable to well below $`\pi/N`$.

## 6. Why the search needs an evidence requirement

With dark counts, efficiency alone has a second, useless maximum. After enough lossy
passes no photon is left. `D0` then shows only dark counts, which never touch the
object, so the "efficiency" climbs to 100% while one click multiplies the odds by 1.

`find_best_beam_splitters` therefore requires a `minimum_likelihood_ratio` and has no
default for it. A test keeps this trap documented.

For the Phase 3 apparatus with its optical noise in every pass (1% dephasing, 5% loss
per arm, 70% detector efficiency, $`10^{-4}`$ dark counts):

| $`N`$ | Efficiency | Odds multiplier per click |
|---:|---:|---:|
| 2 | 25.0% | 49.5 |
| 3 | 38.4% | 56.0 |
| 5 | 52.8% | 48.5 |
| 10 | 67.5% | 31.7 |
| 20 | 76.1% | 18.4 |
| 32 | 78.0% | 12.4 |
| 200 | 9.2% | 1.2 |

Going from two to five beam splitters doubles the efficiency at almost no cost in
evidence. Beyond that, gentleness is bought with certainty.

## 7. Verification

- $`N=2`$ reproduces the Phase 3 engine for 200 random settings of all parameters.
- Ideal and lossy outcomes match the closed forms above.
- The engine multiplies channel matrices and takes a matrix power. Applying every
  channel in turn gives the same state.
- An independent photon-by-photon simulation with random phases, quantum jumps and
  noisy clicks agrees within five standard errors for all outcomes at $`N=8`$.
- The optimum search agrees with checking every $`N`$ up to 400.

Roundoff accumulates over the passes, so the tolerance and the smallest resolvable
probability scale with $`N`$ (about `4e-15` per beam splitter).

## 8. Reproducibility

`scripts/run_phase_4_analysis.py` writes `results/figures/zeno_*.png` and
`results/data/zeno_*`. The apparatus is an illustration, not a description of a
particular experiment.

## 9. References

- P. G. Kwiat et al., "High-efficiency quantum interrogation measurements via the
  quantum Zeno effect," *Physical Review Letters* 83, 4725 (1999),
  [arXiv:quant-ph/9909083](https://arxiv.org/abs/quant-ph/9909083).
- G. Mitchison and S. Massar, "Absorption-free discrimination between
  semitransparent objects," *Physical Review A* 63, 032105 (2001),
  [arXiv:quant-ph/0003140](https://arxiv.org/abs/quant-ph/0003140).
