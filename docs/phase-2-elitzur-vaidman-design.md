# Phase 2 Design: Ideal Elitzur–Vaidman Interaction-Free Measurement

## 1. Question and scope

Can one photon reveal an absorbing object without being absorbed by it, how
often, and how far can a detector click be trusted?

Phase 2 places a perfect absorber in the lower arm of the Phase 1
interferometer. It adds the absorption measurement, the three-outcome
experiment, figures of merit, sampling, parameter scans, and both interfaces.

It does not model loss, partial absorption, detector efficiency, dark counts,
decoherence, density matrices, or repeated weak interrogation. Those belong to
Phases 3 and 4.

## 2. Physics

### 2.1 The absorber is a measurement

After BS1 and the phase shifter the photon is in $`|\psi\rangle=\alpha|u\rangle+\beta|l\rangle`$.
A perfect absorber in the lower arm has two outcomes:

```math
K_{\mathrm{survive}}=|u\rangle\langle u|,\qquad
K_{\mathrm{absorb}}=|\mathrm{abs}\rangle\langle l|,\qquad
K_{\mathrm{survive}}^\dagger K_{\mathrm{survive}}+K_{\mathrm{absorb}}^\dagger K_{\mathrm{absorb}}=I.
```

An absorbed photon never reaches BS2.

### 2.2 Branches and conditional states

The branch $`K_{\mathrm{survive}}|\psi\rangle`$ is **not** normalized. Its squared norm is
the survival probability.

| Evolve | Obtain |
|---|---|
| the unnormalized branch | probabilities per incident photon |
| the renormalized conditional state | probabilities given survival |

Normalizing and then forgetting the survival weight gives 50% + 50% + 50% =
150% at the balanced setting. The result record keeps both forms under
different names, and a test checks the factor between them.

If $`R_1=0`$ every photon is absorbed. No conditional state exists, so the field
is `None` rather than a zero vector.

### 2.3 Outcomes

For input $`|u\rangle`$, at every phase:

```math
P(\mathrm{absorbed})=1-R_1,\qquad P(D_0)=R_1R_2,\qquad P(D_1)=R_1(1-R_2).
```

The phase has no effect because the absorber removes the arm it acts on.

These formulas are test oracles. Production code evolves matrices only.

### 2.4 When a click is proof

With the arm empty and $`\phi=0`$, the $`D_0`$ amplitude is
$`\sqrt{R_1R_2}-\sqrt{(1-R_1)(1-R_2)}`$. It vanishes only for $`R_2=1-R_1`$. This is
the calibrated line; on it, a $`D_0`$ click excludes an empty arm.

## 3. Figures of merit

With $`R_1=r`$ on the calibrated line:

| Quantity | Value |
|---|---|
| Success per photon | $`r(1-r)`$, at most 1/4 at $`r=1/2`$ |
| Absorbed | $`1-r`$ |
| Inconclusive | $`r^2`$ |
| Efficiency $`\eta`$ | $`r/(1+r)`$, below 1/2 |
| Photons until conclusive | $`1/(1-r^2)`$ |

**What the efficiency means.** An inconclusive photon leaves the object intact,
so another can be sent. Repeating until a photon is conclusive finds the object
without absorption with probability exactly $`\eta`$.
`run_repeated_interrogation` simulates that protocol round by round, so it tests
this identity instead of assuming it.

**The trade-off.** Raising $`r`$ toward 1 raises $`\eta`$ toward 1/2, but the number of
photons diverges. At $`r=1`$ the photon never probes the object and $`\eta`$ is 0/0,
reported as undefined.

**How much a click is worth.** With a phase error $`\phi`$, both the signal and the
false-alarm rate scale with $`r(1-r)`$:

```math
\frac{P(D_0\mid\mathrm{object})}{P(D_0\mid\mathrm{empty})}
=\frac{r(1-r)}{4r(1-r)\sin^2(\phi/2)}=\frac{1}{4\sin^2(\phi/2)}.
```

On the calibrated line the evidence carried by a click therefore depends on the
phase error alone, whatever $`r`$ is. At $`\phi=\pi/3`$ the ratio is 1 and a click
says nothing.

> Correction (Phase 3): an earlier version said that no choice of beam splitter
> improves this. That holds only while $`R_2=1-R_1`$. Detuning $`R_2`$ raises the
> ratio to at most $`1/\sin^2\phi`$, a gain of $`2/(1+\cos\phi)`$: below two for
> $`|\phi|<\pi/2`$, and 1.33 at $`\phi=\pi/3`$. See section 5 of the
> [Phase 3 design](phase-3-realistic-noise-design.md).

## 4. Three separate thresholds

| Concept | Where | Default |
|---|---|---|
| Input and conservation tolerance | `DEFAULT_ATOL` | `1e-12` |
| Amplitude roundoff | `PROBABILITY_ROUNDOFF` | about `3e-30` |
| Accepted false-alarm rate | `false_positive_tolerance` | `0` |

The last one is an experimental decision, never a numerical one. At its default,
any leak forbids the claim that an object was certainly found.

## 5. Modules

| Module | Responsibility |
|---|---|
| `core/measurement.py` | Measurement operators, branch, conditional state |
| `experiments/elitzur_vaidman.py` | Deterministic object-present experiment |
| `analysis/interaction_free.py` | Compares object-present and empty-arm runs |
| `simulation/ev_trials.py` | Three-outcome sampling, repeated interrogation |
| `simulation/convergence.py` | Replicated error statistics |
| `visualization/ev_plots.py` | Figures from precomputed records |

There is no `bomb_present` flag in the Phase 1 engine. The empty-arm control is
`simulate_mach_zehnder` with the same optics, unchanged.

## 6. Interface rules

- The displayed state changes when the packet reaches the element that changes
  it. Drawing and timing share `PHASE_PLATE_FRACTION` and `OBJECT_FRACTION`.
- Both output ports stay visible until the click. The outcome is sampled when
  the animation starts, which is statistically equivalent, but nothing on screen
  reveals it early.
- After a click or absorption there is no photon state to show.
- The words "object found without absorption" appear only when the empty-arm
  $`D_0`$ probability is exactly zero.
- The phase slider snaps to exact quarter turns. It used to round to hundredths,
  so its right end was 6.28 rather than $`2\pi`$ and leaked $`2.5\times10^{-6}`$ into $`D_0`$.

## 7. Reproducibility

`scripts/run_phase_2_analysis.py` derives independent random streams from one
seed and records the seed, sample sizes, and library versions in
`results/data/ev_run_metadata.json`. A test recomputes every theory column of
the committed tables.

The convergence study repeats each batch size 1,000 times. A single batch can
land close to theory by luck; only the RMS error over many can be compared with
$`\sqrt{p(1-p)/N}`$.

Sampling checks the sampler and the protocol. It draws from probabilities the
model already computed, so it is not independent evidence for quantum mechanics.

## 8. Reference

A. C. Elitzur and L. Vaidman, "Quantum mechanical interaction-free
measurements," *Foundations of Physics* 23, 987 (1993),
[arXiv:hep-th/9305002](https://arxiv.org/abs/hep-th/9305002).
