# Phase 3 Design: Interaction-Free Measurement with Imperfect Equipment

## 1. Question and scope

Phase 2 showed that a photon can reveal an object it did not touch. How much of
that survives lossy optics, blurred interference, and detectors that miss photons
or click by themselves?

Phase 3 adds a density-matrix engine, five imperfections, a semi-transparent
object, and a measure of how much one click is worth. The quantum Zeno scheme
stays in Phase 4. The Pygame laboratory still shows the ideal experiment: it
animates pure-state amplitudes, which a mixed state does not have. The Streamlit
app has a page for the imperfect one.

## 2. State space

Loss removes the photon from both arms, so two levels cannot conserve
probability. The density matrix has four:

| Level | Meaning |
|---|---|
| `upper`, `lower` | The photon is in an arm, or in an output port after BS2 |
| `lost` | It left through the optics |
| `absorbed` | The object took it |

One vacuum level would be enough for the photon alone. Two are needed because a
lost photon and an absorbed one leave the *object* in different states, and that
difference is the point of the experiment.

Every step is a channel $`\rho'=\sum_kK_k\rho K_k^\dagger`$. `apply_channel` rejects
operators that do not satisfy $`\sum_kK_k^\dagger K_k=I`$, so probability cannot leak.

## 3. Order of events

```text
BS1 → phase → dephasing → object → arm loss → BS2 → detectors
```

| Step | Parameter | Effect |
|---|---|---|
| Dephasing | $`\gamma`$ | Arm coherence is multiplied by $`1-\gamma`$ |
| Object | absorption $`A`$ | The lower arm is absorbed with probability $`A`$ |
| Arm loss | $`a_u,a_l`$ | Each arm loses its photon with this probability |
| Detectors | efficiency $`\eta_d`$ | A photon that arrives is registered with probability $`\eta_d`$ |
| Detectors | dark counts $`d`$ | Each detector clicks by itself with probability $`d`$ per photon window |

Dephasing by $`\gamma`$ gives a balanced interferometer the fringe visibility
$`V=1-\gamma`$. It is equivalent to Gaussian phase noise of width $`\sigma`$ with
$`1-\gamma=e^{-\sigma^2/2}`$.

Loss is placed **after** the object. Placed before it, a lossier lower arm would
shield the object and make the measurement look gentler than it is.

The object is assumed to announce an absorption, as a bomb does. Detector clicks
that coincide with an absorption are recorded as the absorption. The other
records are `D0` alone, `D1` alone, both, and none. Only `D0` alone counts as a
detection.

## 4. Two figures of merit

**Efficiency** is success / (success + absorption), as in Phase 2. It says how
gently the object is found.

**Likelihood ratio** is $`\Lambda=P(D_0\mid\mathrm{object})/P(D_0\mid\mathrm{empty})`$: the
factor by which one click multiplies the odds that an object is there. At
$`\Lambda=1`$ a click means nothing.

Efficiency alone is misleading. A detector that fires at random also "finds"
objects without absorption.

## 5. Results

With $`R_1=r`$, $`R_2=1-r`$, a perfect absorber, and equal arm loss $`a`$ unless stated
otherwise:

**Dephasing caps the evidence.**

```math
\Lambda=\frac{1}{2\gamma}
```

This does not depend on $`r`$. Moving $`R_2`$ off the calibrated line helps a little. For
an effective visibility $`V=(1-\gamma)\cos\phi>0`$, writing $`x`$ for the ratio of the lower to
the upper amplitude at `D0`,

```math
\Lambda(x)=\frac{1}{1+x^2-2Vx},\qquad
\Lambda_{\max}=\Lambda(V)=\frac{1}{1-V^2},\qquad
\frac{\Lambda_{\max}}{\Lambda(1)}=\frac{2}{1+V}<2.
```

**Missed photons lower the efficiency limit.** If a surviving photon is
registered with overall probability $`k=(1-a)\eta_d`$, then without dark counts

```math
\eta=\frac{kr}{1+kr}\longrightarrow\frac{k}{1+k}.
```

The 50% limit of Phase 2 becomes 41% at $`k=0.7`$.

**Dark counts close the high-efficiency corner.** The signal falls as $`r(1-r)`$ but
dark counts do not, so $`\Lambda\to1`$ as $`r\to1`$. The setting that is best in theory is
worthless in practice. A dark count matters only when the photon itself goes
unseen: an efficient `D1` would click as well, and the pair is discarded.

**Unequal loss can be tuned away; dephasing cannot.** Unequal loss unbalances the
amplitudes at `D0`, and this $`R_2`$ balances them again:

```math
R_2=\frac{(1-R_1)(1-a_l)}{(1-R_1)(1-a_l)+R_1(1-a_u)}.
```

**Faint objects cannot be found gently.** With $`t=\sqrt{1-A}`$ and no other
imperfection,

```math
\eta=\frac{r(1-t)}{r(1-t)+1+t}\approx\frac{rA}{4}\quad\text{for small }A.
```

## 6. Verification

- With perfect equipment the engine reproduces the Phase 1 and Phase 2 engines.
- 1,000 random settings of all eight parameters match closed forms written
  independently in the tests.
- An independent simulation follows a million photons one at a time with random
  phases, quantum jumps, and noisy clicks. It uses amplitudes only and shares no evolution
  code with the density-matrix engine. All five outcomes agree within five standard
  errors for an empty arm, a semi-transparent object, and a perfect absorber.
- The dephasing channel equals a numerical average over Gaussian phases.

**Precision.** Amplitudes cancel to about $`10^{-16}`$ and their squares to $`10^{-32}`$, but
density-matrix probabilities cancel only to about $`10^{-16}`$. Values below
`DENSITY_ROUNDOFF` (about `4e-15`) are reported as zero here. The pure-state engine
remains the tool for smaller leaks.

## 7. Reproducibility

`scripts/run_phase_3_analysis.py` writes `results/figures/noise_*.png` and
`results/data/noise_*`. The apparatus in it (1% dephasing, 5% loss per arm, 70%
detector efficiency, $`10^{-4}`$ dark counts per window) is an illustration, not a
description of a particular experiment.
