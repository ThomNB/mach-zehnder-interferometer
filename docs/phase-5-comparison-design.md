# Phase 5 Design: Which Scheme Is Gentlest at Equal Certainty?

## 1. Question

Does quantum Zeno interrogation always beat a single-pass interferometer once the
equipment is imperfect, and does either beat simply shining light at the object?

Phases 3 and 4 showed why this has no quick answer. A scheme can look gentle because
its clicks mean little, and a convincing one can hurt the object. Phase 5 puts both
on one scale: **how many photons does the object absorb until the verdict is certain
enough?**

## 2. A fair contest

| Scheme | What it may optimize |
|---|---|
| Direct light | How often the photon crosses the object before it is detected |
| Single-pass interferometer | Both beam splitters, independently |
| Quantum Zeno | The number of beam splitters (three or more) and the turning angle |

- All schemes use the same optics, with the same loss and dephasing in every pass,
  and the same detectors.
- Each scheme gets its own best settings for every combination of equipment and
  object.
- Direct light may cross the object many times. Allowing it only one crossing while
  the Zeno scheme makes hundreds would favor the quantum scheme for faint objects.
- **The object does not announce an absorption.** An absorbed photon just fails to
  arrive, and the detector records have to show it. Phases 2 to 4 assumed an object
  that announces it, like a bomb, so their efficiencies are not directly comparable.

## 3. The yardstick

Let $`P_1`$ and $`P_0`$ be the probabilities of the records `D0`, `D1`, both, and none with
and without the object. The average evidence per photon is the Kullback–Leibler
divergence $`D=\sum P_1\ln(P_1/P_0)`$. The **dose per decade** is

```math
\text{dose per decade}=\frac{P(\mathrm{absorbed})\,\ln 10}{D},
```

the photons absorbed for each factor of ten in certainty.

This is a limit, not a convention. By Wald's inequality any test whose false alarms
and misses both stay below $`\varepsilon`$ absorbs on average at least

```math
\text{dose per decade}\times(1-2\varepsilon)\log_{10}\frac{1-\varepsilon}{\varepsilon}.
```

Evidence from different photons adds up, so switching between settings cannot beat
the best single setting either. The limit covers the settings searched here, not
every conceivable quantum strategy.

`run_sequential_test` simulates the test that comes closest: Wald's sequential
probability ratio test, which stops as soon as the evidence suffices.

## 4. Results

### 4.1 The illustrative apparatus

Perfect absorber, 1% visibility and 5% light lost per pass, 70% detector efficiency,
$`10^{-4}`$ dark counts. Simulated until 99% certain:

| Scheme | Photons absorbed | Photons sent | Found unharmed |
|---|---:|---:|---:|
| Direct light | 5.00 | 5.0 | 0% |
| Single-pass interferometer | 2.93 | 29.4 | 17% |
| Quantum Zeno | 0.48 | 10.1 | 65% |

"Found unharmed" is the share of runs that reached the right verdict before the object
absorbed anything. Direct light sends the fewest photons.

### 4.2 Where the Zeno scheme wins

For a perfect absorber and these detectors, the Zeno scheme is the gentlest unless

- the optics lose more than about **40 to 55% of the light per pass**, where a single
  pass is better. The limit is 42% at 0.1% dephasing and 54% at 10%.
- each pass destroys more than about **40 to 70% of the fringe visibility**, where
  direct light is better. The limit is 69% at 0.1% loss and 40% at 30% loss. Without
  coherence there is no quantum advantage.

| Equipment | Direct | Single pass | Zeno |
|---|---:|---:|---:|
| Illustrative | 2.107 | 1.105 | 0.222 |
| Ten times better optics | 1.933 | 0.688 | 0.022 |
| 10% dephasing, 20% loss | 2.808 | 2.417 | 1.323 |
| 50% dephasing, 50% loss | 5.356 | 5.351 | 7.252 |
| 95% detector efficiency | 0.990 | 0.724 | 0.163 |
| 30% detector efficiency | 6.881 | 2.690 | 0.519 |
| 100 times more dark counts | 2.213 | 1.339 | 0.259 |

Values are photons absorbed per decade.

### 4.3 Semi-transparent objects

What counts is how much more the object absorbs than the optics lose. Results for 5%,
0.5% and 0.05% loss fall on one curve until the object is nearly opaque:

| Object absorption ÷ loss per pass | Zeno gentler than direct light by |
|---:|---:|
| 0.5 | 1.1 |
| 2 | 1.25 |
| 20 (loss 0.5%) | 3.4 |

An object that absorbs no more than the optics is hardly worth a quantum scheme. The
small gain also costs many more photons. A single pass is worse than repeated direct
light for all but nearly opaque objects.

### 4.4 The turning angle

Phase 4 kept the ideal angle $`\pi/(2N)`$. With noise, turning less is better: the
photon then enters the object's arm more rarely, and the loss of interference costs
less. The best angle is 0.9 of the ideal one for the illustrative apparatus, where it
saves 8% of the dose. With 10% dephasing and 20% loss it is 0.6 and saves about a
fifth.

## 5. Answer

No, the Zeno scheme does not always win. But for an opaque object it wins over a wide
range of equipment, by about a factor of ten with 5% loss per pass and ninety with
0.5%. It needs optics that are clearly more transparent than the object, and
interference that survives most of a pass.

## 6. Verification

- The grid evaluation equals the single-setting engines of Phases 3 and 4.
- Direct light matches a closed form, including repeated crossings.
- Simulated experiments never beat the limit and come within 10% of it at an error
  of $`10^{-9}`$. Their error rates stay within Wald's guarantee with and without the
  object.
- Mean absorbed photons equal the absorption probability times mean photons sent, as
  Wald's identity demands.
- Two hundred random single-pass settings and every $`N`$ from 3 to 79 fail to beat the
  optima found by the grid search.

## 7. Limits of the study

- One photon at a time, noise statistics that do not drift, and known equipment.
- Only identical beam splitters in the Zeno scheme, and one kind of record at the end.
- The settings come from grids. The dose changes little around each optimum.

`scripts/run_phase_5_analysis.py` writes `results/figures/compare_*.png` and
`results/data/compare_*`.

## 8. Reference

A. Wald, "Sequential tests of statistical hypotheses," *Annals of Mathematical
Statistics* 16, 117 (1945).
