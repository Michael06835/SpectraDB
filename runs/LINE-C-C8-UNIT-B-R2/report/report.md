# Line C · Validation report supplement

Exploratory / provisional. No family-wise error control. No Test evaluation.

T1: 180 conditions, 360 seed-summary rows. T2–T5: 60 historical formal contrasts, B=2000.
T6: 2610 per-label points, 5220 per-label absolute F1 intervals, paired F1 intervals in the F1 supplement; 20 historical paired AP groups. Absolute AP intervals not computed.
T7: corrected 42 C2 train diagnostics and gaps. T8: 144 trainable-model parameter rows. T9/T10: Validation-only mechanism evidence. S1: point sensitivity.

## Hypotheses

### Shared14
HC1: PROVISIONAL_SUPPORTED; HC3: NO_OBSERVED_ADVANTAGE; HC4: PARTIAL_EVIDENCE; HC5: DESCRIPTIVE; HC6: NOT_APPLICABLE.
- HC2 mlp3-mlp2: +0.003144, 95% CI [+0.000889, +0.005536], 1963/2000
- HC2 linear3-linear2: +0.003665, 95% CI [+0.000888, +0.009318], 1963/2000
- HC2 avg3-avg2: -0.002618, 95% CI [-0.008207, -0.000969], 1963/2000
- C6_AUX aux01-aux0: -0.000051, 95% CI [-0.001310, +0.001072], 1963/2000
- C6_AUX aux03-aux0: +0.000207, 95% CI [-0.011547, +0.001654], 1963/2000
- C6_AUX aux10-aux0: +0.000254, 95% CI [-0.005825, +0.002112], 1963/2000
- C6_AUX auxchem03-auxchem0: +0.000957, 95% CI [-0.006757, +0.003076], 1963/2000

### UVSPEC15
HC1: PROVISIONAL_SUPPORTED; HC3: NO_OBSERVED_ADVANTAGE; HC4: PARTIAL_EVIDENCE; HC5: DESCRIPTIVE; HC6: NOT_APPLICABLE.
- HC2 mlp3-mlp2: +0.003724, 95% CI [+0.002089, +0.005708], 2000/2000
- HC2 linear3-linear2: +0.004545, 95% CI [+0.002121, +0.006912], 2000/2000
- HC2 avg3-avg2: -0.006739, 95% CI [-0.010543, -0.001683], 2000/2000
- C6_AUX aux01-aux0: +0.000958, 95% CI [+0.000142, +0.001846], 2000/2000
- C6_AUX aux03-aux0: +0.000857, 95% CI [-0.000157, +0.001825], 2000/2000
- C6_AUX aux10-aux0: +0.000520, 95% CI [-0.000601, +0.001551], 2000/2000
- C6_AUX auxchem03-auxchem0: -0.001657, 95% CI [-0.004668, +0.001033], 2000/2000

## Boundaries
Gate weights do not establish causal chemical contributions. The primary research model and preselected performance candidates remain distinct. Test is NOT EXECUTED.
See report_scope.json for outstanding coverage.