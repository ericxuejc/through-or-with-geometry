# Step 96: per-seed breakdown of the main controlled comparisons (post hoc, report-only)

Seed s of A minus seed s of B; QA on the 669 debiased direction questions (each configuration's answer pathway), facing within 45 deg of the 300 human labels (facing_labels_annotator_ddad3207171f.json); B* = 'best given the target's bearing (8 bins)' (59.0%). The mean of the two seeds equals the Table 2 point estimate; no threshold or decision.

| block | comparison | metric | seed 0 | seed 1 | mean | Table 2 | same sign in both seeds |
|---|---|---|---|---|---|---|---|
| Geometry in training and inference | Aux - Direct | QA | +7.5 | -0.6 | +3.4 | +3.4 | no |
| Geometry in training and inference | Aux + exact - Aux | QA | -0.4 | +5.8 | +2.7 | +2.7 | no |
| Geometry in training and inference | PTF - (Aux + exact) | QA | +3.0 | -5.4 | -1.2 | -1.2 | no |
| Geometry in training and inference | PTF - Aux | QA | +2.5 | +0.4 | +1.5 | +1.5 | yes |
| Facing recovery | PTF 0% - bearing-only prior, 4B | facing | +22.3 | +22.0 | +22.2 | +22.2 | yes |
| Facing recovery | PTF 0% - bearing-only prior, 2B | facing | +0.3 | +2.0 | +1.2 | +1.2 | yes |
| Facing recovery | PTF 0% - MLP 0%, 4B | facing | +33.3 | +55.7 | +44.5 | +44.5 | yes |
| Facing recovery | PTF 0% - MLP 0%, 2B | facing | +34.7 | +27.7 | +31.2 | +31.2 | yes |
| Derived facing targets | PSD-Aux - PTF 0% | QA | +5.1 | +8.2 | +6.7 | +6.7 | yes |
| Derived facing targets | PSD-Aux - PTF 0% | facing | +3.7 | +4.3 | +4.0 | +4.0 | yes |
| Derived facing targets | PSD-PTF - PTF 0% | QA | +4.0 | +10.6 | +7.3 | +7.3 | yes |
| Derived facing targets | PSD-PTF - PTF 0% | facing | +6.7 | +5.7 | +6.2 | +6.2 | yes |

Per-seed accuracies (%):

- QA Direct: 57.5 / 64.0
- QA Aux: 65.0 / 63.4
- QA Aux + exact: 64.6 / 69.2
- QA PTF: 67.6 / 63.8
- QA PTF 0%: 59.8 / 57.1
- QA PSD-Aux: 64.9 / 65.3
- QA PSD-PTF: 63.8 / 67.7
- facing Aux: 85.3 / 88.7
- facing PTF: 89.7 / 89.7
- facing MLP 0%: 48.0 / 25.3
- facing PTF 0%: 81.3 / 81.0
- facing PSD-Aux: 85.0 / 85.3
- facing PSD-PTF: 88.0 / 86.7
- facing 2B PTF 0%: 59.3 / 61.0
- facing 2B MLP 0%: 24.7 / 33.3

Two seeds provide an insufficient basis for reliably estimating training-seed variability; this table only shows whether each difference has the same sign in both tested seeds.
