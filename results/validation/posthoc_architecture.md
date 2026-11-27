# Step 95: the bottleneck against a direct answer head (post hoc, report-only)

669 debiased P-Rel direction questions; per-question correctness averaged over seeds 0 / 1; paired bootstrap 95% CI over questions (10000 resamples). Written after all results were known: no threshold or decision.

| comparison | facing labels in training | delta QA (pp) | 95% CI |
|---|---|---|---|
| Aux + exact - Direct | teacher | +6.1 | [+3.3, +8.9] |
| PTF - Direct | teacher | +4.9 | [+1.9, +7.9] |
| PSD-PTF - Direct | none (inverse-derived target) | +5.0 | [+1.9, +8.0] |

Accuracies (%): Direct 60.8, Aux + exact 66.9, PTF 65.7, PSD-PTF 65.8
Direct is trained toward the teacher's relative angle, so it receives the teacher's facing implicitly.
