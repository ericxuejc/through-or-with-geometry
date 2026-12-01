# Step 106: MLP 0% and PTF 100% on google/gemma-3-4b-it (round 39)

F1 (primary) facing vs human (300), PTF 0% - MLP 0%: +43.2 points (95% CI +37.2 to +49.2, n 300) -> HIGHER
F2 facing vs human (300), PTF 100% - PTF 0%: +10.7 points (95% CI +7.0 to +14.5, n 300) -> HIGHER

Report-only:
- PSD-PTF - PTF 100%: QA -1.6 points (95% CI -4.2 to +0.9, n 669); facing vs human -3.5 points (95% CI -6.3 to -0.7, n 300)
- PTF 0% - MLP 0%, QA: +1.4 points (95% CI -0.9 to +3.7, n 669)
- MLP 0% - B* ('best given the target's bearing (8 bins)', 59.0%), facing: -35.5 points (95% CI -42.5 to -28.2, n 300)

| run | QA (%) | facing vs human (%) |
|---|---|---|
| ptf0 | 50.4 | 66.7 |
| mlp0 | 49.0 | 23.5 |
| ptf100 | 55.5 | 77.3 |
| psdptf | 53.8 | 73.8 |
