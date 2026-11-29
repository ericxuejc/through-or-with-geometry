# Step 99: two additional facing annotators

- E: labelled 450 of 450; certain 450; can't tell 0
- A (-): labelled 450 of 450; certain 450; can't tell 0; wrong-box flags 0
- B (-): labelled 450 of 450; certain 450; can't tell 0; wrong-box flags 0

| pair | n (both certain) | same direction (%) | within 45 deg (%) | Cohen's kappa |
|---|---|---|---|---|
| E-A | 450 | 78.2 | 99.6 | 0.73 |
| E-B | 450 | 83.3 | 99.8 | 0.79 |
| A-B | 450 | 78.2 | 99.3 | 0.73 |

Fleiss' kappa (all three certain, n 450): 0.75
- A blind repeats: 20 certain pairs, same direction 100.0%, within 45 100.0%, kappa 1.00
- B blind repeats: 20 certain pairs, same direction 95.0%, within 45 100.0%, kappa 0.93

Majority labels: 449 of 450 persons

M1 (primary) PSD-PTF - PTF 0% against the majority labels: +6.1 points (95% CI +3.6 to +8.8, n 449) -> HOLDS

| comparison | vs M (n 449) | vs E (n 450) | vs A (n 450) | vs B (n 450) |
|---|---|---|---|---|
| PSD-PTF - PTF 0% | +6.1 [3.6, 8.8] | +6.0 [3.3, 8.7] | +5.2 [2.7, 7.8] | +7.1 [4.3, 10.0] |
| PSD-Aux - PTF 0% | +4.8 [2.3, 7.2] | +4.9 [2.3, 7.4] | +2.9 [0.7, 5.2] | +6.1 [3.6, 8.7] |
| PTF 0% - B* | +21.0 [17.0, 25.1] | +22.1 [18.2, 26.0] | +18.3 [14.4, 22.2] | +21.7 [17.7, 25.7] |
| 2B PTF 0% - B* | +0.9 [-2.6, 4.3] | +1.7 [-1.7, 5.1] | -0.7 [-4.2, 2.9] | +0.6 [-2.8, 3.9] |
| PTF 0% - MLP 0% | +45.4 [41.4, 49.6] | +45.0 [40.9, 49.1] | +47.9 [44.0, 51.7] | +43.4 [39.1, 47.6] |
| 2B PTF 0% - 2B MLP 0% | +33.6 [26.9, 40.3] | +32.7 [26.0, 39.2] | +37.0 [30.7, 43.2] | +29.7 [22.9, 36.4] |

| reference | vs M | vs E | vs A | vs B |
|---|---|---|---|---|
| PTF 0% | 82.5 | 82.1 | 84.3 | 79.7 |
| PSD-PTF | 88.6 | 88.1 | 89.6 | 86.8 |
| PSD-Aux | 87.3 | 87.0 | 87.2 | 85.8 |
| MLP 0% | 37.1 | 37.1 | 36.4 | 36.2 |
| PTF (teacher labels) | 91.1 | 90.7 | 90.9 | 89.8 |
| Aux (teacher labels) | 88.9 | 88.8 | 89.0 | 87.6 |
| 2B PTF 0% | 62.4 | 61.7 | 65.3 | 58.6 |
| 2B MLP 0% | 28.7 | 29.0 | 28.3 | 28.9 |
| JointBDOE | 97.6 | 97.3 | 97.8 | 95.6 |
| B* | 61.5 | 60.0 | 66.0 | 58.0 |
