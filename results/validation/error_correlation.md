# Step 103: correlation of facing and bearing errors (post hoc, descriptive)

Persons: 300 human-labelled; bearing reference: Depth Pro (camera frame)

| model | n obs | circular corr [95% CI] | flips excluded | Pearson r (|e| <= 90) [95% CI] | SD e_phi | SD e_theta | SD (e_theta - e_phi) |
|---|---|---|---|---|---|---|---|
| PTF 0% | 600 | -0.01 [-0.10, +0.08] | 69 | +0.01 [-0.09, +0.10] | 40.2 | 30.9 | 50.6 |
| PSD-PTF | 600 | -0.04 [-0.14, +0.06] | 51 | -0.05 [-0.15, +0.05] | 32.6 | 32.9 | 47.5 |
| PSD-Aux | 600 | -0.04 [-0.13, +0.05] | 78 | -0.07 [-0.16, +0.02] | 30.1 | 30.3 | 44.1 |
| MLP 0% | 600 | +0.02 [-0.05, +0.09] | 208 | -0.07 [-0.15, +0.01] | 62.7 | 31.0 | 71.7 |
| PTF (teacher labels) | 600 | -0.04 [-0.14, +0.05] | 62 | -0.06 [-0.15, +0.04] | 28.6 | 33.1 | 44.9 |
| Aux (teacher labels) | 600 | +0.01 [-0.09, +0.10] | 80 | -0.01 [-0.11, +0.08] | 27.2 | 30.6 | 41.2 |
| 2B PTF 0% | 600 | +0.02 [-0.07, +0.11] | 116 | +0.03 [-0.06, +0.12] | 42.2 | 35.0 | 54.0 |
| 2B MLP 0% | 600 | -0.01 [-0.10, +0.08] | 242 | +0.01 [-0.09, +0.11] | 53.4 | 29.8 | 60.9 |

Reading: positive correlation means the two heads' errors partly cancel in theta - phi (SD of the difference below sqrt(SD_phi^2 + SD_theta^2)); negative means they compound.
