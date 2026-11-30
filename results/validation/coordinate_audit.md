# Step 102: coordinate-consistency audit (post hoc; protocol in the script header)

Questions: 551 (one per image and person); |alpha| median 3.9 deg, 90th percentile 14.1, max 38.4

Tool accuracy (JointBDOE facing, Depth Pro bearing, balanced options, human gold): uncorrected 71.3%, corrected (phi + alpha) 73.7%, wrong sign (phi - alpha) 67.7%
C1 (primary) corrected - uncorrected: +2.4 points (95% CI +0.7 to +4.2, n 551) -> RAY-RELATIVE SUPPORTED

| |alpha| tercile | n | uncorrected | corrected | difference [95% CI] |
|---|---|---|---|---|
| low (0.0-1.9 deg) | 183 | 65.6 | 65.0 | -0.5 [-1.6, +0.0] |
| middle (2.0-6.6 deg) | 184 | 74.5 | 75.0 | +0.5 [-1.1, +2.7] |
| high (6.6-38.4 deg) | 184 | 73.9 | 81.0 | +7.1 [+2.7, +11.4] |

JointBDOE vs the 300 human facing labels: within 45 deg 97.0% uncorrected, 97.0% corrected; within 22.5 deg 71.0% / 74.0%

Models, exact composition of their own factor heads, p_phi shifted by alpha at inference (seeds 0 / 1 averaged per question; 551 questions):

| model | uncorrected (%) | corrected (%) | difference [95% CI] |
|---|---|---|---|
| PTF 0% | 60.3 | 61.3 | +1.0 [-0.5, +2.5] (n 551) |
| PSD-PTF | 68.0 | 69.1 | +1.1 [-0.5, +2.7] (n 551) |
| PSD-Aux | 66.2 | 67.8 | +1.5 [+0.2, +3.0] (n 551) |
| MLP 0% | 22.1 | 23.3 | +1.3 [+0.2, +2.4] (n 551) |
| PTF (teacher labels) | 68.2 | 69.4 | +1.2 [-0.3, +2.7] (n 551) |
| Aux (teacher labels) | 69.2 | 70.1 | +0.8 [-0.6, +2.3] (n 551) |
| 2B PTF 0% | 53.2 | 54.6 | +1.5 [+0.2, +2.8] (n 551) |
| 2B MLP 0% | 19.5 | 18.8 | -0.7 [-1.8, +0.4] (n 551) |
