# Step 82: a second backbone, Qwen3-VL-2B-Instruct

Human labels: facing_labels_annotator_ddad3207171f.json (300 persons); JointBDOE: 551 persons; QA: 669 questions

B* = 'best given the target's bearing (8 bins)': 59.0% within 45 of the human label
B1 (primary) facing vs human, ptf 0% - B*: 2B +1.2 points (95% CI -2.5 to +4.8, n 300) -> AMBIGUOUS | 4B +22.2 points (95% CI +17.7 to +26.8, n 300) -> SUPPORTED | NOT REPLICATED
B2 facing vs human, ptf 0% - mlp 0%: 2B +31.2 points (95% CI +22.7 to +39.5, n 300) -> SUPPORTED | 4B +44.5 points (95% CI +39.3 to +49.5, n 300) -> SUPPORTED | REPLICATES
B3 facing vs human, pfx 100% - ptf 100%: 2B +7.5 points (95% CI +4.5 to +10.7, n 300) -> SUPPORTED | 4B +7.2 points (95% CI +4.0 to +10.7, n 300) -> SUPPORTED | REPLICATES
B4 facing vs human, pfx 0% - ptf 0%: 2B +9.5 points (95% CI +5.5 to +13.5, n 300) -> SUPPORTED | 4B -0.7 points (95% CI -3.7 to +2.5, n 300) -> NOT SUPPORTED | NOT REPLICATED
B5 QA readout, ptf 0% - aux 0%: 2B -8.5 points (95% CI -11.3 to -5.8, n 669) -> NOT SUPPORTED | 4B -2.5 points (95% CI -4.7 to -0.2, n 669) -> NOT SUPPORTED | REPLICATES

Report-only:

| model | arm | facing labels | seeds | QA letters | QA readout | QA fused | facing vs JointBDOE | facing vs human | per seed (human) | bearing vs Depth Pro | facing argmax = 180, per seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2B | ptf | 0% | 0,1 | 56.3 | 51.6 | 55.9 | 69.5 | 60.2 | 59.3 / 61.0 | 73.6 | 10% / 5% |
| 4B | ptf | 0% | 0,1 | 57.3 | 58.4 | 60.8 | 79.5 | 81.2 | 81.3 / 81.0 | 79.9 | 58% / 54% |
| 2B | mlp | 0% | 0,1 | 59.0 | 48.4 | 55.8 | 17.8 | 29.0 | 24.7 / 33.3 | 80.3 | 3% / 0% |
| 4B | mlp | 0% | 0,1 | 60.0 | 49.8 | 57.8 | 25.0 | 36.7 | 48.0 / 25.3 | 81.1 | 0% / 0% |
| 2B | ptf | 100% | 0,1 | 59.3 | 59.2 | 60.0 | 83.3 | 82.0 | 81.0 / 83.0 | 78.8 | 45% / 22% |
| 4B | ptf | 100% | 0,1 | 59.0 | 67.6 | 65.2 | 87.6 | 86.2 | 85.0 / 87.3 | 79.6 | 30% / 24% |
| 2B | pfx | 100% | 0,1 | 60.4 | 66.8 | 67.0 | 90.7 | 89.5 | 86.3 / 92.7 | 74.5 | 37% / 15% |
| 4B | pfx | 100% | 0,1 | 59.3 | 72.0 | 67.7 | 95.0 | 93.3 | 91.0 / 95.7 | 80.2 | 41% / 25% |
| 2B | pfx | 0% | 0,1 | 58.7 | 53.5 | 59.3 | 69.6 | 69.7 | 74.3 / 65.0 | 75.9 | 58% / 90% |
| 4B | pfx | 0% | 0,1 | 61.3 | 62.7 | 63.9 | 82.4 | 80.5 | 90.7 / 70.3 | 83.5 | 53% / 38% |
| 2B | aux | 0% | 0,1 | 60.6 | 60.2 | 60.8 | 19.6 | 24.5 | 20.0 / 29.0 | 78.0 | 0% / 0% |
| 4B | aux | 0% | 0,1 | 56.7 | 60.9 | 60.2 | 43.6 | 48.8 | 47.7 / 50.0 | 80.2 | 0% / 0% |

2B - 4B, ptf 0%: QA readout -6.8 points (95% CI -9.5 to -4.0, n 669); facing vs human -21.0 points (95% CI -25.0 to -17.0, n 300)
2B - 4B, mlp 0%: QA readout -1.4 points (95% CI -3.7 to +1.0, n 669); facing vs human -7.7 points (95% CI -13.2 to -1.8, n 300)
2B - 4B, ptf 100%: QA readout -8.4 points (95% CI -11.1 to -5.8, n 669); facing vs human -4.2 points (95% CI -7.7 to -0.8, n 300)
2B - 4B, pfx 100%: QA readout -5.2 points (95% CI -7.9 to -2.5, n 669); facing vs human -3.8 points (95% CI -6.3 to -1.5, n 300)
2B - 4B, pfx 0%: QA readout -9.2 points (95% CI -11.9 to -6.5, n 669); facing vs human -10.8 points (95% CI -14.0 to -7.7, n 300)
2B - 4B, aux 0%: QA readout -0.7 points (95% CI -3.0 to +1.4, n 669); facing vs human -24.3 points (95% CI -30.2 to -18.5, n 300)
2B mlp 0% seed 0: exact composition of its own factor heads, QA 19.4 (own readout 48.7)
2B mlp 0% seed 1: exact composition of its own factor heads, QA 22.3 (own readout 48.0)
2B aux 0% seed 0: exact composition of its own factor heads, QA 16.1 (own readout 56.7)
2B aux 0% seed 1: exact composition of its own factor heads, QA 29.9 (own readout 63.7)

Facing argmax (nearest 45) over the human-labelled persons, per seed; human labels first:

human: 0: 13, 45: 10, 90: 38, 135: 26, 180: 113, 225: 37, 270: 50, 315: 13
2B ptf 0% seed 0: 0: 16, 90: 30, 180: 254
2B ptf 0% seed 1: 0: 16, 90: 24, 180: 253, 270: 5, 315: 2
2B mlp 0% seed 0: 180: 7, 270: 210, 315: 83
2B mlp 0% seed 1: 270: 300
2B ptf 100% seed 0: 0: 5, 45: 15, 90: 31, 135: 6, 180: 205, 225: 4, 270: 34
2B ptf 100% seed 1: 0: 20, 90: 26, 135: 17, 180: 154, 225: 38, 270: 44, 315: 1
2B pfx 100% seed 0: 0: 12, 45: 2, 90: 42, 135: 5, 180: 186, 225: 26, 270: 27
2B pfx 100% seed 1: 0: 23, 45: 1, 90: 25, 135: 38, 180: 111, 225: 42, 270: 60
2B pfx 0% seed 0: 0: 33, 180: 232, 225: 8, 270: 27
2B pfx 0% seed 1: 0: 32, 180: 268
2B aux 0% seed 0: 0: 47, 270: 253
2B aux 0% seed 1: 270: 300
Linear probe, 2B ptf 0%: clause token vs JointBDOE 79.7%; question token vs JointBDOE 82.3%
Linear probe, 2B mlp 0%: clause token vs JointBDOE 77.9%; question token vs JointBDOE 79.4%
Linear probe, 2B ptf 100%: clause token vs JointBDOE 85.8%; question token vs JointBDOE 87.4%
Linear probe, 2B pfx 100%: clause token vs JointBDOE 94.5%; question token vs JointBDOE 83.6%
Linear probe, 2B pfx 0%: clause token vs JointBDOE 85.2%; question token vs JointBDOE 81.7%
Linear probe, 2B aux 0%: clause token vs JointBDOE 81.5%; question token vs JointBDOE 80.3%
2B ptf 0% seed 0: 3320 s, letters loss 1.036, clipping 100.0%, readout fallbacks 0
2B ptf 0% seed 1: 3300 s, letters loss 1.032, clipping 100.0%, readout fallbacks 0
2B mlp 0% seed 0: 3269 s, letters loss 1.032, clipping 100.0%, readout fallbacks 0
2B mlp 0% seed 1: 3379 s, letters loss 1.038, clipping 100.0%, readout fallbacks 0
2B ptf 100% seed 0: 3294 s, letters loss 1.008, clipping 100.0%, readout fallbacks 0
2B ptf 100% seed 1: 3398 s, letters loss 1.027, clipping 100.0%, readout fallbacks 0
2B pfx 100% seed 0: 3363 s, letters loss 1.019, clipping 100.0%, readout fallbacks 0, clause fallbacks 0
2B pfx 100% seed 1: 3374 s, letters loss 1.022, clipping 100.0%, readout fallbacks 0, clause fallbacks 0
2B pfx 0% seed 0: 3342 s, letters loss 1.019, clipping 100.0%, readout fallbacks 0, clause fallbacks 0
2B pfx 0% seed 1: 3334 s, letters loss 1.056, clipping 100.0%, readout fallbacks 0, clause fallbacks 0
2B aux 0% seed 0: 3300 s, letters loss 1.025, clipping 100.0%, readout fallbacks 0
2B aux 0% seed 1: 3409 s, letters loss 1.041, clipping 100.0%, readout fallbacks 0
