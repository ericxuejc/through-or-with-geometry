# Step 105: details of the coordinate audit and the error diagnostics (post hoc, descriptive)

1. +alpha: wrong -> right 18, right -> wrong 5 (net +13 of 551); change in the distance to the gold direction's centre -1.14 deg (95% CI -1.78 to -0.50)
1. -alpha: wrong -> right 4, right -> wrong 24 (net -20 of 551); change in the distance to the gold direction's centre +2.54 deg (95% CI +1.92 to +3.17)
2. gain of +alpha, high minus low |alpha| tercile: +7.6 points (95% CI +3.3 to +12.5; n 183 / 184; boundaries 2.0 / 6.6 deg)
   slope of the per-question gain on |alpha|: +0.68 points per degree (95% CI +0.25 to +1.14)
3. PSD-PTF - PTF 0% (uncorrected, 551, exact readout): +7.7 points (95% CI +4.9 to +10.6)
3. PSD-PTF - PTF 0% (corrected, 551, exact readout): +7.8 points (95% CI +4.9 to +10.7)
   difference-in-differences (corrected gain - uncorrected gain): +0.09 points (95% CI -1.81 to +2.00)

4. training data (round 27, 6891 factor rows): |alpha| median 5.5, P90 17.6, P95 20.5, max 41.3 deg; > 15 deg 15.9%, > 22.5 deg 3.0%
   with phi + alpha, the answer direction would change on 671 rows (9.7%) and 1548 rows (22.5%) would fall outside the 15-degree filter (existing rows only)
   test persons (551): |alpha| median 3.9, P90 14.1, P95 18.2, max 38.4; > 15 deg 9.3%, > 22.5 deg 2.2%

5. error diagnostics on the 300 human-labelled persons (proxy references; seeds pooled as observations)

| model | facing ref | mean e_phi (R) | mean e_theta (R) | circ. corr | mean C (deg) | mean C, errors re-paired at random (deg) | correct answers with a factor > 45 deg off |
|---|---|---|---|---|---|---|---|
| PTF 0% | appearance | +0.1 (0.70) | -5.5 (0.77) | -0.01 | 15.8 | 14.2 [11.9, 16.2] | 66 of 358 (18.4%) |
| PTF 0% | camera (+alpha) | -0.5 (0.66) | -5.5 (0.77) | -0.01 | 17.9 | 16.3 [14.0, 18.2] | 112 of 358 (31.3%) |
| PSD-PTF | appearance | -0.5 (0.81) | -2.5 (0.76) | -0.04 | 13.5 | 12.9 [11.2, 14.6] | 92 of 406 (22.7%) |
| PSD-PTF | camera (+alpha) | -1.2 (0.78) | -2.5 (0.76) | -0.05 | 15.1 | 14.9 [13.2, 16.6] | 117 of 406 (28.8%) |
| PTF (teacher labels) | appearance | -1.7 (0.82) | -2.8 (0.76) | -0.04 | 12.6 | 12.9 [11.2, 14.5] | 77 of 398 (19.3%) |
| PTF (teacher labels) | camera (+alpha) | -2.2 (0.80) | -2.8 (0.76) | -0.07 | 14.1 | 14.7 [13.0, 16.3] | 108 of 398 (27.1%) |
| 2B PTF 0% | appearance | +1.2 (0.60) | -0.2 (0.73) | +0.02 | 23.1 | 22.2 [20.0, 24.6] | 101 of 303 (33.3%) |
| 2B PTF 0% | camera (+alpha) | +1.1 (0.56) | -0.2 (0.73) | +0.01 | 23.0 | 22.6 [20.4, 25.3] | 104 of 303 (34.3%) |
   mean C, PSD-PTF - PTF 0% (appearance facing reference): -2.3 deg (95% CI -5.8 to +0.8)
   mean C, PSD-PTF - PTF 0% (camera (+alpha) facing reference): -2.8 deg (95% CI -6.3 to +0.3)

R: mean resultant length of the signed errors (1 = all errors equal). C is 0 when the two errors do not cancel in theta - phi and grows with the part that cancels; independent errors also cancel partly, so C is read against its value with the bearing errors re-paired at random across observations (200 permutations, mean [2.5%, 97.5%]); descriptive, not a causal contribution.
