# Step 72: facing-label efficiency

| arm | facing labels | letters | own readout | exact composition of its factor heads | fused |
|---|---|---|---|---|---|
| ptf | 100% | 59.0 | 65.7 | 65.7 | 64.9 |
| ptf | 30% | 58.9 | 61.4 | 61.4 | 61.7 |
| ptf | 10% | 60.3 | 59.6 | 59.6 | 61.7 |
| ptf | 0% | 59.7 | 58.4 | 58.4 | 61.8 |
| aux | 100% | 59.6 | 64.2 | 66.9 | 63.5 |
| aux | 30% | 61.3 | 62.3 | 61.1 | 61.7 |
| aux | 10% | 60.1 | 61.2 | 59.3 | 61.1 |
| aux | 0% | 56.7 | 60.9 | 28.8 | 60.2 |
| mlp | 10% | 43.3 | 53.2 | 48.9 | 55.5 |
| mlp | 0% | 60.0 | 49.8 | 22.5 | 57.8 |

gap(f) = ptf readout - aux readout:
  100%: +1.5 (95% CI -1.1 to +4.1, n 669)
  30%: -0.8 (95% CI -3.1 to +1.5, n 669)
  10%: -1.6 (95% CI -4.1 to +0.9, n 669)
  0%: -2.5 (95% CI -4.6 to -0.3, n 669)

H1 (primary) gap(0%) = -2.5 (95% CI -4.6 to -0.3, n 669) -> NOT SUPPORTED
H2 teacher-orientation recovery at 10%: facing within 45 deg of JointBDOE, ptf - aux = +5.2 points (95% CI +1.8 to +8.5, n 551 persons) -> SUPPORTED
H3 at 0%: ptf facing within 45 deg of JointBDOE - body-blind baseline 'best given the target's bearing (8 bins)' (63.5%) = +12.7 points (95% CI +9.2 to +16.2, n 551 persons) -> SUPPORTED
H4 (at 10%) exact - learned combination: ptf readout - mlp readout = +6.4 (95% CI +3.7 to +9.0, n 669) -> SUPPORTED
H4 alongside (at 0%, not a hypothesis) exact - learned combination: ptf readout - mlp readout = +8.7 (95% CI +5.9 to +11.4, n 669) -> reported

Report-only:
  body-blind facing baselines on the 551 test persons (fitted on training rows): facing the camera (180) 57.2%; training-set best constant (180.0) 57.2%; best given the target's bearing (8 bins) 63.5%; best given the target's category 57.0%; best given bearing x category 63.5%
  JointBDOE facing within 45 deg of 'facing the target' (phi = bearing): 33.2%

| arm | facing labels | facing head within 45 of JointBDOE | bearing head within 45 of Depth Pro | facing head points at the target |
|---|---|---|---|---|
| ptf | 100% | 91.8 | 77.9 | 34.6 |
| ptf | 30% | 84.8 | 80.2 | 33.4 |
| ptf | 10% | 79.5 | 80.0 | 33.2 |
| ptf | 0% | 76.2 | 81.1 | 29.1 |
| aux | 100% | 89.7 | 81.1 | 33.8 |
| aux | 30% | 81.9 | 82.5 | 30.4 |
| aux | 10% | 74.3 | 80.9 | 32.2 |
| aux | 0% | 43.6 | 80.2 | 23.4 |
| mlp | 10% | 57.4 | 81.6 | 29.6 |
| mlp | 0% | 25.0 | 81.1 | 27.0 |

Factor swaps (exact composition of the arm's factor heads; mlp: also through its own combiner), accuracy on the 551 persons, seeds pooled:
| arm | facing labels | combine | own factors | JointBDOE facing + own bearing | own facing + Depth Pro bearing | population-mean facing | another question's facing |
|---|---|---|---|---|---|---|---|
| ptf | 100% | exact | 68.2 | 70.4 | 67.6 | 41.0 | 32.1 |
| ptf | 30% | exact | 63.1 | 72.9 | 62.2 | 42.6 | 34.6 |
| ptf | 10% | exact | 62.0 | 73.8 | 59.7 | 43.5 | 33.8 |
| ptf | 0% | exact | 60.4 | 75.5 | 56.8 | 46.4 | 37.6 |
| aux | 100% | exact | 69.2 | 73.8 | 65.7 | 43.6 | 32.3 |
| aux | 30% | exact | 63.3 | 74.9 | 60.5 | 45.1 | 36.2 |
| aux | 10% | exact | 61.2 | 72.9 | 60.2 | 44.3 | 35.5 |
| aux | 0% | exact | 29.4 | 72.1 | 28.1 | 28.3 | 27.9 |
| mlp | 10% | exact | 50.6 | 76.5 | 45.3 | 41.7 | 34.0 |
| mlp | 10% | mlp | 55.3 | 44.3 | 51.7 | 48.1 | 47.0 |
| mlp | 0% | exact | 22.1 | 76.4 | 24.0 | 16.6 | 21.5 |
| mlp | 0% | mlp | 50.7 | 50.2 | 48.5 | 49.2 | 45.0 |

Facing / bearing error coupling (errors vs JointBDOE and Depth Pro, seeds pooled):
  ptf 100%: corr +0.07; facing off by > 45 deg in 90 cases, the two errors cancel in 23.3% (chance 17.6%)
  ptf 30%: corr -0.01; facing off by > 45 deg in 168 cases, the two errors cancel in 21.4% (chance 20.8%)
  ptf 10%: corr +0.03; facing off by > 45 deg in 226 cases, the two errors cancel in 18.6% (chance 20.1%)
  ptf 0%: corr +0.07; facing off by > 45 deg in 262 cases, the two errors cancel in 29.0% (chance 21.7%)
  aux 100%: corr +0.01; facing off by > 45 deg in 114 cases, the two errors cancel in 13.2% (chance 13.3%)
  aux 30%: corr +0.09; facing off by > 45 deg in 199 cases, the two errors cancel in 21.6% (chance 18.4%)
  aux 10%: corr +0.03; facing off by > 45 deg in 283 cases, the two errors cancel in 24.4% (chance 21.7%)
  aux 0%: corr -0.04; facing off by > 45 deg in 621 cases, the two errors cancel in 12.4% (chance 14.5%)
  mlp 10%: corr +0.01; facing off by > 45 deg in 470 cases, the two errors cancel in 15.1% (chance 15.2%)
  mlp 0%: corr +0.00; facing off by > 45 deg in 827 cases, the two errors cancel in 10.6% (chance 10.6%)
