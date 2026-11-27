# Step 74: independent human facing labels

Annotator (primary): -; sample ddad3207171f; first-pass labels 300 of 300 persons; certain 300; can't tell 0; box on a different person 0; median seconds per label 1.6
Human label distribution (certain): 0: 13, 45: 10, 90: 38, 135: 26, 180: 113, 225: 37, 270: 50, 315: 13

HF1 JointBDOE within 45 deg of the human label 97.0% vs B* = 'best given the target's bearing (8 bins)' 59.0%: +38.0 points (95% CI +32.7 to +43.7, n 300) -> SUPPORTED
HF2 ptf at 0% facing labels within 45 deg of the human label 76.8% vs B* 59.0%: +17.8 points (95% CI +13.7 to +22.2, n 300) -> SUPPORTED

Report-only:

| reference | within 45 of human | within 22.5 of human | n | within 45 of JointBDOE (same persons) |
|---|---|---|---|---|
| JointBDOE | 97.0 | 71.0 | 300 | 100.0 |
| body-blind: facing the camera (180) | 58.7 | 37.7 | 300 | 56.3 |
| body-blind: training-set best constant (180.0) | 58.7 | 37.7 | 300 | 56.3 |
| body-blind: best given the target's bearing (8 bins) | 59.0 | 41.0 | 300 | 61.0 |
| body-blind: best given the target's category | 58.0 | 37.7 | 300 | 55.7 |
| body-blind: best given bearing x category | 59.0 | 41.0 | 300 | 61.0 |
| keypoint facing (step 54 rule; the compiler) | 94.0 | 64.8 | 298 | 95.3 |
| ViewSpatial camera-orientation label (Orient Anything; one-label images) | 89.4 | 62.3 | 284 | 77.5 |
| ptf 100% (step 68) | 89.7 | 76.3 | 300 | 90.7 |
| aux 100% (step 70) | 87.0 | 74.5 | 300 | 87.5 |
| ptf 30% (step 72) | 84.2 | 66.8 | 300 | 83.8 |
| aux 30% (step 72) | 78.8 | 65.3 | 300 | 81.3 |
| ptf 10% (step 72) | 76.2 | 65.7 | 300 | 77.8 |
| aux 10% (step 72) | 76.3 | 57.7 | 300 | 73.7 |
| mlp 10% (step 72) | 63.2 | 39.3 | 300 | 57.2 |
| ptf 0% (step 72) | 76.8 | 52.3 | 300 | 73.3 |
| aux 0% (step 72) | 48.8 | 32.5 | 300 | 45.3 |
| mlp 0% (step 72) | 36.7 | 16.7 | 300 | 25.8 |
| ptf noisy facing labels 'rand30' (step 71) | 82.3 | 68.7 | 300 | 81.0 |
| aux noisy facing labels 'rand30' (step 71) | 78.2 | 61.8 | 300 | 75.7 |
| ptf noisy facing labels 'rand60' (step 71) | 79.8 | 59.5 | 300 | 75.7 |
| aux noisy facing labels 'rand60' (step 71) | 66.3 | 42.0 | 300 | 57.5 |
| ptf noisy facing labels 'snap' (step 71) | 70.3 | 44.2 | 300 | 63.8 |
| aux noisy facing labels 'snap' (step 71) | 68.5 | 41.8 | 300 | 61.7 |
| ptfh (step 69, cross-fitted) | 89.2 | 74.5 | 300 | 90.3 |

Student vs teacher: ptf 100% facing head - JointBDOE, within 45 of human: -7.3 points (95% CI -10.5 to -4.3, n 300)
JointBDOE more than 135 deg from the human label (front / back flips): 1 of 300 (0.3%)
Exact composition with Depth Pro's bearing, answer accuracy on these persons: human facing 77.7%; JointBDOE facing 72.7%
Without the 0 wrong-box persons (n 300): JointBDOE - B* +38.0 (CI +32.7 to +43.7); ptf 0% - B* +17.8 (CI +13.7 to +22.2)
Intra-annotator (blind repeats 60; both certain 60): within 45 100.0%, same direction 90.0%, kappa 0.87; one certain and one can't tell: 0
