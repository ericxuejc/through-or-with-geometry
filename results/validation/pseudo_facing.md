# Step 81: derived facing targets (PSD-Aux, PSD-PTF)

Implied facing (theta_cam - D8(answer)) vs JointBDOE on the 6891 training rows: max 15.0 deg, median 7.6, within 15 deg 100.0%, same 16-bin bin 66.5%
Human labels: facing_labels_annotator_ddad3207171f.json (300 persons); JointBDOE: 551 persons; QA: 669 questions

S1 (primary) facing within 45 of the human label, psd-aux - ptf 0%: +4.0 points (95% CI +1.0 to +7.2, n 300) -> INCONCLUSIVE
S2 facing within 45 of the human label, psd-ptf - ptf 0%: +6.2 points (95% CI +2.8 to +9.5, n 300) -> HIGHER (ptf 0% leaves implied facing information unused)
S3 QA (readout, 669), psd-aux - ptf 0%: +6.7 (95% CI +4.3 to +9.0, n 669) -> NON-INFERIOR; CI excludes 0: yes
S3 QA (readout, 669), psd-ptf - ptf 0%: +7.3 (95% CI +4.7 to +10.0, n 669) -> NON-INFERIOR; CI excludes 0: yes
S4 facing within 45 of JointBDOE, psd-aux - ptf 0%: +7.9 points (95% CI +5.4 to +10.4, n 551) -> EXPLICIT BETTER

Report-only:

| run | seeds | QA letters | QA readout | QA fused | facing vs JointBDOE | facing vs human | facing vs human per seed | bearing vs Depth Pro | facing argmax = 'facing the camera' (180) |
|---|---|---|---|---|---|---|---|---|---|
| psd-aux | 0,1 | 58.4 | 65.1 | 62.9 | 87.4 | 85.2 | 85.0 / 85.3 | 79.7 | 39% / 25% |
| psd-ptf | 0,1 | 57.0 | 65.8 | 63.4 | 90.7 | 87.3 | 88.0 / 86.7 | 78.6 | 44% / 25% |
| aux0 | 0,1 | 59.7 | 62.6 | 61.8 | 42.7 | 47.2 | 44.3 / 50.0 | 82.2 | 0% / 0% |
| ptf 0% (r32) | 0,1 | 57.3 | 58.4 | 60.8 | 79.5 | 81.2 | 81.3 / 81.0 | 79.9 | 58% / 54% |
| ptf 100% (r32) | 0,1 | 59.0 | 67.6 | 65.2 | 87.6 | 86.2 | 85.0 / 87.3 | 79.6 | 30% / 24% |
| aux 100% (r29a) | 0,1 | 59.6 | 64.2 | 63.5 | 89.7 | 87.0 | 85.3 / 88.7 | 81.1 | 32% / 25% |
| ptf 0% (r30) | 0,1,2 | 62.7 | 60.4 | 64.2 | 77.8 | 79.4 | 77.3 / 76.3 / 84.7 | 82.6 | 64% / 62% / 64% |
| aux 0% (r30) | 0,1,2 | 60.3 | 63.3 | 63.1 | 37.6 | 46.6 | 47.7 / 50.0 / 42.0 | 82.2 | 0% / 0% / 0% |
| mlp 0% (r30) | 0,1,2 | 60.9 | 50.8 | 58.3 | 21.7 | 29.8 | 48.0 / 25.3 / 16.0 | 82.2 | 0% / 0% / 15% |

B* (step 74) = 'best given the target's bearing (8 bins)': 59.0% within 45 of the human label
psd-aux - B*: +26.2 points (95% CI +20.8 to +31.5, n 300)
psd-ptf - B*: +28.3 points (95% CI +23.0 to +33.5, n 300)
ptf 0% (r32) - B*: +22.2 points (95% CI +17.7 to +26.8, n 300)

Facing within 45 of the human label, by the human label's direction (persons per direction in brackets):

| run | 0 (13) | 45 (10) | 90 (38) | 135 (26) | 180 (113) | 225 (37) | 270 (50) | 315 (13) |
|---|---|---|---|---|---|---|---|---|
| psd-aux | 96 | 65 | 63 | 75 | 98 | 86 | 81 | 73 |
| psd-ptf | 88 | 90 | 54 | 85 | 100 | 89 | 88 | 73 |
| aux0 | 0 | 30 | 26 | 40 | 63 | 73 | 39 | 0 |
| ptf 0% (r32) | 85 | 80 | 51 | 92 | 99 | 95 | 56 | 46 |
| ptf 100% (r32) | 88 | 65 | 86 | 81 | 97 | 82 | 74 | 73 |
| aux 100% (r29a) | 88 | 75 | 75 | 88 | 100 | 78 | 78 | 77 |
| ptf 0% (r30) | 82 | 57 | 41 | 99 | 99 | 98 | 45 | 74 |
| aux 0% (r30) | 0 | 17 | 29 | 32 | 54 | 82 | 49 | 23 |
| mlp 0% (r30) | 67 | 33 | 39 | 21 | 19 | 47 | 29 | 28 |
| always 'facing the camera' (180) | 0 | 0 | 0 | 100 | 100 | 100 | 0 | 0 |

Facing argmax (nearest 45) over the human-labelled persons, per seed; human labels first:

human: 0: 13, 45: 10, 90: 38, 135: 26, 180: 113, 225: 37, 270: 50, 315: 13
psd-aux seed 0: 0: 15, 45: 4, 90: 45, 135: 4, 180: 187, 225: 14, 270: 31
psd-aux seed 1: 0: 20, 45: 1, 90: 31, 135: 9, 180: 138, 225: 15, 270: 81, 315: 5
psd-ptf seed 0: 0: 22, 45: 2, 90: 26, 135: 1, 180: 191, 225: 10, 270: 46, 315: 2
psd-ptf seed 1: 0: 18, 90: 28, 135: 4, 180: 148, 225: 27, 270: 74, 315: 1
aux0 seed 0: 90: 170, 225: 130
aux0 seed 1: 180: 300
ptf 0% (r32) seed 0: 0: 19, 90: 46, 135: 17, 180: 181, 225: 18, 270: 19
ptf 0% (r32) seed 1: 0: 25, 45: 4, 90: 27, 180: 201, 225: 13, 270: 30

psd-aux - aux 100% (r29a), facing within 45 of the human label: -1.8 points (95% CI -4.2 to +0.5, n 300)
psd-ptf - ptf 100% (r32), facing within 45 of the human label: +1.2 points (95% CI -1.8 to +4.2, n 300)
aux0 - aux 0% (r30), facing within 45 of the human label: -1.7 points (95% CI -3.8 to +0.5, n 300)
Reproduction aux 0% seed 0: QA readout rerun 59.0 vs step 72 57.8; same readout answer on 81.8% of questions
Reproduction aux 0% seed 1: QA readout rerun 66.1 vs step 72 64.0; same readout answer on 88.2% of questions
psd-aux seed 0: training head accuracy within 22.5 deg {'face': 46.8, 'bear': 51.8, 'rel': 37.1}; letters loss 0.958
psd-aux seed 1: training head accuracy within 22.5 deg {'face': 47.6, 'bear': 54.1, 'rel': 37.9}; letters loss 0.920
psd-ptf seed 0: training head accuracy within 22.5 deg {'face': 49.9, 'bear': 53.0, 'rel': 53.7}; letters loss 0.955
psd-ptf seed 1: training head accuracy within 22.5 deg {'face': 48.7, 'bear': 54.6, 'rel': 52.4}; letters loss 0.893
aux0 seed 0: training head accuracy within 22.5 deg {'bear': 52.4, 'rel': 35.5}; letters loss 0.962
aux0 seed 1: training head accuracy within 22.5 deg {'bear': 54.6, 'rel': 36.6}; letters loss 0.931
Linear probe, psd-aux: clause token vs JointBDOE 88.6%; question token vs JointBDOE 90.0%
Linear probe, psd-ptf: clause token vs JointBDOE 91.9%; question token vs JointBDOE 92.6%
Linear probe, aux0: clause token vs JointBDOE 84.7%; question token vs JointBDOE 86.0%
