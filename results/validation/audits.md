# Step 84: audits before the freeze (post-hoc diagnostics; nothing here is a pre-specified test)

## Collapse audit (0% vs 100% facing labels; per seed)

Agreement = facing argmax within 45 deg of step 74's human label (300 persons). 'camera' = argmax within 11.25 deg of 180 (facing the camera). 'modal' = the most frequent predicted direction (nearest 45) and its share. Bearing = the bearing head's argmax within 45 deg of Depth Pro's target bearing (551 persons).

| arm | labels | seed | vs human | camera (300) | modal (300) | bearing vs Depth Pro | recall 0 | recall 45 | recall 90 | recall 135 | recall 180 | recall 225 | recall 270 | recall 315 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ptf | 0% | 0 | 81.3 | 60% | 180 (60%) | 79.9 | 77 | 90 | 58 | 92 | 98 | 92 | 52 | 62 |
| ptf | 0% | 1 | 81.0 | 53% | 180 (67%) | 80.0 | 92 | 70 | 45 | 92 | 100 | 97 | 60 | 31 |
| ptf | 100% | 0 | 85.0 | 29% | 180 (50%) | 79.7 | 85 | 80 | 97 | 92 | 98 | 78 | 54 | 62 |
| ptf | 100% | 1 | 87.3 | 23% | 180 (43%) | 79.5 | 92 | 50 | 74 | 69 | 96 | 86 | 94 | 85 |
| pfx | 0% | 0 | 90.7 | 52% | 180 (52%) | 84.4 | 100 | 40 | 76 | 88 | 99 | 100 | 92 | 62 |
| pfx | 0% | 1 | 70.3 | 36% | 180 (83%) | 82.6 | 100 | 70 | 0 | 92 | 100 | 84 | 26 | 77 |
| pfx | 0% | 2 | 58.7 | 100% | 180 (100%) | 78.0 | 0 | 0 | 0 | 100 | 100 | 100 | 0 | 0 |
| pfx | 100% | 0 | 91.0 | 42% | 180 (60%) | 77.9 | 92 | 70 | 66 | 100 | 100 | 95 | 94 | 62 |
| pfx | 100% | 1 | 95.7 | 23% | 180 (44%) | 82.6 | 100 | 80 | 87 | 100 | 98 | 95 | 98 | 92 |
| ent | 0% | 0 | 81.0 | 65% | 180 (65%) | 80.2 | 100 | 100 | 50 | 100 | 98 | 95 | 50 | 31 |
| ent | 0% | 1 | 77.0 | 28% | 180 (64%) | 81.9 | 100 | 60 | 63 | 85 | 100 | 89 | 24 | 62 |
| ent | 0% | 2 | 21.0 | 0% | 270 (100%) | 63.9 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 100 |
| ent | 100% | 0 | 89.7 | 43% | 180 (65%) | 84.2 | 100 | 90 | 50 | 100 | 99 | 95 | 90 | 77 |
| ent | 100% | 1 | 97.0 | 23% | 180 (40%) | 83.7 | 92 | 80 | 97 | 100 | 99 | 97 | 96 | 92 |
| prior: always 180 | - | - | 58.7 | 100% | 180 (100%) | - | 0 | 0 | 0 | 100 | 100 | 100 | 0 | 0 |

Human-label directions: 0: 13, 45: 10, 90: 38, 135: 26, 180: 113, 225: 37, 270: 50, 315: 13 (n 300)

Facing-argmax histograms (nearest 45) over the 300 persons:

- ptf 0% seed 0: 0: 19, 45: 0, 90: 46, 135: 17, 180: 181, 225: 18, 270: 19, 315: 0 (n 300)
- ptf 0% seed 1: 0: 25, 45: 4, 90: 27, 135: 0, 180: 201, 225: 13, 270: 30, 315: 0 (n 300)
- ptf 100% seed 0: 0: 12, 45: 5, 90: 80, 135: 7, 180: 150, 225: 7, 270: 39, 315: 0 (n 300)
- ptf 100% seed 1: 0: 23, 45: 0, 90: 36, 135: 14, 180: 129, 225: 32, 270: 65, 315: 1 (n 300)
- pfx 0% seed 0: 0: 4, 45: 4, 90: 32, 135: 10, 180: 156, 225: 61, 270: 7, 315: 26 (n 300)
- pfx 0% seed 1: 0: 27, 45: 0, 90: 3, 135: 0, 180: 248, 225: 10, 270: 12, 315: 0 (n 300)
- pfx 0% seed 2: 0: 0, 45: 0, 90: 0, 135: 0, 180: 300, 225: 0, 270: 0, 315: 0 (n 300)
- pfx 100% seed 0: 0: 13, 45: 10, 90: 18, 135: 8, 180: 180, 225: 19, 270: 52, 315: 0 (n 300)
- pfx 100% seed 1: 0: 16, 45: 2, 90: 36, 135: 18, 180: 131, 225: 29, 270: 67, 315: 1 (n 300)
- ent 0% seed 0: 0: 25, 45: 0, 90: 50, 135: 0, 180: 195, 225: 20, 270: 10, 315: 0 (n 300)
- ent 0% seed 1: 0: 28, 45: 0, 90: 3, 135: 62, 180: 191, 225: 12, 270: 4, 315: 0 (n 300)
- ent 0% seed 2: 0: 0, 45: 0, 90: 0, 135: 0, 180: 0, 225: 0, 270: 300, 315: 0 (n 300)
- ent 100% seed 0: 0: 14, 45: 9, 90: 20, 135: 1, 180: 194, 225: 11, 270: 49, 315: 2 (n 300)
- ent 100% seed 1: 0: 17, 45: 0, 90: 23, 135: 40, 180: 120, 225: 50, 270: 48, 315: 2 (n 300)

## Implied facing on the training rows

phi_hat = theta_cam - D8(answer) vs JointBDOE's facing on 6891 factor-labelled direction rows: max 15.00 deg, median 7.56, within 15 deg 100.0%, same 16-bin bin 66.5%; error bands 0-5 deg 33.9%, 5-10 deg 32.4%, 10-15 deg 33.7%, >15 deg 0.0%
Why: step 60 kept a direction question only if its precise answer-frame angle lay within 15 deg of an option direction; with the bearing label, the answer then fixes the facing to +/- 15 deg.
Implied labels by direction (nearest 45): 0: 344, 45: 304, 90: 450, 135: 1203, 180: 2590, 225: 1168, 270: 460, 315: 372 (n 6891)
JointBDOE labels by direction (nearest 45): 0: 376, 45: 265, 90: 454, 135: 1163, 180: 2675, 225: 1155, 270: 469, 315: 334 (n 6891)

## Human labels: sampling, blinding, isolation

- Persons: the 551 test persons with a JointBDOE facing and both Depth Pro positions, out of the 669 debiased direction questions (one reference each); the references of the other 118 questions are in no facing measure (their QA still counts): a selection towards persons that JointBDOE detects.
- Selection: the first 300 in md5 order of 'r32hf|<id>' (fixed before any label; any prefix is a random subset); the labelled persons are exactly this set: yes.
- Labelled vs unlabelled persons (a random split, so differences are sampling noise): 
  - labelled (n 300): JointBDOE within 45 of 'facing the camera' 56.3%; median reference-box area 23.1% of the image; JointBDOE directions 0: 10, 45: 9, 90: 22, 135: 42, 180: 116, 225: 55, 270: 36, 315: 10 (n 300)
  - not labelled (n 251): JointBDOE within 45 of 'facing the camera' 58.2%; median reference-box area 23.0% of the image; JointBDOE directions 0: 12, 45: 3, 90: 18, 135: 46, 180: 104, 225: 38, 270: 19, 315: 11 (n 251)
- Page: the per-item data has only the fields ['box', 'd', 'f', 'h', 'id', 's', 'w'] (slot, id, image file and size, the grounded box, the reference phrase); the page's text names a model only as the source of the yellow box ('a hint from a grounding model': the untrained Qwen3-VL-4B's grounding, step 58). Words question / option / answer / JointBDOE / predict / teacher in the page: none.
- Isolation: scripts that read a label file: 74_human_facing.py, 75_readout_position.py, 77_three_seeds.py, 80_entity_readout.py, 81_derived_facing.py, 84_audits.py, 98_fresh_facing.py, 99_multi_annotator.py - all in report / evaluation code; training code (63 / 64 / 72) reads none: yes. The labels were the primary evaluation set of rounds 32a, 32, 32c, 33 and 34 (pre-specified each time); later designs were chosen after earlier results on the same labels were seen (adaptive reuse of one test set).
- Annotator: one (the author; knows the study's hypotheses, sees no prediction or teacher output); 300 certain first-pass labels, can't tell 0; blind repeats 60: within 45 100.0%, same direction 90.0%, kappa 0.87. Two further annotators later labelled these persons independently (step 99, multi_annotator.md).

