# Step 70: the auxiliary-supervision control

| model (debiased P-Rel direction, seeds 0 + 1) | letters | direct head readout | exact composition |
|---|---|---|---|
| aux (this step) | 59.6 (A) | 64.2 (A') | 66.9 (B) |
| ptf (step 68) | 59.0 (C) | - | 65.7 (D) |
| direct (step 68) | 61.0 (Cd) | 60.8 (Dd) | - |

Q1 (primary) D - A' = +1.5 (95% CI -1.1 to +4.1, n 669): the factorised student beyond auxiliary factor supervision -> AMBIGUOUS (not rescued)
Q2 B - A' = +2.7 (95% CI +0.5 to +4.9, n 669): the exact transform at test time, training fixed -> HELPS
Q3 D - B = -1.2 (95% CI -3.2 to +0.9, n 669): training the factor heads through the transform, readout fixed -> NO
Q4 A' - Dd = +3.4 (95% CI +1.2 to +5.8, n 669): auxiliary factor supervision for a direct head -> HELPS

Predictions written before running: Q1 HELPS -> not met; |Q4| < 2 -> not met; B between A' and D -> not met

Report-only:
  interaction (D - C) - (B - A) = -0.6 (95% CI -3.5 to +2.3, n 669): composition gain over letters, ptf training vs aux training
  aux fused (letters x its own readout): 63.5 (n 669)
  ptf fused (letters x its own readout): 64.9 (n 669)
  direct fused (letters x its own readout): 61.1 (n 669)
  aux seed 0 factor heads on 551 person references: facing within 22.5 / 45 deg of JointBDOE 68.8 / 88.9% | bearing within 45 deg of Depth Pro 80.2%
    by the facing head's error vs JointBDOE: <= 22.5: n 379, B 75.7, A' 74.4 | 22.5-45: n 111, B 63.1, A' 64.0 | > 45: n 61, B 16.4, A' 31.1
  aux seed 1 factor heads on 551 person references: facing within 22.5 / 45 deg of JointBDOE 71.0 / 90.4% | bearing within 45 deg of Depth Pro 82.0%
    by the facing head's error vs JointBDOE: <= 22.5: n 391, B 78.8, A' 69.8 | 22.5-45: n 107, B 71.0, A' 64.5 | > 45: n 53, B 22.6, A' 37.7
  ptf seed 0 factor heads on 551 person references: facing within 22.5 / 45 deg of JointBDOE 74.4 / 92.9% | bearing within 45 deg of Depth Pro 76.2%
    by the facing head's error vs JointBDOE: <= 22.5: n 410, D 75.6 | 22.5-45: n 102, D 57.8 | > 45: n 39, D 41.0
  ptf seed 1 factor heads on 551 person references: facing within 22.5 / 45 deg of JointBDOE 72.8 / 90.7% | bearing within 45 deg of Depth Pro 79.7%
    by the facing head's error vs JointBDOE: <= 22.5: n 401, D 72.3 | 22.5-45: n 99, D 66.7 | > 45: n 51, D 21.6
  reader x D (ptf seed 0): both wrong 12.3% (independent: 8.5%) | right when the reader is wrong 53.1% | product of experts 77.9 (fixes 46, breaks 19; n 669)
  reader x D (ptf seed 1): both wrong 14.3% (independent: 9.5%) | right when the reader is wrong 45.1% | product of experts 76.5 (fixes 41, breaks 23; n 669)
  reader x B (aux seed 0): both wrong 15.5% (independent: 9.3%) | right when the reader is wrong 40.6% | product of experts 77.0 (fixes 38, breaks 17; n 669)
  reader x B (aux seed 1): both wrong 11.8% (independent: 8.1%) | right when the reader is wrong 54.9% | product of experts 77.1 (fixes 43, breaks 21; n 669)
  reader x A' (aux seed 0): both wrong 15.2% (independent: 9.1%) | right when the reader is wrong 41.7% | product of experts 76.2 (fixes 42, breaks 26; n 669)
  reader x A' (aux seed 1): both wrong 15.5% (independent: 9.6%) | right when the reader is wrong 40.6% | product of experts 75.6 (fixes 37, breaks 25; n 669)
  reader x Dd (direct seed 0): both wrong 14.9% (independent: 11.1%) | right when the reader is wrong 42.9% | product of experts 75.9 (fixes 37, breaks 23; n 669)
  reader x Dd (direct seed 1): both wrong 16.1% (independent: 9.4%) | right when the reader is wrong 38.3% | product of experts 74.9 (fixes 31, breaks 24; n 669)
