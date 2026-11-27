# Step 88: expert facing intervention in the derived-target models (CPU only)

Regression check against step 73's table: identical

Persons with an expert facing: 551. Every model read through the exact composition of its own facing and bearing heads.

P1 (primary) selection advantage at 25% [acc(U) - acc(R)], psd-aux - ptf 0%: +0.0 (95% CI -1.8 to +1.7, n 551 persons) -> EQUIVALENT
P2 accuracy with every facing from the expert, psd-aux - ptf 0%: -2.0 (95% CI -4.2 to +0.2, n 551 persons) -> INCONCLUSIVE
P3 accuracy at 25% with policy U, psd-aux - ptf 0%: +4.0 (95% CI +1.5 to +6.4, n 551 persons) -> FIRST HIGHER
P4 / P1 selection advantage at 25% [acc(U) - acc(R)], psd-ptf - ptf 0%: -1.6 (95% CI -3.5 to +0.3, n 551 persons) -> INCONCLUSIVE
P4 / P2 accuracy with every facing from the expert, psd-ptf - ptf 0%: -0.5 (95% CI -2.5 to +1.8, n 551 persons) -> EQUIVALENT
P4 / P3 accuracy at 25% with policy U, psd-ptf - ptf 0%: +4.1 (95% CI +1.5 to +6.6, n 551 persons) -> FIRST HIGHER

Report-only (accuracy %, the 551 persons):

| model | policy | 0% | 10% | 20% | 25% | 30% | 50% | 75% | 100% | gain recovered at 25% |
|---|---|---|---|---|---|---|---|---|---|---|
| ptf 0% | U | 60.3 | 63.0 | 65.3 | 66.7 | 67.7 | 70.4 | 73.4 | 73.8 | 48% |
| ptf 0% | R | 60.3 | 61.6 | 63.0 | 63.6 | 64.3 | 67.0 | 70.4 | 73.8 |  |
| psd-aux | U | 66.2 | 68.3 | 70.4 | 70.7 | 71.2 | 71.7 | 71.7 | 71.8 | 80% |
| psd-aux | R | 66.2 | 66.8 | 67.4 | 67.6 | 67.9 | 69.0 | 70.4 | 71.8 |  |
| psd-ptf | U | 68.0 | 69.1 | 70.5 | 70.8 | 71.2 | 71.9 | 72.4 | 73.3 | 53% |
| psd-ptf | R | 68.0 | 68.5 | 69.0 | 69.3 | 69.6 | 70.6 | 72.0 | 73.3 |  |
| ptf 0% (step 72) | U | 60.4 | 63.8 | 66.5 | 67.6 | 68.9 | 72.2 | 74.6 | 75.5 | 48% |
| ptf 0% (step 72) | R | 60.4 | 61.9 | 63.4 | 64.2 | 65.0 | 68.0 | 71.7 | 75.5 |  |
| ptf 100% (step 68) | U | 68.2 | 70.1 | 69.6 | 69.9 | 69.4 | 69.6 | 69.9 | 70.4 | 75% |
| ptf 100% (step 68) | R | 68.2 | 68.5 | 68.7 | 68.8 | 68.9 | 69.3 | 69.9 | 70.4 |  |
| aux 100% (step 70) | U | 69.2 | 71.3 | 72.8 | 73.0 | 72.9 | 73.1 | 73.1 | 73.8 | 82% |
| aux 100% (step 70) | R | 69.2 | 69.7 | 70.1 | 70.4 | 70.6 | 71.5 | 72.6 | 73.8 |  |

psd-aux native answer (direct head, unaffected by a facing intervention): 68.2% on the same 551 persons
