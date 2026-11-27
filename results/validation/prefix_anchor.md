# Step 75: target dependence of the facing head; reference-prefix-anchored factorisation

Probe set 1bc437ae95bbe399517bff7c50d843d8: swap 495, para 1102, ref 149 over 551 persons
ptf 100%: swap questions whose facing moved >= 45 deg 7.9% (persons 343), mean TV 0.136
ptf 0%: swap questions whose facing moved >= 45 deg 13.8% (persons 343), mean TV 0.187
GATE S0 = 13.8% -> stage 2 FULL

P1 (primary) facing within 45 of the human label, pfx 0% - ptf 0%: -0.7 points (95% CI -3.7 to +2.5, n 300) -> NOT SUPPORTED
P2 facing within 45 of JointBDOE, pfx 0% - ptf 0%: +2.9 points (95% CI +0.4 to +5.6, n 551) -> AMBIGUOUS (not rescued)
P3 QA (readout, 669), pfx 0% - ptf 0%: +4.3 (95% CI +1.7 to +6.8, n 669) -> NON-INFERIOR; CI excludes 0: yes
P4 sanity: pfx 0% swap questions whose facing moved 0.0%; max TV 0.2172

Report-only:

| arm | facing labels | QA letters | QA readout | QA fused | facing vs JointBDOE | facing vs human | swap moved | para moved | para QA (readout) |
|---|---|---|---|---|---|---|---|---|---|
| ptf | 100% | 59.0 | 67.6 | 65.2 | 87.6 | 86.2 | 7.9 | 1.8 | 71.3 |
| ptf | 0% | 57.3 | 58.4 | 60.8 | 79.5 | 81.2 | 13.8 | 2.6 | 59.8 |
| pfx | 100% | 59.3 | 72.0 | 67.7 | 95.0 | 93.3 | 0.0 | 0.5 | 73.0 |
| pfx | 0% | 61.3 | 62.7 | 63.9 | 82.4 | 80.5 | 0.0 | 4.1 | 64.4 |
Reproduction ptf 100% seed 0: QA readout rerun 68.6 vs original 67.6; same readout answer on 78.3% of questions
Reproduction ptf 100% seed 1: QA readout rerun 66.7 vs original 63.8; same readout answer on 86.8% of questions
Reproduction ptf 0% seed 0: QA readout rerun 59.8 vs original 61.0; same readout answer on 78.9% of questions
Reproduction ptf 0% seed 1: QA readout rerun 57.1 vs original 55.9; same readout answer on 83.3% of questions
Reference swap ptf 100% (persons >= 90 deg apart, 90 question-runs): facing within 45 of the NEW person's JointBDOE 56.7% vs of the original reference's 14.4%
Reference swap ptf 0% (persons >= 90 deg apart, 90 question-runs): facing within 45 of the NEW person's JointBDOE 36.7% vs of the original reference's 18.9%
Reference swap pfx 100% (persons >= 90 deg apart, 90 question-runs): facing within 45 of the NEW person's JointBDOE 55.6% vs of the original reference's 13.3%
Reference swap pfx 0% (persons >= 90 deg apart, 90 question-runs): facing within 45 of the NEW person's JointBDOE 41.1% vs of the original reference's 21.1%
Linear probe, ptf 100%: clause token: vs JointBDOE 90.5%, vs human 89.5% (train 99.7%); question token: vs JointBDOE 92.0%, vs human 91.2% (train 97.7%)
Linear probe, ptf 0%: clause token: vs JointBDOE 84.4%, vs human 83.0% (train 98.3%); question token: vs JointBDOE 85.2%, vs human 83.7% (train 94.3%)
Linear probe, pfx 100%: clause token: vs JointBDOE 96.9%, vs human 96.3% (train 98.7%); question token: vs JointBDOE 90.6%, vs human 89.3% (train 96.1%)
Linear probe, pfx 0%: clause token: vs JointBDOE 90.4%, vs human 88.5% (train 97.4%); question token: vs JointBDOE 83.0%, vs human 80.8% (train 92.2%)
Linear probe, base (untrained): clause token: vs JointBDOE 66.1%, vs human 67.0% (train 97.8%); question token: vs JointBDOE 64.6%, vs human 61.7% (train 96.8%)
pfx 100% seed 0: reference-clause readouts 8229, fallbacks 0, inside the clause 0
pfx 100% seed 1: reference-clause readouts 8229, fallbacks 0, inside the clause 0
pfx 0% seed 0: reference-clause readouts 8229, fallbacks 0, inside the clause 0
pfx 0% seed 1: reference-clause readouts 8229, fallbacks 0, inside the clause 0
